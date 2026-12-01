"""Prepare fixed held-out Magpie cases and export checkpoint previews."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
import json
from pathlib import Path
import shutil
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen

from diffsynth.utils.data import save_video

from prompt_rewrite import format_proxy_prompt, rewrite_prompt
from proxy_types import validate_proxy_type
from solar_pairs import read_clip, read_ref


DATASET = "Enderfga/SolarRenderer-Data"
REVISION = "607df0191a6b928694a4abb226e262a279105f3b"
INDEX_BYTES = 246_365
SOURCES = ("https://hf-mirror.com", "https://huggingface.co")
MEDIA_NAMES = ("condition.mp4", "first_frame.png", "render.mp4")


def load_validation_cases(settings, *, default_proxy_type=None):
    if not settings:
        return []
    root = Path(settings["data_dir"]).resolve()
    proxy_types = settings.get("proxy_types", {})
    cases = []
    for case_id in settings["cases"]:
        folder = root / case_id
        prompt_path = folder / "prompt.txt"
        for path in (folder / name for name in (*MEDIA_NAMES, "prompt.txt")):
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing validation asset {path}; run python validation.py")
        prompt = prompt_path.read_text(encoding="utf-8").strip()
        if not prompt:
            raise ValueError(f"Empty validation prompt: {prompt_path}")
        proxy_type = validate_proxy_type(proxy_types[case_id]) if case_id in proxy_types else default_proxy_type
        cases.append((case_id, folder, prompt, proxy_type))
    return cases


def render_validation_case(model, cfg, case):
    case_id, folder, prompt, proxy_type = case
    size = (cfg["width"], cfg["height"])
    frame_count = cfg.get("source_frames", cfg["frames"])
    proxy, _ = read_clip(
        str(folder / "condition.mp4"), frame_count, size, cfg["fps"], require_full_clip=True,
        proxy_type=proxy_type,
    )
    reference = read_ref(folder / "first_frame.png", size)
    frames = model.render(proxy, reference, prompt, steps=1, proxy_type=proxy_type)
    if len(frames) != frame_count:
        raise ValueError(f"{case_id}: expected {frame_count} generated frames, got {len(frames)}")
    return frames


def validation_video_record(case, name):
    case_id, folder, prompt, proxy_type = case
    row = {
        "id": case_id, "generated": name,
        "proxy": str(folder / "condition.mp4"),
        "first_frame": str(folder / "first_frame.png"),
        "prompt_file": str(folder / "prompt.txt"), "prompt": format_proxy_prompt(prompt, proxy_type),
        "rgb_target": str(folder / "render.mp4"),
    }
    if proxy_type is not None:
        row["proxy_type"] = proxy_type
    return row


def save_validation_videos(model, cfg, cases, output_dir, step):
    """Render each fixed case once with the same LoRA as the saved checkpoint."""
    out = output_dir / "validation" / f"step-{step:06d}"
    out.mkdir(parents=True, exist_ok=True)
    fps = cfg["fps"]
    frame_count = cfg.get("source_frames", cfg["frames"])
    was_training = model.training
    model.eval()
    try:
        with tempfile.TemporaryDirectory(prefix=".render-", dir=out) as tmp:
            scratch = Path(tmp)
            rows = []
            for case_number, case in enumerate(cases, 1):
                _, folder, _, proxy_type = case
                name = f"{folder.name}.mp4"
                if proxy_type is not None and proxy_type != cfg.get("default_proxy_type"):
                    name = f"{case_number:02d}-{name}"
                frames = render_validation_case(model, cfg, case)
                save_video(frames, str(scratch / name), fps=fps, quality=5)
                rows.append(validation_video_record(case, name))
            metadata = {
                "optimizer_step": step,
                "lora": str((output_dir / f"step-{step:06d}.safetensors").resolve()),
                "denoiser_steps": 1, "frames": frame_count, "fps": fps, "cases": rows,
            }
            index = scratch / "cases.json"
            index.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            (out / index.name).unlink(missing_ok=True)
            for row in rows:
                (scratch / row["generated"]).replace(out / row["generated"])
            index.replace(out / index.name)
    finally:
        model.train(was_training)
        model.pipe.vae.eval()
        model.pipe.text_encoder.eval()
    print(f"Validation step {step}: saved {len(cases)} one-step videos to {out}", flush=True)


def download(source_path, output, *, expected_size=None):
    if output.is_file() and output.stat().st_size and (
        expected_size is None or output.stat().st_size == expected_size
    ):
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for host in SOURCES:
        url = f"{host}/datasets/{DATASET}/resolve/{REVISION}/{source_path}"
        try:
            request = Request(url, headers={"User-Agent": "FastRender-validation/1.0"})
            with urlopen(request, timeout=35) as response, tempfile.NamedTemporaryFile(
                dir=output.parent, delete=False,
            ) as temporary:
                temp_path = Path(temporary.name)
                try:
                    if response.status != 200:
                        raise OSError(f"expected a full download, got HTTP {response.status}")
                    length = response.headers.get("Content-Length")
                    shutil.copyfileobj(response, temporary)
                    temporary.close()
                    received = temp_path.stat().st_size
                    expected = expected_size if expected_size is not None else int(length) if length else None
                    if not received or (expected is not None and received != expected):
                        raise OSError(f"incomplete download ({received} of {expected} bytes)")
                    temp_path.replace(output)
                finally:
                    temp_path.unlink(missing_ok=True)
            return
        except (URLError, OSError, IncompleteRead) as error:
            errors.append(f"{host}: {error}")
    raise RuntimeError(f"Could not download {source_path}: {'; '.join(errors)}")


def prepare_validation(settings):
    root = Path(settings["data_dir"])
    index = root / "source_cases.jsonl"
    download("benchmark/heldout/cases.jsonl", index, expected_size=INDEX_BYTES)
    rows = {}
    with index.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                rows[row["clip_id"]] = row

    jobs = []
    for case_id in settings["cases"]:
        row = rows[case_id]
        if not case_id.startswith("magpie/"):
            raise ValueError(f"Expected an official Magpie held-out case, got {case_id}")
        folder = root / case_id
        folder.mkdir(parents=True, exist_ok=True)
        for name in MEDIA_NAMES:
            jobs.append((row["files"][name], folder / name))
        prompt = rewrite_prompt(row["prompt"], row["inputs"])
        (folder / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in [pool.submit(download, source, path) for source, path in jobs]:
            future.result()
    print(f"Prepared {len(load_validation_cases(settings))} fixed held-out cases in {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_magpie_full_b32.json")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    prepare_validation(cfg["validation"])


if __name__ == "__main__":
    main()
