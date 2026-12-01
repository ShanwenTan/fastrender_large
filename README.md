# FastRender Large

FastRender Large 用 Wan2.2-TI2V-5B 学习从代理视频、文本和 RGB 首帧到 RGB 视频的桥接。默认配置在单机 8 卡上训练完整 DiT，每卡 4 条，global batch 32。冻结 Wan VAE 和 UMT5。数据、桥接目标、验证样例和两阶段划分沿用 [FastRender2](https://github.com/ShanwenTan/fastrender2)。

| 阶段 | 视频长度 | 学习率 | 更新次数 |
| --- | --- | --- | --- |
| short | 33 个 VAE 输入帧 | 2e-5 | 1,500 |
| full | 161 个 VAE 输入帧 | 1e-5 | 1,200 |

## 显存和更新精度

默认训练约 50 亿个 DiT 参数，包括 30 个 Transformer block 的自注意力、交叉注意力、FFN、调制参数，以及输入投影、文本和时间嵌入、输出头。每个 block 单独使用 FSDP2 并在前向后重新分片。激活检查点在反向时重算 block，DiT 根模块管理 block 之外的参数。这样可以将显存预算优先用于完整 DiT 的训练。[PyTorch FSDP 论文](https://arxiv.org/abs/2304.11277) · [FSDP2 接口](https://docs.pytorch.org/docs/2.10/distributed.fsdp.fully_shard.html)

DiT 参数、梯度、梯度通信与 AdamW 的两份持久状态使用 BF16。AdamW 每次只把一小块转成 FP32 完成运算，写回权重时采用随机舍入。这样较小的学习率也能产生期望上正确的 BF16 更新，无需常驻 FP32 主权重。损失和梯度范数用 FP32 做归约。[Stochastic Rounding for LLM Training](https://proceedings.mlr.press/v258/ozkara25b.html)

默认整卡目标为 75 GiB。PyTorch 分配器上限为 72 GiB，留 3 GiB 给 CUDA 上下文和 NCCL 等开销。每步与验证后记录分配峰值、保留峰值及估算的整卡用量，估算超过预算时停止。驱动侧的瞬时用量受 NCCL、设备状态和输入影响，因此应先跑真实尺寸的 preflight。

## 数据和环境

使用 Linux、Python 3.12、支持 BF16 的 CUDA GPU、PyTorch 2.10.0 和 TorchVision 0.25.0。按 `requirements.txt` 安装其余依赖。数据配置和原始权重目录见 [数据说明](docs/data.md)。有现成的 FastRender2 资产时，可以从本项目根目录建立软链接。

```bash
existing=/path/to/fastrender2
ln -s "$existing/models" models
ln -s "$existing/data" data
```

`configs/train_magpie_large_b32.json` 使用全量 180 个 Magpie 分片、30,597 条原视频、prompt 索引和 5 个验证样例。本项目的训练输出默认为 `output/fastrender-large/`。

## 预检和启动

在已分配的同机 8 卡上设置显式的 `MASTER_ADDR` 和 `MASTER_PORT`。使用 mosub 时，脚本使用调度器分配的 `MOSUB_MASTER_ADDR` 和 `MOSUB_MASTER_PORT`。下面的预检使用全片尺寸跑两次内存中的优化器更新并验证出片，退出时释放临时模型。

```bash
bash scripts/train_large_curriculum.sh configs/train_magpie_large_b32.json preflight full 2
bash scripts/train_large_curriculum.sh configs/train_magpie_large_b32.json train
```

训练每 100 步保存一份 BF16 DiT 的 Distributed Checkpoint 并生成 5 条验证视频。每份 DiT 权重大约 9.3 GiB。第二阶段读取短片阶段的 `last`，并以自己的学习率创建优化器。checkpoint 提供权重延续，优化器和随机数状态需要另行保存才能精确恢复。每次正式运行用独立的输出目录。指标默认写 JSONL，通过 `WANDB_MODE=online WANDB_PROJECT=fastrender_large` 可同时同步到 W&B。

已有权重可用单卡渲染，例如：

```bash
python train_large.py render \
  --checkpoint output/fastrender-large/full/last \
  --proxy proxy.mp4 --reference first_frame.png \
  --prompt "A camera follows a cart along a courtyard." --output render.mp4
```
