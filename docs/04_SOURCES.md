# 04 论文依据与复现边界

依据 World Labs 的 [Atlas: Autoregressive View Synthesis from Reconstruction to Generation，v1](https://arxiv.org/html/2612.12474v1) 和 [官方介绍](https://worldlabs.ai/blog/atlas-paper)。本项目为独立研究原型，与 World Labs 无隶属关系。无 Atlas 官方 checkpoint 依赖，不推断原模型采用 Wan 预训练。

## 对照表

| 设计 | 论文定位 | 本包处理 |
|---|---|---|
| 视图之间自回归，视图之内联合扩散 | 第 3.1 节，式 1、图 3 | 保留。一次生成一张，可非时间顺序 |
| 逐视图噪声等级，局部和全局交替 | 附录 A.1，表 A1 | 保留调制粒度和交替顺序，调制网络采用 Wan 权重 |
| 相机编码 | 第 3.2 节，附录 A.3.1–A.3.4 | 每 patch 构造射线坐标系，Q、K 各 5 组，14B 路径不运输 V。仅实现针孔相机，全序列相机 dropout |
| 时间和空间位置 | 附录 A.3.5，表 A1、A2 | 保留 28/40/40/20 分配和中心化位置。时间基数取 10000 是本版假设 |
| 训练目标 | 附录 B.1，式 B1–B3、图 B1 | 主配置直接预测干净潜变量，0.05 截断，逐视图独立 logit-normal，10% 纯噪声，双序列全监督 |
| Teacher forcing 序列 | 附录 B.1、B.2 | 只保留 RGB，无文本和尺度锚点前缀。四视图、固定长度、稠密布尔 mask |
| 预训练和大小 | 表 A1 | 用官方 Wan2.2-TI2V-5B 初始化 RGB DiT。单个主干覆盖全部噪声等级，30 层，宽 3072，24 个头 |
| 注意力与前馈 | 附录 A.1，式 A1、A2 | Wan 的 MHA、跨头 QK 归一化、串行 FFN、原始残差和 PyTorch SDPA 默认缩放。Atlas 原版为 GQA、逐头归一化、并行 SwiGLU、单独的 logit 缩放 |
| VAE 和语言 | 附录 A.2 | Wan2.2 5B VAE 独立单图编解码，48 通道 latent，空间步长 16。DiT 的 2×2 latent patch 对应原图 32×32 像素，RICE 射线按该网格构造。主实验停用文本交叉注意力 |
| 长上下文、时序与三维输出 | 附录 A.1、A.4、A.5、G | 重算短历史，无 KV 缓存、层级 rollout、尺度锚点、深度或 Gaussian 输出。采样用均匀 Euler，未复现论文全部推理策略 |
| 数据与训练预算 | 本项目实验选择 | 程序化 8 张标定图。短试跑默认 128²，正式 fit 和消融默认 256²、300 步、rank 16 |

## 实现依赖

- 固定 revision 的官方 Diffusers 权重目录提供 `transformer/` 和 `vae/`。权重不随本包发布。 [Wan2.2-TI2V-5B-Diffusers 快照](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/4c6ca6c2ded5c79550a3ca25555efc561112891a)
- 官方配置给出 DiT 的 patch、头宽和层数，以及 VAE 空间压缩比与归一化参数。 [Transformer 配置](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/blob/main/transformer/config.json) · [Wan VAE 配置](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/blob/main/vae/config.json)
- 依赖固定在 Diffusers 0.36.0。核查 WanTransformerBlock、WanAttention、WanTimeTextImageEmbedding 以及 AutoencoderKLWan 的 5B patchify、encode 与 decode 路径。 [Transformer 源码](https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/models/transformers/transformer_wan.py) · [VAE 源码](https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/models/autoencoders/autoencoder_kl_wan.py)
- Wan 原版模型发布资料给出单主干 5B 和对应视频 VAE。 [Wan2.2 官方仓库](https://github.com/Wan-Video/Wan2.2)
- [FrameCrafter](https://github.com/szqwu/FrameCrafter) 仅作背景参考。它在视频生成模型上实现了新视角合成，使用的相机表达及训练路径不能代替此处的 RICE 与内部块因果实验。

## 报告用词

建议称“基于 Wan 初始化的 Atlas 核心机制复现实验”。在没有执行数据时只能报告实现范围和校验状态。即使小场景获得清晰图像，也不能将结果描述为复现 Atlas-14B 性能、验证真实物理规律或完成通用 4D-VLM。
