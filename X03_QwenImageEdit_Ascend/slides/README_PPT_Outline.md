# 项目三 PPT 大纲（模型架构 → 代码实现 → 实验指标 → 优化方向）

1. **封面**：基于昇腾 910B2 部署 `Qwen-Image-Edit-2511` 局部改图实战（附仓库地址与基础环境）。
2. **下载的模型结构与 `config.json` 解析**：`model_index.json`（6 大模块总装配清单）与 `config.json` 核心参数含义（`_class_name`、`torch_dtype`、`num_layers`、`hidden_size`、`in_channels`/`z_dim`、`vocab_size`）。
3. **架构横向对比**：纯文本生成模型（LLM）vs 多模态理解模型（VLM）vs 图像编辑模型（Edit）。
4. **深入 VAE 与提示词改图原理**：VAE 的 Encoder（压缩器）与 Decoder（还原器）、为何关闭 `enable_tiling()`、Cross-Attention 如何根据提示词重画目标区域。
5. **仓库代码解析**：`edit_cli.py` 核心加载与推理代码（`from_pretrained`、`enable_model_cpu_offload`、`resize_keep_aspect`、`synchronize`）及 `sitecustomize.py` 兼容垫片。
6. **整体实验情况与 4 大实测成果**：4 张实测对比图（物品消除、参考图换衣、局部油画风、文本生成热气球）。
7. **输出指标详解**：什么是「峰值显存（HBM Peak, ~39.1/64 GB）」与「耗时（首次 CANN 编译 ~200s vs 稳态 ~65s）」。
8. **常用参数速查表**：`steps`、`cfg`、`seed`、`max_side`、`grow & blur` 的含义与调参影响。
9. **后续优化方向与复现命令汇总**：4 步 Lightning LoRA 加速、去 Offload/量化、自动抠图遮罩（SAM/BEN2）、跨平台对比。
