# 项目三 PPT 大纲：基于昇腾 910B2 的 Qwen-Image-Edit 局部重绘零基础实战

1. **封面**：项目定位（国产算力 Ascend 910B2 + Qwen-Image-Edit-2511）、核心产出（Notebook + WebUI + 锁定依赖）。
2. **项目目标与 4 类实测成果**：物品消除（`4.png`）、参考图换衣（`2-clothes.png`）、风格化局部重绘（`1-style.png`）、文本引导生成（`3.png`）。
3. **知识点 1 — 模型架构**：Qwen2.5-VL（多模态编码）+ MMDiT Transformer（潜空间去噪）+ 3D VAE（像素编解码），以及为何选用 `QwenImageEditPlusPipeline`。
4. **知识点 2 — 局部重绘原理**：全图语义编辑 vs 遮罩外扩（Mask Grow）+ 高斯羽化融合（`blend_with_mask`）的适用场景与优劣。
5. **知识点 3 — 910B2 适配与 `sitecustomize.py`**：PyTorch 2.4.0 ↔ Diffusers 0.37.0 与 CANN 8.0.RC3 的 4 项核心兼容修复。
6. **实操分工（终端 vs Notebook）**：
   - 终端：建虚拟环境、装 `requirements.txt`、放垫片、ModelScope 下载 53.8 GB 模型、启动 WebUI。
   - Notebook：选内核、硬件体检、逐格运行 4 个案例、观测耗时与显存。
7. **避坑清单**：50 GB 持久化盘 vs 2.4 TB 临时盘、关闭 `vae.enable_tiling()` 消除网格线、锁定依赖防 `HTTP 500`、启动 WebUI 前 `unset` 代理。
8. **关键指标与作用**：推理耗时（区分首次 CANN 编译 vs 稳态）、峰值 HBM 显存（防 OOM）、`npu-smi` AICore 利用率、Steps/CFG 调参权衡。
9. **零基础 4 步学习路线**：第 1 步环境与模型 -> 第 2 步 Notebook 4 案例 -> 第 3 步指标与调参 -> 第 4 步 WebUI 体验。
10. **总结与仓库文件导航**。
