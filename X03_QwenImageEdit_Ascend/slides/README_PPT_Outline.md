# 项目三 PPT 大纲（零基础大白话版）

1. **封面**：在昇腾 910B2 上搭建“指哪改哪”的 AI 局部改图工具。
2. **4 个效果目标**：抹掉多余物体（`4.png`）、按参考图换衣（`2-clothes.png`）、局部换油画风（`1-style.png`）、看文字加红色热气球（`3.png`）。
3. **模型全貌与 Checkpoint 解析**：`Qwen-Image-Edit-2511`（53.8 GB BF16 全家桶，专为指令改图设计）、为什么权重拆成 `.safetensors` 分片（Checkpoint Shards）、为什么选 `QwenImageEditPlusPipeline`。
4. **大白话拆解 5 个核心概念**：
   - **Text/Vision Encoder（Qwen2.5-VL）** = 眼睛和翻译官
   - **Transformer（MMDiT）** = 真正动笔的画师
   - **VAE** = 压缩包与还原器（及为何关闭 `enable_tiling`）
   - **Scheduler** = 画画节拍器
   - **BF16 + CPU Offload** = 省空间账本 + 轮流上场
5. **局部融合原理**：整张图直接交卷 vs PS 套索外扩 + 边缘涂虚（羽化）贴回高清原图。
6. **翻译小补丁 `sitecustomize.py`**：解决新画图库与老版 PyTorch 2.4 / 昇腾算子之间“鸡同鸭讲”的问题。
7. **文件放哪 & 怎么分工**：代码和 5 张示例图（`assets/`）放 50GB `/root/work`；53.8GB 模型和环境放 2.4TB `/workspace`；终端操作 vs Notebook 操作。
8. **4 个最容易踩的坑**：磁盘配额、关闭切块拼图解码（`enable_tiling`）、锁定版本、启动 WebUI 前清掉代理。
9. **核心指标怎么看**：耗时（首次芯片编译 vs 之后稳态）、最高显存（~39GB/64GB 防爆内存）、`AICore(%)`（确认跑在芯片上）、Steps/CFG（修几遍与多听话）。
10. **零基础 4 步学习安排**：搭地基（20 分钟）-> 跑通 4 案例（20 分钟）-> 看指标改提示词（10 分钟）-> 开网页画板体验（10 分钟）。
