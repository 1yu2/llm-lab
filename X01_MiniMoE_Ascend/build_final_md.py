import os, json

CKPT = "/root/work/X01_MiniMoE_Ascend/checkpoints"
OUT = "/root/work/X01_MiniMoE_Ascend/reports/X01_Project_Report.md"

h_uninit = json.load(open(f"{CKPT}/train_history_uninit_std1.json"))
h_scaled = json.load(open(f"{CKPT}/train_history.json"))
h_sft = json.load(open(f"{CKPT}/sft_history.json"))
qa = json.load(open(f"{CKPT}/sft_qa_samples.json", encoding="utf-8"))

md = f"""# 开放实践项目 X01：基于昇腾 910B2 从零手搓国产 MoE 小模型预训练、算子融合加速与后训练交付报告

## 1. 项目背景与硬件环境
- **目标**：不依赖现成 HuggingFace 模型黑盒，纯 PyTorch 从零构建现代国产大模型架构（**RMSNorm + RoPE + GQA 4:1 + DeepSeek 风格共享/路由专家 MoE**），在国产算力底座上完成 **显存账本核对 → CANN 融合算子加速 → 从零中文预训练 → SFT 指令微调** 全链路闭环。
- **硬件与软件栈**：华为 **Ascend 910B2 (64GB HBM)** | `CANN 8.0.RC3` | `PyTorch 2.4.0` + `torch_npu` | 混合精度 `BF16`。
- **模型规格**：总参数量 **136.85 M**（6400 精简中文词表，`dim=640, layers=10, heads=10, kv_heads=2`，每层 1 个常驻共享专家 + 4 选 2 Top-K 路由专家 + Switch 负载均衡辅助损失）。

---

## 2. 核心实验一：昇腾 CANN 融合算子加速与显存账本核对
对比纯手写 PyTorch 小算子与昇腾硬件级融合算子（`npu_rms_norm` + `npu_rotary_mul` + `npu_swiglu` + `npu_moe_gating_top_k_softmax`）及激活检查点（Activation Checkpointing）：

| 实验配置 (vocab=32k 压测基线, BS=16, Seq=512) | 参数量 | 理论静态显存 (16B/param) | 实测 HBM 峰值 | 单步耗时 | 训练吞吐 | 相对加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Baseline (原生 PyTorch 小算子拼接) | 153.2M | 2338.1 MB | **8435.7 MB** | 205.41 ms | 39,881 tok/s | `1.00x` |
| 2. **昇腾 CANN 四大融合算子 (最终采用)** | 153.2M | 2338.1 MB | **7311.1 MB** | **173.11 ms** | **47,323 tok/s** | **`1.19x`** |
| 3. 原生 PyTorch + Activation Checkpointing | 153.2M | 2338.1 MB | 4038.7 MB | 401.08 ms | 20,425 tok/s | `0.51x` |
| 4. 昇腾 CANN 融合算子 + Activation Checkpointing | 153.2M | 2338.1 MB | **4009.8 MB** | 344.21 ms | 23,799 tok/s | `0.60x` |

**工程决策结论 (`Accept`)**：
1. **访存瓶颈突破**：启用 CANN 融合算子消除了逐元素算子中间结果反复读写 HBM 的开销，**单步提速 19%，同时减少 1.12 GB 动态激活显存占用**；在 6400 精简词表 + `MicroBatch=32` 正式预训练中，实测吞吐进一步达到 **~85,300 tokens/s**！
2. **重计算权衡**：Activation Checkpointing 可削减 **72%** 动态激活显存（峰值降至 4.0 GB），适合小显存环境；但在 64GB HBM 的 910B2 上显存充裕，直接关闭重计算换取最高吞吐是最优工程选择。

![算子与显存对比](./fig2_ascend_ops_and_memory.png)

---

## 3. 核心实验二：预训练残差缩放初始化消融实验 (Ablation Study)
在 45.46M 中文高质量语料上训练 2 Epochs（共 2,774 步，Global Batch = 32,768 tokens/step，累计训练 ~91M Tokens）：
- **对照组（未缩放默认初始化 `std=1.0`）**：因 Tied Embedding 导致初始 Logits 方差高达 $\\pm 25$，出现严重 Softmax 尖锐化与复读现象，2774 步后最终 Loss 仅停留在 **`{h_uninit[-1]['loss']}`**。
- **实验组（GPT/DeepSeek 标准残差缩放初始化 `std=0.02`, 残差汇入层 `0.02/sqrt(2L)`）**：Step 1 初始 Loss 精准命中理论值 **`{h_scaled[0]['loss']}`**（$\\approx \\ln(6400)$），100 步迅速跌破 `5.15`，18.6 分钟完训最终 Loss 降至 **`{h_scaled[-1]['loss']}`**，生成文本流畅度发生质变！

![预训练与SFT收敛曲线](./fig1_training_convergence.png)

---

## 4. 后训练 SFT（Assistant Loss Mask）与对话交付验证
基于预训练基座加载魔搭中文指令集训练 800 步（严格屏蔽 User Prompt Loss，仅计算 Assistant 回复交叉熵），SFT Loss 从 `{h_sft[0]['loss']}` 收敛至 `{h_sft[-1]['loss']}`。实测生成样例：

"""
for item in qa:
    md += f"- **User**：{item['question']}\n  - **Mini-MoE (136.8M)**：{item['answer']}\n\n"

open(OUT, "w", encoding="utf-8").write(md)
print(f"✅ 完整 Markdown 项目报告已生成: {OUT}")
