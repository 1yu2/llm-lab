import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CKPT_DIR = "/root/work/X01_MiniMoE_Ascend/checkpoints"
OUT_DIR = "/root/work/X01_MiniMoE_Ascend/reports"
os.makedirs(OUT_DIR, exist_ok=True)

h_uninit = json.load(open(os.path.join(CKPT_DIR, "train_history_uninit_std1.json")))
h_scaled = json.load(open(os.path.join(CKPT_DIR, "train_history.json")))
h_sft = json.load(open(os.path.join(CKPT_DIR, "sft_history.json")))
qa_list = json.load(open(os.path.join(CKPT_DIR, "sft_qa_samples.json"), encoding="utf-8"))

# 图1: 预训练初始化消融对比 + SFT Loss 收敛曲线
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=180)
ax1.plot([x["step"] for x in h_uninit], [x["loss"] for x in h_uninit], label="Unscaled Init (std=1.0, Logits Explosion)", color="#d9534f", linestyle="--", linewidth=2)
ax1.plot([x["step"] for x in h_scaled], [x["loss"] for x in h_scaled], label="Scaled Residual Init (std=0.02 / sqrt(2L))", color="#0275d8", linewidth=2.5)
ax1.set_title("Pre-training Loss Ablation on Ascend 910B2 (~83k tok/s)", fontsize=11, fontweight="bold")
ax1.set_xlabel("Training Steps (32,768 tokens/step)")
ax1.set_ylabel("Cross-Entropy + MoE Aux Loss")
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot([x["step"] for x in h_sft], [x["loss"] for x in h_sft], label="SFT Loss (Assistant Loss Mask)", color="#5cb85c", linewidth=2.5)
ax2.set_title("Post-training SFT Convergence (136.8M Mini-MoE)", fontsize=11, fontweight="bold")
ax2.set_xlabel("SFT Steps")
ax2.set_ylabel("Masked Cross-Entropy Loss")
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
fig1_path = os.path.join(OUT_DIR, "fig1_training_convergence.png")
plt.savefig(fig1_path)
plt.close()

# 图2: 昇腾 CANN 融合算子与 Activation Checkpointing 吞吐/显存对比图
labels = ["PyTorch\nBaseline", "Ascend CANN\nFused Ops", "PyTorch\n+ Act Ckpt", "CANN Fused\n+ Act Ckpt"]
tps_vals = [39881, 47323, 20425, 23799]
mem_vals = [8435.7, 7311.1, 4038.7, 4009.8]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=180)
bars1 = ax1.bar(labels, tps_vals, color=["#6c757d", "#0275d8", "#adb5bd", "#5bc0de"], width=0.55)
ax1.set_title("Training Throughput (tokens/s) — Higher is Better", fontsize=11, fontweight="bold")
ax1.set_ylabel("Tokens / Second")
ax1.bar_label(bars1, fmt="%d", padding=3)
ax1.set_ylim(0, 56000)
ax1.grid(axis="y", alpha=0.3)

bars2 = ax2.bar(labels, mem_vals, color=["#f0ad4e", "#5cb85c", "#0275d8", "#292b2c"], width=0.55)
ax2.axhline(2338.1, color="#d9534f", linestyle="--", label="Static Ledger (Weights+Grads+AdamW = 2338 MB)")
ax2.set_title("Peak HBM Memory Usage (MB) — Lower is Better", fontsize=11, fontweight="bold")
ax2.set_ylabel("HBM Peak Memory (MB)")
ax2.bar_label(bars2, fmt="%.0f MB", padding=3)
ax2.set_ylim(0, 10000)
ax2.legend(loc="upper right", fontsize=8.5)
ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
fig2_path = os.path.join(OUT_DIR, "fig2_ascend_ops_and_memory.png")
plt.savefig(fig2_path)
plt.close()

print(f"📊 高清图表已生成:\n  1. {fig1_path}\n  2. {fig2_path}")
