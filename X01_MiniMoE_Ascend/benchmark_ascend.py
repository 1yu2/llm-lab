import time
import torch
from src.infra_utils import get_device, sync_device, reset_peak_memory, print_memory_ledger
from src.model import MiniMoEConfig, MiniMoEForCausalLM

def run_case(name: str, use_fused: bool, use_ckpt: bool, batch_size=16, seq_len=512, steps=20):
    device = get_device()
    cfg = MiniMoEConfig(
        vocab_size=32000, dim=640, n_layers=10, n_heads=10, n_kv_heads=2,
        intermediate_size=1280, n_routed_experts=4, top_k=2, n_shared_experts=1,
        max_seq_len=seq_len, use_fused_ops=use_fused, use_ckpt=use_ckpt
    )
    torch.manual_seed(42)
    model = MiniMoEForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)

    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, loss = model(x, labels=x)
        loss.backward()
        optimizer.step()
    sync_device()
    reset_peak_memory()

    t0 = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, loss = model(x, labels=x)
        loss.backward()
        optimizer.step()
    sync_device()
    elapsed = time.perf_counter() - t0

    step_ms = (elapsed / steps) * 1000
    tok_per_sec = (batch_size * seq_len * steps) / elapsed
    ledger = print_memory_ledger(model)
    loss_val = loss.item()
    del model, optimizer, x
    return {
        "name": name, "params_m": ledger["total_params_m"],
        "static_mb": ledger["static_mb"], "peak_mb": ledger["peak_mb"],
        "step_ms": step_ms, "tok_s": tok_per_sec, "loss": loss_val,
    }

if __name__ == "__main__":
    print(f"🚀 运行设备: {get_device()} | 开始执行 Mini-MoE (~100M) 四组对照实验...")
    cases = [
        ("1. Baseline (原生PyTorch算子)", False, False),
        ("2. 昇腾CANN融合算子 (RMSNorm+RoPE+SwiGLU+MoEGate)", True, False),
        ("3. 原生PyTorch + Activation Checkpointing", False, True),
        ("4. 昇腾CANN融合算子 + Activation Checkpointing", True, True),
    ]
    results = [run_case(*c) for c in cases]
    base_tps = results[0]["tok_s"]

    md_lines = [
        "# 昇腾 910B2 Mini-MoE (~100M) 预训练算子与显存优化实测报告\n",
        "| 实验组 | 参数量(M) | 理论静态显存(MB) | 实测HBM峰值(MB) | 单步耗时(ms) | 训练吞吐(tokens/s) | 相对加速比 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        speedup = r["tok_s"] / base_tps
        md_lines.append(
            f"| {r['name']} | {r['params_m']:.1f} | {r['static_mb']:.1f} | "
            f"**{r['peak_mb']:.1f}** | {r['step_ms']:.2f} | **{r['tok_s']:.0f}** | `{speedup:.2f}x` |"
        )

    report = "\n".join(md_lines)
    print("\n" + report + "\n")
    with open("benchmark_report.md", "w", encoding="utf-8") as f:
        f.write(report)
    print("✅ 报告已自动保存至 /root/work/X01_MiniMoE_Ascend/benchmark_report.md")
