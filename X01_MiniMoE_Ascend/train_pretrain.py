import os
import json
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from safetensors.torch import save_file

from src.infra_utils import get_device, sync_device, reset_peak_memory, get_peak_memory_mb, print_memory_ledger
from src.model import MiniMoEConfig, MiniMoEForCausalLM

DATA_DIR = "/root/work/X01_MiniMoE_Ascend/data"
CKPT_DIR = "/root/work/X01_MiniMoE_Ascend/checkpoints"
os.makedirs(CKPT_DIR, exist_ok=True)


class MemmapDataset:
    """零拷贝二进制预训练切片器"""
    def __init__(self, bin_path: str, seq_len: int):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.max_start = len(self.data) - seq_len - 1

    def sample_batch(self, batch_size: int, device: torch.device) -> torch.Tensor:
        ix = np.random.randint(0, self.max_start, size=(batch_size,))
        batch = np.stack([self.data[i : i + self.seq_len].astype(np.int64) for i in ix])
        return torch.from_numpy(batch).to(device, non_blocking=True)


@torch.no_grad()
def generate_sample(model, tokenizer, prompt: str, device, max_new_tokens=48, temperature=0.8):
    model.eval()
    ids = tokenizer.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        logits, _ = model(x[:, -model.cfg.max_seq_len :])
        next_logits = logits[:, -1, :] / temperature
        top_v, _ = torch.topk(next_logits, k=20)
        next_logits[next_logits < top_v[:, [-1]]] = -float("Inf")
        probs = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, next_id], dim=1)
        if next_id.item() == 2:
            break
    text = tokenizer.decode(x[0].tolist())
    model.train()
    return text.replace("\n", " ")


def get_cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main():
    device = get_device()
    meta = json.load(open(os.path.join(DATA_DIR, "meta.json"), "r", encoding="utf-8"))
    tokenizer = Tokenizer.from_file(os.path.join(DATA_DIR, "tokenizer", "tokenizer.json"))

    seq_len = 512
    micro_batch = 32       # 64GB HBM 轻松吃下 batch=32
    grad_accum = 2         # 等效 Global Batch = 32 * 2 * 512 = 32,768 tokens/step
    tokens_per_step = micro_batch * grad_accum * seq_len
    epochs = 2
    total_steps = int((meta["total_tokens"] * epochs) // tokens_per_step)  # ~2770 步，约 20~25 分钟
    max_lr, min_lr, warmup_steps = 5e-4, 5e-5, 100

    cfg = MiniMoEConfig(
        vocab_size=meta["vocab_size"],  # 6400
        dim=640,
        n_layers=10,
        n_heads=10,
        n_kv_heads=2,
        intermediate_size=1280,
        n_routed_experts=4,
        top_k=2,
        n_shared_experts=1,
        max_seq_len=seq_len,
        use_fused_ops=True,  # 开启昇腾 CANN 融合算子加速
        use_ckpt=False,
    )

    torch.manual_seed(42)
    np.random.seed(42)
    model = MiniMoEForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1)
    dataset = MemmapDataset(meta["bin_path"], seq_len=seq_len)

    print(f"🔥 启动昇腾 910B2 从零预训练 | 总步数: {total_steps} (~{epochs} Epochs) | Global Batch: {tokens_per_step} tokens/step")
    print("📝 Step 0 (训练前随机初始化采样):", generate_sample(model, tokenizer, "人工智能是", device))

    reset_peak_memory()
    history = []
    t_start = time.perf_counter()
    t_window = t_start

    for step in range(1, total_steps + 1):
        lr = get_cosine_lr(step - 1, total_steps, max_lr, min_lr, warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum):
            batch = dataset.sample_batch(micro_batch, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                _, loss = model(batch, labels=batch)
                loss = loss / grad_accum
            loss.backward()
            loss_accum += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        optimizer.step()

        if step == 5:
            sync_device()
            print_memory_ledger(model)

        if step % 50 == 0 or step == 1:
            sync_device()
            now = time.perf_counter()
            window_steps = 1 if step == 1 else 50
            tps = (window_steps * tokens_per_step) / (now - t_window)
            t_window = now
            eta_min = ((total_steps - step) * tokens_per_step / max(tps, 1.0)) / 60.0
            peak_mb = get_peak_memory_mb()
            print(
                f"Step {step:4d}/{total_steps} | Loss: {loss_accum:.4f} | LR: {lr:.2e} | "
                f"GradNorm: {grad_norm:.2f} | 吞吐: {tps:6.0f} tok/s | HBM: {peak_mb:.0f}MB | ETA: {eta_min:.1f}m",
                flush=True,
            )
            history.append({"step": step, "loss": round(loss_accum, 4), "lr": lr, "tps": round(tps, 1)})

        if step % 300 == 0 or step == total_steps:
            s1 = generate_sample(model, tokenizer, "人工智能的发展", device)
            s2 = generate_sample(model, tokenizer, "太阳系中的地球", device)
            print(f"\n✨ [Step {step} 现场续写测试]")
            print(f"   Prompt 1 -> {s1}")
            print(f"   Prompt 2 -> {s2}\n", flush=True)
            t_window = time.perf_counter()

    total_min = (time.perf_counter() - t_start) / 60.0
    ckpt_path = os.path.join(CKPT_DIR, "minimoe_pretrain_bf16.safetensors")
    # 注意 tied weights 保存时 clone 或用 safetensors 处理共享指针
    state_dict = {k: v.contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(state_dict, ckpt_path)
    with open(os.path.join(CKPT_DIR, "config.json"), "w", encoding="utf-8") as fc:
        json.dump(cfg.__dict__, fc, indent=2)
    with open(os.path.join(CKPT_DIR, "train_history.json"), "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    print(f"🏆 预训练圆满完成！总耗时: {total_min:.1f} 分钟 | 权重已保存至: {ckpt_path}")

if __name__ == "__main__":
    main()
