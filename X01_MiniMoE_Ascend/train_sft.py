import os
import json
import math
import time
import random
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from safetensors.torch import load_file, save_file
from modelscope.hub.file_download import dataset_file_download
from modelscope.hub.api import HubApi

from src.infra_utils import get_device, sync_device
from src.model import MiniMoEConfig, MiniMoEForCausalLM

DATA_DIR = "/root/work/X01_MiniMoE_Ascend/data"
CKPT_DIR = "/root/work/X01_MiniMoE_Ascend/checkpoints"
CACHE_DIR = "/workspace/cache/ms"

def download_sft_data():
    api = HubApi()
    ms_files = [f["Path"] for f in api.get_dataset_files("gongjy/minimind_dataset", recursive=True) if f.get("Type") == "blob"]
    candidates = ["sft_mini_512.jsonl", "sft_512.jsonl", "sft_t2t_mini.jsonl"]
    target = next((c for c in candidates if c in ms_files), None)
    if target is None:
        target = next(f for f in ms_files if "sft" in f and f.endswith(".jsonl"))
    print(f"📥 正在从 ModelScope 拉取中文 SFT 对话数据集: {target} ...")
    return dataset_file_download(dataset_id="gongjy/minimind_dataset", file_path=target, cache_dir=CACHE_DIR)

def build_sft_samples(jsonl_path, tokenizer, max_len=512, max_samples=40000):
    im_start = tokenizer.token_to_id("<|im_start|>") or 1
    im_end = tokenizer.token_to_id("<|im_end|>") or 2
    user_prefix = tokenizer.encode("user\n").ids
    asst_prefix = tokenizer.encode("assistant\n").ids
    nl_ids = tokenizer.encode("\n").ids

    samples = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if len(samples) >= max_samples:
                break
            obj = json.loads(line)
            convs = obj.get("conversations", [])
            if len(convs) < 2:
                continue
            input_ids, labels = [], []
            for turn in convs:
                role = turn.get("role", turn.get("from", ""))
                content = turn.get("content", turn.get("value", "")).strip()
                c_ids = tokenizer.encode(content).ids
                if role in ("user", "human"):
                    seg = [im_start] + user_prefix + c_ids + [im_end] + nl_ids
                    input_ids.extend(seg)
                    labels.extend([-100] * len(seg))  # 用户提问全部 Mask 掉不算 Loss！
                elif role in ("assistant", "gpt"):
                    prefix = [im_start] + asst_prefix
                    suffix = c_ids + [im_end] + nl_ids
                    input_ids.extend(prefix + suffix)
                    labels.extend([-100] * len(prefix) + suffix)  # 只对 Assistant 回答内容与结束符算 Loss！
            if len(input_ids) > 16 and any(x != -100 for x in labels[:max_len]):
                input_ids = input_ids[:max_len]
                labels = labels[:max_len]
                samples.append((input_ids, labels))
    print(f"✅ SFT 样本构建完成（严格启用 Assistant Loss Mask）| 有效对话数: {len(samples)}")
    return samples

def collate_batch(batch, pad_id=0, max_len=512, device="npu:0"):
    bs = len(batch)
    x = torch.full((bs, max_len), pad_id, dtype=torch.long)
    y = torch.full((bs, max_len), -100, dtype=torch.long)
    for i, (ids, lbs) in enumerate(batch):
        n = len(ids)
        x[i, :n] = torch.tensor(ids, dtype=torch.long)
        y[i, :n] = torch.tensor(lbs, dtype=torch.long)
    return x.to(device), y.to(device)

@torch.no_grad()
def chat_reply(model, tokenizer, question: str, device, max_new_tokens=128):
    model.eval()
    im_start = tokenizer.token_to_id("<|im_start|>") or 1
    im_end = tokenizer.token_to_id("<|im_end|>") or 2
    prompt_ids = (
        [im_start] + tokenizer.encode("user\n" + question).ids + [im_end]
        + tokenizer.encode("\n").ids + [im_start] + tokenizer.encode("assistant\n").ids
    )
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = []
    for _ in range(max_new_tokens):
        logits, _ = model(x[:, -model.cfg.max_seq_len :])
        next_logits = logits[:, -1, :] / 0.7
        # 轻微重复惩罚，让表达更自然
        for gid in set(generated[-32:]):
            next_logits[0, gid] /= 1.15
        top_v, _ = torch.topk(next_logits, k=15)
        next_logits[next_logits < top_v[:, [-1]]] = -float("Inf")
        next_id = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
        tid = next_id.item()
        if tid == im_end:
            break
        generated.append(tid)
        x = torch.cat([x, next_id], dim=1)
    model.train()
    return tokenizer.decode(generated).strip()

def main():
    device = get_device()
    tokenizer = Tokenizer.from_file(os.path.join(DATA_DIR, "tokenizer", "tokenizer.json"))
    cfg_dict = json.load(open(os.path.join(CKPT_DIR, "config.json"), "r", encoding="utf-8"))
    cfg = MiniMoEConfig(**cfg_dict)

    model = MiniMoEForCausalLM(cfg)
    state = load_file(os.path.join(CKPT_DIR, "minimoe_pretrain_bf16.safetensors"))
    model.load_state_dict(state, strict=False)
    model.lm_head.weight = model.tok_emb.weight
    model = model.to(device=device, dtype=torch.bfloat16)

    sft_jsonl = download_sft_data()
    samples = build_sft_samples(sft_jsonl, tokenizer, max_len=cfg.max_seq_len, max_samples=40000)

    batch_size = 32
    total_steps = 800  # 25,600 条高质量对话样本，910B2 约 2.5 分钟训完
    max_lr, min_lr = 1.5e-4, 1.5e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.05)

    print(f"🚀 启动昇腾 910B2 SFT 监督微调 | 总步数: {total_steps} | Batch Size: {batch_size}")
    sft_history = []
    t0 = time.perf_counter()

    for step in range(1, total_steps + 1):
        progress = step / total_steps
        lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch_data = random.sample(samples, batch_size)
        bx, by = collate_batch(batch_data, max_len=cfg.max_seq_len, device=device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, loss = model(bx, labels=by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 50 == 0 or step == 1:
            sync_device()
            print(f"SFT Step {step:3d}/{total_steps} | Loss: {loss.item():.4f} | LR: {lr:.2e}", flush=True)
            sft_history.append({"step": step, "loss": round(loss.item(), 4)})

    elapsed_min = (time.perf_counter() - t0) / 60.0
    sft_ckpt = os.path.join(CKPT_DIR, "minimoe_sft_bf16.safetensors")
    save_file({k: v.contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}, sft_ckpt)
    json.dump(sft_history, open(os.path.join(CKPT_DIR, "sft_history.json"), "w"), indent=2)

    print(f"\n🎉 SFT 微调完成 (耗时 {elapsed_min:.1f} 分钟)！开始现场对话验收测试：\n" + "=" * 60)
    test_questions = [
        "请简单介绍一下什么是人工智能？",
        "如何保持健康的饮食和生活习惯？",
        "为什么地球上会有四季的变化？",
        "给我三条提高学习效率的建议。",
    ]
    qa_results = []
    for q in test_questions:
        ans = chat_reply(model, tokenizer, q, device)
        print(f"👤 User     : {q}\n🤖 Mini-MoE : {ans}\n" + "-" * 60)
        qa_results.append({"question": q, "answer": ans})

    json.dump(qa_results, open(os.path.join(CKPT_DIR, "sft_qa_samples.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
