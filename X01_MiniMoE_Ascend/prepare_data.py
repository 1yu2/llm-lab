import os
import json
import numpy as np
from tokenizers import Tokenizer
from modelscope.hub.file_download import dataset_file_download
from modelscope.hub.api import HubApi

DATA_DIR = "/root/work/X01_MiniMoE_Ascend/data"
CACHE_DIR = "/workspace/cache/ms"
TOK_DIR = os.path.join(DATA_DIR, "tokenizer")
os.makedirs(CACHE_DIR, exist_ok=True)

print("🚀 切换至国内阿里云 ModelScope 直连下载（避开 HF 共享 IP 限流）...")
api = HubApi()
ms_files = [
    f["Path"] for f in api.get_dataset_files("gongjy/minimind_dataset", recursive=True)
    if f.get("Type") == "blob"
]
print("📦 魔搭仓库可用预训练文件:", [f for f in ms_files if "pretrain" in f])

candidates = ["pretrain_t2t_mini.jsonl", "pretrain_hq.jsonl", "pretrain_t2t.jsonl"]
target_file = next((c for c in candidates if c in ms_files), None)
if target_file is None:
    target_file = next(f for f in ms_files if "pretrain" in f and f.endswith(".jsonl"))

print(f"📥 正在从 ModelScope 高速拉取: {target_file} ...")
jsonl_path = dataset_file_download(
    dataset_id="gongjy/minimind_dataset",
    file_path=target_file,
    cache_dir=CACHE_DIR,
)

tokenizer = Tokenizer.from_file(os.path.join(TOK_DIR, "tokenizer.json"))
vocab_size = tokenizer.get_vocab_size()
eos_id = tokenizer.token_to_id("<|im_end|>") or tokenizer.token_to_id("</s>") or 2
print(f"✅ 分词器就绪 | 词表大小: {vocab_size} | EOS ID: {eos_id}")

MAX_LINES = 300000
bin_path = os.path.join(DATA_DIR, "pretrain_zh.bin")

print(f"⚙️ 正在高速切词并打包二进制 memmap 文件 -> {bin_path} ...")
total_tokens = 0
with open(jsonl_path, "r", encoding="utf-8") as f_in, open(bin_path, "wb") as f_out:
    batch_texts = []
    for idx, line in enumerate(f_in):
        if MAX_LINES and idx >= MAX_LINES:
            break
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "text" in obj:
            text = obj["text"].strip()
        elif "conversations" in obj:
            text = "\n".join(m.get("content", "") for m in obj["conversations"]).strip()
        else:
            text = str(next(iter(obj.values()))).strip()
        if text:
            batch_texts.append(text)

        if len(batch_texts) >= 4096:
            encodings = tokenizer.encode_batch(batch_texts)
            chunk = []
            for enc in encodings:
                chunk.extend(enc.ids)
                chunk.append(eos_id)
            arr = np.array(chunk, dtype=np.uint16)
            f_out.write(arr.tobytes())
            total_tokens += len(arr)
            batch_texts.clear()
            if (idx + 1) % 50000 == 0:
                print(f"  已处理 {idx + 1} 条语料 | 累计 Tokens: {total_tokens / 1e6:.2f} M")

    if batch_texts:
        encodings = tokenizer.encode_batch(batch_texts)
        chunk = []
        for enc in encodings:
            chunk.extend(enc.ids)
            chunk.append(eos_id)
        arr = np.array(chunk, dtype=np.uint16)
        f_out.write(arr.tobytes())
        total_tokens += len(arr)

meta = {
    "source_file": target_file,
    "vocab_size": vocab_size,
    "eos_id": eos_id,
    "total_tokens": total_tokens,
    "bin_path": bin_path,
}
with open(os.path.join(DATA_DIR, "meta.json"), "w", encoding="utf-8") as fm:
    json.dump(meta, fm, indent=2, ensure_ascii=False)

print(f"\n🎉 数据打包完成！总 Tokens: {total_tokens / 1e6:.2f} M | 文件体积: {os.path.getsize(bin_path) / 1024**2:.1f} MB")
