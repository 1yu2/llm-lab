import os, time, torch, torch_npu
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from diffusers import QwenImageEditPlusPipeline

ASSETS = "/root/work/X03_QwenImageEdit_Ascend/assets"
OUT = "/root/work/X03_QwenImageEdit_Ascend/outputs"

def resize_keep_aspect(img, max_side=896):
    w, h = img.size
    scale = max_side / max(w, h)
    nw = max(16, int(round(w * scale / 16)) * 16)
    nh = max(16, int(round(h * scale / 16)) * 16)
    return img.resize((nw, nh), Image.LANCZOS)

def save_pair(orig, out, path):
    w, h = orig.size
    canvas = Image.new("RGB", (w * 2, h), (255, 255, 255))
    canvas.paste(orig.convert("RGB"), (0, 0))
    canvas.paste(out.convert("RGB").resize((w, h), Image.LANCZOS), (w, 0))
    canvas.save(path)

def blend_with_mask(orig, out, box, grow=40, blur=20):
    w, h = orig.size
    out_full = out.convert("RGB").resize((w, h), Image.LANCZOS)
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    x0, y0, x1, y1 = box
    draw.rectangle([max(0, x0 - grow), max(0, y0 - grow), min(w, x1 + grow), min(h, y1 + grow)], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=blur))
    return Image.composite(out_full, orig.convert("RGB"), mask)

torch.npu.set_device(0)
pipe = QwenImageEditPlusPipeline.from_pretrained("/workspace/cache/ms/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload(device="npu:0")

# 1. 示例 1: 4.png 物品消除 (保持原图16:9宽高比 + 遮罩外100%保留原图)
img4 = Image.open(f"{ASSETS}/4.png").convert("RGB")
t0 = time.perf_counter()
out4 = pipe(
    image=[resize_keep_aspect(img4, 896)],
    prompt="去掉桌面右下角写着WELCOME的白色小票纸条，保持桌面干净，保持浅米色卡通桌面背景不变",
    negative_prompt=" ",
    num_inference_steps=20,
    true_cfg_scale=4.0,
    generator=torch.Generator(device="cpu").manual_seed(42),
).images[0]
torch.npu.synchronize()
res4 = blend_with_mask(img4, out4, (1590, 640, 1880, 850), grow=40, blur=20)
save_pair(img4, res4, f"{OUT}/case1_4_remove_v4.png")
print(f"V4_DONE case1_4_remove_v4.png: {time.perf_counter()-t0:.2f}s", flush=True)

# 2. 示例 3: 1-style.png 风格化局部重绘 (对齐原Notebook: 下半部分针织开衫改为油画风格，脸部和背景保持照片质感)
img1 = Image.open(f"{ASSETS}/1-style.png").convert("RGB")
t0 = time.perf_counter()
out1 = pipe(
    image=[resize_keep_aspect(img1, 896)],
    prompt="只把人物下半部分穿着的棕色针织开衫改为厚涂油画笔触风格，保持人物面部、头发、手臂、白色咖啡杯和浅灰色背景墙完全不变",
    negative_prompt=" ",
    num_inference_steps=20,
    true_cfg_scale=4.0,
    generator=torch.Generator(device="cpu").manual_seed(42),
).images[0]
torch.npu.synchronize()
save_pair(img1, out1, f"{OUT}/case3_1style_v4.png")
print(f"V4_DONE case3_1style_v4.png: {time.perf_counter()-t0:.2f}s", flush=True)

# 3. 示例 4: 3.png 文本引导局部生成 (保持原图宽高比 + 蓝天中生成完整红色热气球)
img3 = Image.open(f"{ASSETS}/3.png").convert("RGB")
t0 = time.perf_counter()
out3 = pipe(
    image=[resize_keep_aspect(img3, 896)],
    prompt="在左上角蓝天空白处生成一个小巧、远景视角的完整红色热气球，水彩手绘插画风格，气球顶部与画面上边缘留出充足蓝天空白，保持教堂、树木、河流和小船完全不变",
    negative_prompt=" ",
    num_inference_steps=20,
    true_cfg_scale=4.0,
    generator=torch.Generator(device="cpu").manual_seed(42),
).images[0]
torch.npu.synchronize()
save_pair(img3, out3, f"{OUT}/case4_3_balloon_v4.png")
print(f"V4_DONE case4_3_balloon_v4.png: {time.perf_counter()-t0:.2f}s", flush=True)
