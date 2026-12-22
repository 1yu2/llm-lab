import os, time, torch, torch_npu
import numpy as np
import gradio as gr
import gradio.networking as _gn
from PIL import Image, ImageFilter
from diffusers import QwenImageEditPlusPipeline

ASSETS = "/root/work/X03_QwenImageEdit_Ascend/assets"
MODEL_DIR = "/workspace/cache/ms/Qwen-Image-Edit-2511"

print("⏳ 正在加载 Qwen-Image-Edit-2511 到昇腾 910B2 (npu:0)...", flush=True)
torch.npu.set_device(0)
pipe = QwenImageEditPlusPipeline.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload(device="npu:0")
print("✅ 模型加载就绪！", flush=True)

def resize_keep_aspect(img: Image.Image, max_side: int = 896) -> Image.Image:
    w, h = img.size
    scale = max_side / max(w, h)
    nw = max(16, int(round(w * scale / 16)) * 16)
    nh = max(16, int(round(h * scale / 16)) * 16)
    return img.resize((nw, nh), Image.LANCZOS)

def extract_mask(editor_val, size):
    if not isinstance(editor_val, dict):
        return None
    layers = editor_val.get("layers") or []
    if not layers:
        return None
    w, h = size
    mask_acc = np.zeros((h, w), dtype=np.uint8)
    for layer in layers:
        if layer is None:
            continue
        arr = np.array(layer.convert("RGBA").resize((w, h), Image.NEAREST))
        alpha = arr[:, :, 3]
        mask_acc = np.maximum(mask_acc, (alpha > 10).astype(np.uint8) * 255)
    if mask_acc.max() == 0:
        return None
    return Image.fromarray(mask_acc, mode="L")

def run_edit(editor_val, ref_img, prompt, steps, cfg, blur_radius, seed):
    if editor_val is None:
        raise gr.Error("请先上传主图！")
    bg = editor_val.get("background") if isinstance(editor_val, dict) else editor_val
    if bg is None:
        raise gr.Error("主图不能为空！")
    orig = bg.convert("RGB")
    mask = extract_mask(editor_val, orig.size)

    images = [resize_keep_aspect(orig, 896)]
    if ref_img is not None:
        images.append(resize_keep_aspect(ref_img.convert("RGB"), 896))

    torch.npu.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    out = pipe(
        image=images,
        prompt=prompt.strip(),
        negative_prompt=" ",
        num_inference_steps=int(steps),
        true_cfg_scale=float(cfg),
        generator=torch.Generator(device="cpu").manual_seed(int(seed)),
    ).images[0]
    torch.npu.synchronize()
    elapsed = time.perf_counter() - t0
    hbm_gb = torch.npu.max_memory_allocated(0) / (1024 ** 3)

    out_full = out.convert("RGB").resize(orig.size, Image.LANCZOS)
    if mask is not None:
        soft_mask = mask.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))
        final_img = Image.composite(out_full, orig, soft_mask)
        mode_str = "局部遮罩融合 (遮罩外100%保留原图)"
    else:
        final_img = out_full
        mode_str = "全图语义编辑"

    info = f"✅ 完成！模式: {mode_str} | 耗时: {elapsed:.2f}s | 峰值 HBM: {hbm_gb:.2f} GB"
    return final_img, info

with gr.Blocks(title="昇腾 910B2 · Qwen-Image-Edit 局部重绘 WebUI") as demo:
    gr.Markdown("# 🎨 昇腾 910B2 × Qwen-Image-Edit-2511 局部重绘 WebUI\n上传主图（可用画笔涂抹遮罩；不涂则全图语义编辑），可选参考图与提示词。")
    with gr.Row():
        with gr.Column(scale=1):
            editor = gr.ImageEditor(label="主图与涂抹遮罩", type="pil", brush=gr.Brush(colors=["#FFFFFF"], default_size=40))
            ref_in = gr.Image(label="参考图（可选，如换衣参考图）", type="pil")
        with gr.Column(scale=1):
            out_img = gr.Image(label="生成结果", type="pil")
            status_box = gr.Textbox(label="运行状态 / 昇腾性能指标", interactive=False)
    prompt_in = gr.Textbox(label="编辑指令 (Prompt)", placeholder="例如：去掉桌面右下角的白色小票 / 将针织开衫替换为油画风格...")
    with gr.Row():
        steps_in = gr.Slider(4, 30, value=20, step=1, label="采样步数 (Steps)")
        cfg_in = gr.Slider(1.0, 7.0, value=4.0, step=0.5, label="CFG Scale")
        blur_in = gr.Slider(0, 40, value=20, step=2, label="遮罩边缘羽化 (Blur)")
        seed_in = gr.Number(value=42, precision=0, label="Seed")
    run_btn = gr.Button("🚀 开始局部重绘", variant="primary")
    run_btn.click(run_edit, inputs=[editor, ref_in, prompt_in, steps_in, cfg_in, blur_in, seed_in], outputs=[out_img, status_box])

    gr.Examples(
        examples=[
            [f"{ASSETS}/4.png", None, "去掉桌面右下角写着WELCOME的白色小票纸条，保持桌面干净，保持浅米色卡通桌面背景不变"],
            [f"{ASSETS}/2-clothes.png", f"{ASSETS}/2-clothes-Reference.png", "将第一张图中人物穿的衣服替换为第二张参考图中的服装样式，保持人物面部特征、姿势和背景完全不变"],
            [f"{ASSETS}/1-style.png", None, "只把人物下半部分穿着的棕色针织开衫改为厚涂油画笔触风格，保持人物面部、头发、手臂、白色咖啡杯和浅灰色背景墙完全不变"],
            [f"{ASSETS}/3.png", None, "在左上角蓝天空白处生成一个小巧、远景视角的完整红色热气球，水彩手绘插画风格，气球顶部与画面上边缘留出充足蓝天空白，保持教堂、树木、河流和小船完全不变"],
        ],
        inputs=[editor, ref_in, prompt_in],
        cache_examples=False,
    )

if __name__ == "__main__":
    _gn.url_ok = lambda *a, **kw: True
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
