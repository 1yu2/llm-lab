import argparse
import time
import torch
import torch_npu
from PIL import Image, ImageDraw, ImageFilter
from diffusers import QwenImageEditPlusPipeline

MODEL_DIR = "/workspace/cache/ms/Qwen-Image-Edit-2511"


def resize_keep_aspect(img: Image.Image, max_side: int = 896) -> Image.Image:
    w, h = img.size
    scale = max_side / max(w, h)
    nw = max(16, int(round(w * scale / 16)) * 16)
    nh = max(16, int(round(h * scale / 16)) * 16)
    return img.resize((nw, nh), Image.LANCZOS)


def blend_with_mask(orig: Image.Image, out: Image.Image, box, grow: int = 40, blur: int = 20) -> Image.Image:
    w, h = orig.size
    out_full = out.convert("RGB").resize((w, h), Image.LANCZOS)
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    x0, y0, x1, y1 = box
    draw.rectangle([max(0, x0 - grow), max(0, y0 - grow), min(w, x1 + grow), min(h, y1 + grow)], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=blur))
    return Image.composite(out_full, orig.convert("RGB"), mask)


def save_pair(orig: Image.Image, result: Image.Image, path: str) -> None:
    w, h = orig.size
    canvas = Image.new("RGB", (w * 2, h), (255, 255, 255))
    canvas.paste(orig.convert("RGB"), (0, 0))
    canvas.paste(result.convert("RGB").resize((w, h), Image.LANCZOS), (w, 0))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description="Ascend 910B2 Qwen-Image-Edit 命令行局部改图工具")
    parser.add_argument("--image", required=True, help="原图路径")
    parser.add_argument("--prompt", required=True, help="编辑指令 (Prompt)")
    parser.add_argument("--ref", default=None, help="可选参考图路径")
    parser.add_argument("--box", nargs=4, type=int, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                        help="可选局部融合框坐标 (x0 y0 x1 y1)，指定后框外100%%保留原图")
    parser.add_argument("--steps", type=int, default=20, help="采样步数 (默认20)")
    parser.add_argument("--cfg", type=float, default=4.0, help="CFG Scale (默认4.0)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子 (默认42)")
    parser.add_argument("--out", default="outputs/custom_edit.png", help="输出对比图路径")
    args = parser.parse_args()

    torch.npu.set_device(0)
    pipe = QwenImageEditPlusPipeline.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload(device="npu:0")

    orig = Image.open(args.image).convert("RGB")
    inputs = [resize_keep_aspect(orig, 896)]
    if args.ref:
        inputs.append(resize_keep_aspect(Image.open(args.ref).convert("RGB"), 896))

    torch.npu.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    out = pipe(
        image=inputs,
        prompt=args.prompt,
        negative_prompt=" ",
        num_inference_steps=args.steps,
        true_cfg_scale=args.cfg,
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
    ).images[0]
    torch.npu.synchronize()
    elapsed = time.perf_counter() - t0
    hbm_gb = torch.npu.max_memory_allocated(0) / (1024 ** 3)

    if args.box is not None:
        result = blend_with_mask(orig, out, args.box)
    else:
        result = out.convert("RGB").resize(orig.size, Image.LANCZOS)

    save_pair(orig, result, args.out)
    print(f"✅ 完成: {args.out} | 耗时: {elapsed:.2f}s | 峰值 HBM: {hbm_gb:.2f} GB")


if __name__ == "__main__":
    main()
