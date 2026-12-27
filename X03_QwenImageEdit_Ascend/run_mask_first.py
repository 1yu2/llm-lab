"""Run next to edit_cli.py. Inputs: original assets only. No prior outputs or cached predictions."""
import argparse
import json
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageChops
import numpy as np


TASKS = {
    'desk': ('4.png','去掉桌面上的小票，保持桌面干净'),
    'style': ('1-style.png','替换为油画风格'),
    'sky': ('3.png','在天空中生成一个红色的热气球')
}

def selection(name, original):
    w,h=original.size
    mask=Image.new('L',(w,h))
    draw=ImageDraw.Draw(mask)
    if name=='sky':
        draw.ellipse((170,60,460,310),255)
    elif name=='desk':
        draw.rectangle((1590,640,1880,850),255)
    else:
        draw.rectangle((0,900,w,h),255)
    return mask

def strip(images):
    w,h=images[0].size
    canvas=Image.new('RGB',(w*len(images),h))
    for i,im in enumerate(images):canvas.paste(im,(i*w,0))
    return canvas

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=['all',*TASKS],default='all')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mask',type=Path,help='custom grayscale PNG for one case')
    p.add_argument('--blur',type=float,default=10)
    p.add_argument('--grow',type=int,default=35)
    p.add_argument('--pad',type=int,default=256)
    p.add_argument('--prompt',help='override the single case prompt')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--preview',action='store_true',help='only prepare masks without inference')
    args=p.parse_args()
    if (args.mask or args.prompt) and args.case=='all':p.error('choose one case with --mask')
    if args.blur is not None and not 0<=args.blur<=100:p.error('blur must be 0..100')
    if not 0<=args.grow<=150 or args.pad<0:p.error('invalid grow or pad')
    args.out.mkdir(parents=True,exist_ok=False)
    jobs=[]
    for name,(file,prompt) in TASKS.items():
        if args.case not in ('all',name):continue
        d=args.out/name
        d.mkdir()
        orig=Image.open(Path('assets')/file).convert('RGB')
        mask=Image.open(args.mask).convert('L') if args.mask else selection(name,orig)
        if mask.size!=orig.size or not mask.getbbox():raise ValueError('Invalid mask')
        blur=args.blur
        # Separate original selection, expanded mask and final blending alpha.
        expanded=mask.filter(ImageFilter.MaxFilter(args.grow*2+1)) if args.grow else mask.copy()
        alpha=expanded.filter(ImageFilter.GaussianBlur(blur))
        x0,y0,x1,y1=alpha.getbbox()
        crop=(max(0,x0-args.pad),max(0,y0-args.pad),min(orig.width,x1+args.pad),min(orig.height,y1+args.pad))
        context=orig.crop(crop)
        context.save(d/'input_crop.png')
        expanded.save(d/'expanded.png')
        red=Image.composite(Image.new('RGB',orig.size,(254,0,0)),orig,mask.point(lambda v:v//2))
        for label,img in [('original',orig),('mask',mask),('alpha',alpha),('preview',red)]:
            img.save(d/(label+'.png'))
        plan=dict(case=name,asset=file,prompt=args.prompt or prompt,crop=crop,grow=args.grow,pad=args.pad,blur=blur,seed=args.seed,steps=20,cfg=4.,mask_source=str(args.mask or 'original coordinates'),prepared=time.time())
        (d/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
        print('PREPARED',name,mask.getbbox(),flush=True)
        jobs.append((d,orig,alpha,red,context,plan))
    if args.preview:return
    import torch,torch_npu,diffusers
    from edit_cli import MODEL_DIR,resize_keep_aspect,QwenImageEditPlusPipeline
    torch.npu.set_device(0)
    pipe=QwenImageEditPlusPipeline.from_pretrained(MODEL_DIR,torch_dtype=torch.bfloat16,local_files_only=True)
    pipe.enable_model_cpu_offload(device='npu:0')
    for d,orig,alpha,red,context,plan in jobs:
        inp=resize_keep_aspect(context,896)
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(0)
        start=time.perf_counter()
        # The mask controls the input crop and the final blend. No mask_image on Plus.
        raw=pipe(image=[inp],prompt=plan['prompt'],negative_prompt=' ',num_inference_steps=20,
                 true_cfg_scale=4.,generator=torch.Generator(device='cpu').manual_seed(args.seed)).images[0]
        torch.npu.synchronize()
        seconds=time.perf_counter()-start
        peak=torch.npu.max_memory_allocated(0)/2**30
        raw.save(d/'raw.png')
        aligned=orig.copy()
        aligned.paste(raw.convert('RGB').resize(context.size,Image.Resampling.LANCZOS),plan['crop'][:2])
        result=Image.composite(aligned,orig,alpha)
        changed=np.any(np.asarray(result)!=np.asarray(orig),axis=2)
        outside=int((changed & (np.asarray(alpha)==0)).sum())
        if outside or not changed.any():raise RuntimeError('Pixel check failed')
        result.save(d/'result.png')
        triptych=strip([orig,red,result])
        triptych.save(d/'triptych.png')
        triptych.save(args.out/(plan['case']+'.png'))
        report=dict(**plan,seconds=round(seconds,2),peak_GiB=round(peak,3),model=MODEL_DIR,
                    version=diffusers.__version__,raw_size=raw.size,changed=int(changed.sum()),outside=outside)
        (d/'run.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        with (args.out/'metrics.txt').open('a') as summary:
            print(json.dumps(report,ensure_ascii=False),file=summary)
        print('DONE',plan['case'],seconds,peak,report['changed'],outside,flush=True)

if __name__=='__main__':main()
