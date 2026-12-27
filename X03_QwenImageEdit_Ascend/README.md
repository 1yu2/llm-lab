# X03_QwenImageEdit_Ascend

在昇腾 910B2 上使用 Qwen-Image-Edit-2511 做局部编辑。直接运行 [run_mask_first.py](run_mask_first.py) 即可预览遮罩和生成三联图，无需 Notebook、ComfyUI 或 Lightning LoRA。

## 先看实测结果

每张图从左到右依次为原图、初始选区预览和最终合成图。点击案例名查看原尺寸图片。

| 案例 | 初始选区 | 单次推理耗时 | 最终遮罩纯黑区变化像素 |
|---|---|---:|---:|
| [移除桌面小票](outputs/reference_run1/desk.png) | 矩形 | 258.55 秒 | 0 |
| [下半幅油画化](outputs/reference_run1/style.png) | 从 y=900 到底部的整宽矩形 | 228.98 秒 | 0 |
| [天空添加热气球](outputs/reference_run1/sky.png) | 椭圆 | 224.06 秒 | 0 |

![热气球实验的原图、选区与合成图](outputs/reference_run1/sky.png)

实测采用 BF16、CPU 卸载、20 步、CFG 4.0、种子 42。计时从调用管线到 NPU 同步结束，不含模型加载和文件保存。详见 [逐组记录](outputs/reference_run1/metrics.txt)。

### 模型怎样知道改哪里？

脚本先根据遮罩裁出带上下文的矩形图块。模型接收图块和提示词，例如“在天空中生成一个红色的热气球”。红色标记只用于预览，脚本没有向 Plus 管线传入 mask_image。模型可以重画整块图，脚本再把候选图缩回原尺寸、对齐原坐标，并按灰度混合。

[原始遮罩](outputs/reference_run1/masks/sky/mask.png) 经 grow 外扩 35 像素得到[扩展遮罩](outputs/reference_run1/masks/sky/expanded.png)，再用 blur 半径 10 做[羽化](outputs/reference_run1/masks/sky/alpha.png)。白色取新图，黑色保留原图，灰色按比例混合。因此吊篮可以伸出初始红区。若目标超出最终混合范围，脚本会截掉超出的部分。

### 无需 NPU 即可核验三联图

以下命令均在 X03_QwenImageEdit_Ascend 目录运行。预览和验证只需 Python、NumPy 与 Pillow。每次运行请使用新的输出目录。

```bash
python3 -m pip install numpy==1.26.4 pillow==11.3.0
python3 run_mask_first.py --preview --out outputs/preview_01
python3 check_results.py outputs/reference_run1 outputs/preview_01
```

[验证脚本](check_results.py) 逐像素对照原图和预览，核对变化像素总数，并检查最终遮罩纯黑区域。它不能替代画质检查，例如小票移除后仍有浅色横带。

### 在昇腾上重新生成

先完成下方环境准备的前三步。若已有模型和环境，可直接执行。仓库中的 reference_run1 用于核对，不要覆盖。

```bash
python3 -u run_mask_first.py --out outputs/reference_run2
python3 check_results.py outputs/reference_run2 outputs/preview_01
```

每组目录保留 input_crop.png、raw.png、alpha.png 和 result.png。若生成图完整但成品缺了一块，先检查贴回范围。pad 控制裁剪时四周额外保留的上下文，默认 256 像素。

### 自定义遮罩

在 selection() 修改坐标，或用 --mask 传入和原图同尺寸的非空灰度 PNG。下面用仓库里的天空遮罩演示。去掉 --preview 并换一个输出目录即可执行单组推理。

```bash
python3 run_mask_first.py --case sky --mask outputs/reference_run1/masks/sky/mask.png --grow 35 --blur 10 --pad 256 --preview --out outputs/sky_preview_01
```

## 文件与路径清单（复现前必看）

| 内容 | 来源 | 推荐存放路径 |
|---|---|---|
| 代码、锁定依赖、垫片、Notebook、WebUI | 本仓库自带 | `/root/work/llm-lab/X03_QwenImageEdit_Ascend/` *(50GB 持久化盘)* |
| **5 张示例原图**（`1-style.png`、`2-clothes.png`、`2-clothes-Reference.png`、`3.png`、`4.png`） | **已随仓库保存在 `assets/` 目录** | `X03_QwenImageEdit_Ascend/assets/` |
| **AI 大模型权重**（`Qwen/Qwen-Image-Edit-2511`，约 **53.8 GB**） | **需在终端从 ModelScope 下载** | `/workspace/cache/ms/Qwen-Image-Edit-2511` *(2.4TB 本地大盘)* |
| **Python 隔离环境**（`qwen_edit_env`） | **需在终端用命令行创建** | `/workspace/envs/qwen_edit_env` *(2.4TB 本地大盘)* |

## 目录结构

- `local_inpainting_ascend_tutorial.ipynb`：**零基础大白话版入门 Notebook**（含文件清单、终端命令、大白话原理解释、4 案例实操与避坑 FAQ）。
- `slides/X03_Ascend_Inpainting_Slides.html`：**10 页教学 PPT**（支持键盘 `←`/`→` 翻页，浏览器打印可导出 PDF）；配套大纲见 `slides/README_PPT_Outline.md`。
- `assets/`：5 张官方示例原图，克隆仓库即可直接运行。
- `outputs/`：reference_run1 中的三组实测结果及早期案例。
- `src/run_v4_notebook.py`：批量局部重绘脚本。
- `app_ascend.py`：Gradio 5.50.0 交互式网页画板（支持鼠标画笔涂抹遮罩、参考图上传）。
- `sitecustomize.py`：PyTorch 2.4.0 ↔ Diffusers 0.37.0 兼容小补丁。
- `requirements.txt` / `requirements_freeze.txt`：锁定依赖版本与完整环境快照。

## 昇腾环境准备（第 4 步仅用于可选网页画板）

```bash
# 1. 创建继承基础镜像 torch / torch_npu 的隔离环境
python3 -m venv --system-site-packages /workspace/envs/qwen_edit_env
source /workspace/envs/qwen_edit_env/bin/activate

# 2. 安装锁定依赖并放入兼容小补丁
pip install -r requirements.txt
cp sitecustomize.py /workspace/envs/qwen_edit_env/lib/python3.10/site-packages/sitecustomize.py

# 3. 从 ModelScope 下载 53.8 GB 模型到 2.4TB 大盘
python3 -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen-Image-Edit-2511', local_dir='/workspace/cache/ms/Qwen-Image-Edit-2511')"

# 4. 启动网页画板（注意用 env -u 清掉容器自带代理）
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u all_proxy \
  python3 app_ascend.py
```
