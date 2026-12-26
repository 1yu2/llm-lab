# X03_QwenImageEdit_Ascend

在华为昇腾 **Ascend 910B2 (64GB HBM)** 上从零复现基于 **Qwen-Image-Edit-2511** 的 AI 局部改图（局部重绘）项目，包含**零基础大白话版 Notebook 教程**、**10 页教学 PPT** 与 **Gradio 交互式网页画板**。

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
- `outputs/`：4 个案例的实测对比结果图。
- `src/run_v4_notebook.py`：批量局部重绘脚本。
- `app_ascend.py`：Gradio 5.50.0 交互式网页画板（支持鼠标画笔涂抹遮罩、参考图上传）。
- `sitecustomize.py`：PyTorch 2.4.0 ↔ Diffusers 0.37.0 兼容小补丁。
- `requirements.txt` / `requirements_freeze.txt`：锁定依赖版本与完整环境快照。

## 复现命令速览（先在终端做完这 4 步，再打开 Notebook）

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
