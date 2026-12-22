# X03_QwenImageEdit_Ascend

在华为昇腾 **Ascend 910B2 (64GB HBM)** 上复现 `Kaihui-AMD/local-inpainting-workshop`，基于 **Qwen-Image-Edit-2511**（`QwenImageEditPlusPipeline`, BF16）完成 4 类局部图像重绘任务，并提供 Gradio 交互式 WebUI。

## 目录结构

- `src/run_v4_notebook.py`：1:1 对齐原 Notebook 的批量局部重绘脚本（保持原图宽高比、关闭 VAE tiling 消除网格接缝、支持遮罩羽化融合）。
- `app_ascend.py`：基于 Gradio 5.50.0 的交互式局部重绘 WebUI（支持 `ImageEditor` 画笔涂抹遮罩、参考图上传与 4 个一键示例）。
- `sitecustomize.py`：PyTorch 2.4.0 + CANN 8.0.RC3 与 Diffusers 0.37.0 兼容垫片（`torch.accelerator` 桥接、`custom_op` 注解兼容、SDPA `enable_gqa` 回退、`nearest-exact` 插值 CPU 回退）。
- `requirements.txt`：核心锁定依赖版本（用于快速复现安装）。
- `requirements_freeze.txt`：运行环境 `pip freeze` 完整快照。
- `outputs/`：4 个案例的实测对比图。

## 快速复现步骤

```bash
# 1. 创建继承基础镜像 torch / torch_npu 的隔离环境
python3 -m venv --system-site-packages /workspace/envs/qwen_edit_env
source /workspace/envs/qwen_edit_env/bin/activate

# 2. 安装锁定依赖
pip install -r requirements.txt

# 3. 放入兼容垫片
cp sitecustomize.py /workspace/envs/qwen_edit_env/lib/python3.10/site-packages/sitecustomize.py

# 4. 启动 WebUI（若容器内有代理拦截本地回环，需先 unset 代理环境变量）
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u all_proxy \
  python3 app_ascend.py
```
