# llm-lab

大语言模型实验记录。每个项目都有独立目录，包含源码和实验说明。

## 01 · [昇腾 Mini-MoE](X01_MiniMoE_Ascend/)

在昇腾 910B2 上从零预训练 1.37 亿参数的中文模型，记录共享专家、Top-2 路由与两次初始化实验。

[模型](X01_MiniMoE_Ascend/src/model.py) · [数据准备](X01_MiniMoE_Ascend/prepare_data.py) · [预训练](X01_MiniMoE_Ascend/train_pretrain.py) · [压测](X01_MiniMoE_Ascend/benchmark_ascend.py)

原始脚本沿用焕新社区的绝对路径。复现前请核对路径、昇腾运行环境和分词器。训练数据、日志和权重未入库。
