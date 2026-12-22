# 我在昇腾上训练 Mini-MoE，第一次的 Loss 为什么高达 581？

第一次训练前，我让模型续写“人工智能是”。它接着写了几十个“是”。跑到第 2774 步，换成“太阳系中的地球”，它又开始重复 recent。我重新检查了权重初始化，用相同的步数跑了第二版。下面是我对照两份训练日志整理的过程。

**我的项目代码**　[GitHub 仓库](https://github.com/1yu2/llm-lab) · [Mini-MoE 项目目录](https://github.com/1yu2/llm-lab/tree/main/X01_MiniMoE_Ascend)

[专家与路由实现](https://github.com/1yu2/llm-lab/blob/main/X01_MiniMoE_Ascend/src/model.py#L117-L164) · [数据打包](https://github.com/1yu2/llm-lab/blob/main/X01_MiniMoE_Ascend/prepare_data.py#L33-L55) · [预训练入口](https://github.com/1yu2/llm-lab/blob/main/X01_MiniMoE_Ascend/train_pretrain.py#L61-L95) · [初始化代码](https://github.com/1yu2/llm-lab/blob/main/X01_MiniMoE_Ascend/src/model.py#L193-L202)

代码仓库为私有，访问需要仓库权限。训练数据、原始分词器、完整日志和模型权重保留在焕新社区环境。

## 1　先搭一个 MoE 层，再装进 10 层 Transformer

在焕新社区的 pretrain 开发环境里，打开 JupyterLab → Launcher → Terminal。以下命令根据现有脚本整理，在同一个 Bash 终端中执行。

```bash
cd /root/work/X01_MiniMoE_Ascend || exit 1
python -c 'import torch, torch_npu, tokenizers, safetensors; print(torch.__version__, torch.npu.is_available())'
grep -n '^class ' src/model.py
```

设备检查应打印 True。我先在 src/model.py 里定义 DeepSeekStyleMoE，继承 PyTorch 的 nn.Module。每次创建 SwiGLUMLP 都会得到一套独立的前馈网络。我把四套放进列表，让 gate 从中挑选，另外单独创建一个共享专家。

```python
# src/model.py · DeepSeekStyleMoE.__init__ 节选
self.n_experts = cfg.n_routed_experts
self.top_k = cfg.top_k
self.gate = nn.Linear(cfg.dim, self.n_experts, bias=False)
self.experts = nn.ModuleList([
    SwiGLUMLP(cfg.dim, cfg.intermediate_size, cfg.use_fused_ops)
    for _ in range(self.n_experts)
])
self.shared_expert = SwiGLUMLP(
    cfg.dim, cfg.intermediate_size * cfg.n_shared_experts, cfg.use_fused_ops
)
```

具体数量由 train_pretrain.py 传入。下面是正式训练脚本中的配置节选，直接运行脚本就会使用这些值。

```python
cfg = MiniMoEConfig(
    vocab_size=meta["vocab_size"], dim=640, n_layers=10,
    n_heads=10, n_kv_heads=2, intermediate_size=1280,
    n_routed_experts=4, top_k=2, n_shared_experts=1,
    max_seq_len=seq_len, use_fused_ops=True, use_ckpt=False,
)
model = MiniMoEForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
```

![一个 Token 在一层中如何选择专家](MiniMoE.png)

模型会在每层重新选专家。比如一个 Token 在第一层走共享专家和专家 1、3，下一层可能走共享专家和专家 2、4。每次都是三个专家处理向量，最后由整个模型预测下一个 Token。

## 2　词表从哪来？训练数据又从哪来？

**词表**来自项目已有的 data/tokenizer/tokenizer.json。prepare_data.py 用 Tokenizer.from_file 读取它，没有在这次训练里重新制作词表。旁边的 tokenizer_config.json 记录了特殊符号，没有写最初的下载地址。迁移时要保留原分词器，同样是 6400 个词条，编号也可能完全不同。

我用下面的命令查看词表、结束符和实际分词结果。

```bash
python - <<'PY'
from tokenizers import Tokenizer
t = Tokenizer.from_file("data/tokenizer/tokenizer.json")
print("词表大小", t.get_vocab_size(), "结束符编号", t.token_to_id("<|im_end|>"))
x = t.encode("人工智能的发展")
print(x.tokens)
print(x.ids)
PY
```

**语料**来自 ModelScope 上的 gongjy/minimind_dataset。prepare_data.py 按候选顺序选文件，本次实际用的是 pretrain_t2t_mini.jsonl。脚本最多读前 30 万行，把文本分词后按 uint16 存到 pretrain_zh.bin。

在新环境中，先把分词器文件放回 data/tokenizer/，确认已安装 modelscope 且能访问数据源，再执行下面两行。已有数据包时跳过，重复执行会重写数据文件。

```bash
python -u prepare_data.py 2>&1 | tee prepare_run.log
grep -E '分词器就绪|数据打包完成' prepare_run.log
```

我用 `cat data/meta.json` 核对了实际打包结果。

```json
{
  "source_file": "pretrain_t2t_mini.jsonl",
  "vocab_size": 6400,
  "eos_id": 2,
  "total_tokens": 45459558,
  "bin_path": "/root/work/X01_MiniMoE_Ascend/data/pretrain_zh.bin"
}
```

6400 表示有多少种 Token 编号，45,459,558 表示语料切开后一共有多少个 Token。前一个数决定模型词表大小，后一个数决定要跑多少步。

## 3　Epoch 设为 2，为什么显示 2774 步？

这些值直接写在 train_pretrain.py 里，启动时不用再传 --epochs。

```python
seq_len = 512
micro_batch = 32
grad_accum = 2
tokens_per_step = micro_batch * grad_accum * seq_len
epochs = 2
total_steps = int((meta["total_tokens"] * epochs) // tokens_per_step)
max_lr, min_lr, warmup_steps = 5e-4, 5e-5, 100
```

每次抽 32 段、每段 512 个 Token，攒两批更新一次参数，算 **1 个 Step**。每步处理 32,768 个 Token。把全部语料的量算作 **1 个 Epoch**，两轮的步数就是 45,459,558 × 2 ÷ 32,768，舍掉小数得到 **2774 步**。

脚本随机抽取连续片段，所以约第 1387 步时处理了相当于一轮的数据量，不能保证每行都刚好看过一次。第一版和第二版各自都跑了 2774 步。

## 4　启动预训练，检查第一步

在项目目录启动训练只需要一行。**脚本会覆盖同名权重。已有训练结果时请直接用下面带备份的后台方案，两种方式选一种。**

```bash
python -u train_pretrain.py
```

下面的命令给本次日志单独建目录，保留原有 train.log 和 train_v2.log。当前源码对应改进版。想完全复现第一版，还需要当时的初始化代码。脚本中数据和权重路径写死在 /root/work/X01_MiniMoE_Ascend 下，迁移目录后要同步修改。

```bash
(
  set -e
  run=$(mktemp -d ./run-XXXXXX)
  echo "本次运行目录 $run"
  if [ -d checkpoints ]; then
    cp -R checkpoints "$run/before"
  fi
  nohup python -u train_pretrain.py > "$run/train.log" 2>&1 < /dev/null &
  echo "训练进程 $!"
  tail -f "$run/train.log"
)
```

按 Ctrl+C 退出日志查看，后台进程继续。下面是 train_v2.log 的原始启动行和第一次更新的记录。

```text
🔥 启动昇腾 910B2 从零预训练 | 总步数: 2774 (~2 Epochs) | Global Batch: 32768 tokens/step
Step    1/2774 | Loss: 8.9011 | LR: 5.00e-06 | GradNorm: 4.06 | 吞吐:  25485 tok/s | HBM: 8504MB | ETA: 59.4m
```

第一版 train.log 的同一步差别很大。

```text
Step    1/2774 | Loss: 581.0403 | LR: 5.00e-06 | GradNorm: 41.50 | 吞吐:  25347 tok/s | HBM: 8504MB | ETA: 59.7m
```

**为什么我先检查初始化？** 第一步的 Loss 来自第一次更新权重之前的预测。如果对 6400 个 Token 均匀猜测，交叉熵约为 ln(6400) ≈ 8.76。第一版的 581.0403 远高于这个参照，说明模型一开始给真实下一个 Token 的概率就极低。训练前采样也在重复“是”。

第二版我把基础初始化标准差调到 0.02，并把残差分支的初始化标准差缩到 0.02 / √(2 × 10)。首步 Loss 回到 8.9011，接近均匀预测。这只说明起点更合理，还不能说模型学会了中文。两项改动一起做，无法单独判断各自贡献。

## 5　约一轮和两轮时，各自学到了什么？

我从两份历史日志中抽出相同的步数。下面的命令只查看记录，不会启动训练。

```bash
grep -H -E 'Step +(1|50|100|300|600|1000|1350|1400|2700|2750)/2774' train.log train_v2.log
grep -A 2 'Step 2774 现场续写测试' train.log train_v2.log
grep -H '预训练圆满完成' train.log train_v2.log
```

| 更新步数 | 第一版 Loss | 第二版 Loss |
|---:|---:|---:|
| 1 | 581.0403 | 8.9011 |
| 50 | 39.5218 | 6.4641 |
| 100 | 31.3894 | 5.1567 |
| 300 | 24.6835 | 3.8620 |
| 600 | 12.7683 | 3.1855 |
| 1000 | 9.7924 | 2.7417 |
| 1350 | 8.1995 | 2.4348 |
| 1400 | 8.6426 | 2.6590 |
| 2700 | 7.1633 | 2.2439 |
| 2750 | 7.5270 | 2.3141 |

**第 100～300 步。** 前 100 步是学习率预热期。第一版 Loss 降得很快，但第 100 步仍有 31.3894。第二版到第 300 步能接出和主题有关的词，句子还有明显重复。

> 人工智能的发展将会为智能科技、智能驾驶、智能和智能化。

**约一个 Epoch。** 脚本每 50 步打印一次 Loss，第 1387 步没有单独记录。我看了前后的 1350 和 1400 步。第二版从 2.4348 回升到 2.6590。每步抽到的文本不同，单次回升不能说明训练失败。继续看第 2700 步，Loss 已降到 2.2439。

**接近两个 Epoch。** 最后一条 Loss 在第 2750 步。第 2774 步另做续写测试并保存权重。我把相同开头的两次输出放在一起。

**第一版 · 17.4 分钟**

> 太阳系中的地球紅力移移移移移，包括ginggingginggingging，主力 recent recent recent recent recent recent

**第二版 · 18.6 分钟**

> 太阳系中的地球和一片无尽，包括月球和日落，地球和月球是太阳系中距离太阳最远的行星。

第一版出现明显复读。第二版能接出较完整的中文句子，但把月球说成行星，事实仍然有误。

## 6　查看权重和训练记录

```bash
tail -n 5 train_v2.log
ls -lh checkpoints/{minimoe_pretrain_bf16.safetensors,config.json,train_history.json}
```

第二版日志最后一行如下。

```text
🏆 预训练圆满完成！总耗时: 18.6 分钟 | 权重已保存至: /root/work/X01_MiniMoE_Ascend/checkpoints/minimoe_pretrain_bf16.safetensors
```

两版写到了同一个权重路径。两份日志能对比历史表现，不能说明磁盘上还保留了两个版本的权重。

这次我跑通了每层“1 个共享专家 + 4 选 2”的中文预训练。调整初始化后，同样跑到第 2750 步，训练 Loss 从第一版的 7.5270 降到第二版的 2.3141。两版都用 MoE，所以这组结果只能比较两套训练方案，无法判断 MoE 和普通稠密模型谁更好。

**代码索引**　[模型结构](https://github.com/1yu2/llm-lab/blob/main/X01_MiniMoE_Ascend/src/model.py) · [语料处理](https://github.com/1yu2/llm-lab/blob/main/X01_MiniMoE_Ascend/prepare_data.py) · [训练和保存](https://github.com/1yu2/llm-lab/blob/main/X01_MiniMoE_Ascend/train_pretrain.py) · [设备与显存统计](https://github.com/1yu2/llm-lab/blob/main/X01_MiniMoE_Ascend/src/infra_utils.py) · [性能压测](https://github.com/1yu2/llm-lab/blob/main/X01_MiniMoE_Ascend/benchmark_ascend.py) · [日志对比](https://github.com/1yu2/llm-lab/blob/main/X01_MiniMoE_Ascend/compare_logs.py)
