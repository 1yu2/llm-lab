"""在项目目录运行 python compare_logs.py train.log train_v2.log。"""
import re
import sys
from pathlib import Path

def losses(file):
    rows = re.findall(r"Step\s+(\d+)/(?:\d+)\s*\| Loss: (\S+)", Path(file).read_text())
    if not rows:
        raise ValueError(f"找不到 Step 记录 {file}")
    return {int(step): loss for step, loss in rows}

if __name__ == "__main__":
    first, second = map(losses, sys.argv[1:] or ["train.log", "train_v2.log"])
    print("Step,train.log,train_v2.log")
    for step in sorted(first.keys() | second.keys()):
        print(step, first.get(step, ""), second.get(step, ""), sep=",")
