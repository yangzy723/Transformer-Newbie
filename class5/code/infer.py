"""加载权重并自回归生成：python class5/code/infer.py --text 我喜欢喝。"""
import argparse
from pathlib import Path

import torch

from model import generate, load_checkpoint


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="我喜欢喝")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "assets/tiny_transformer.pt")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_checkpoint(args.checkpoint)
    text, trace = generate(model, args.text, args.max_new_tokens)
    for row in trace:
        print(f"{row['prefix']} → {row['token']}  "
              f"p={row['probability']:.4f}  "
              f"input={row['input_shape']}  logits={row['logits_shape']}")
    print("生成结果：", text)


if __name__ == "__main__":
    main()
