"""从随机参数训练课堂模型：python class5/code/train.py。"""
import argparse
from pathlib import Path

import torch
from torch import nn

from model import new_model, save_checkpoint, training_batch


ROOT = Path(__file__).resolve().parents[1]
STEPS = 300
LEARNING_RATE = 0.2


def train(steps=STEPS, output=ROOT / "outputs/trained.pt", verbose=True):
    torch.set_num_threads(1)
    model = new_model()
    inputs, targets = training_batch()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    history = []
    first_update = None
    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        logits = model(inputs)
        loss = loss_fn(logits.reshape(-1, 7), targets.reshape(-1))
        loss.backward()
        before = model.lm_head.weight[4, 0].item()
        gradient = model.lm_head.weight.grad[4, 0].item()
        optimizer.step()
        if step == 1:
            first_update = dict(before=before, gradient=gradient,
                                after=model.lm_head.weight[4, 0].item(), lr=LEARNING_RATE)
        if step in {1, 2, 10, 50, 100, 200, steps}:
            history.append(dict(step=step, loss=loss.item()))
            if verbose:
                print(f"step={step:3d}, 更新前 loss={loss.item():.6f}")
    model.eval()
    with torch.inference_mode():
        final_loss = loss_fn(model(inputs).reshape(-1, 7), targets.reshape(-1)).item()
    if output is not None:
        save_checkpoint(model, output)
        if verbose:
            print(f"最后一次更新后的 loss={final_loss:.6f}")
            print(f"权重已保存：{output}")
    return model, history, first_update, final_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/trained.pt")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps 必须大于 0")
    train(args.steps, args.output)
