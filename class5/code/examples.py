"""第四课 FFN 与第五课的 PyTorch 层使用完全相同的数值。"""
import torch
from torch import nn


U = torch.tensor([[1.0, -2.0]])
W1 = torch.tensor([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]])
W2 = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])


class TinyFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(2, 4, bias=False)
        self.activation = nn.ReLU()
        self.down = nn.Linear(4, 2, bias=False)

    def forward(self, x):
        a = self.up(x)
        h = self.activation(a)
        return self.down(h)


def make_ffn():
    model = TinyFFN()
    with torch.no_grad():
        model.up.weight.copy_(W1.T)
        model.down.weight.copy_(W2.T)
    return model


def gradient_example():
    w = nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([w], lr=0.1)
    optimizer.zero_grad()
    loss = (w - 3) ** 2
    loss.backward()
    result = dict(before=w.item(), loss=loss.item(), gradient=w.grad.item())
    optimizer.step()
    result.update(after=w.item(), new_loss=((w - 3) ** 2).item())
    return result
