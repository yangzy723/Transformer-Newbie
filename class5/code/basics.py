"""Python / PyTorch 入门短例；运行 python class5/code/basics.py。"""
import torch
from torch import nn


def first_program():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    return x, x + 1


def tokens_to_ids(tokens, token_to_id):
    ids = []
    for token in tokens:
        ids.append(token_to_id[token])
    return ids


def collect_until_eos(tokens, token_to_id):
    ids = []
    for token in tokens:
        if token == "<eos>":
            break
        ids.append(token_to_id[token])
    return ids


def value_and_length(values):
    total = sum(values)
    count = len(values)
    return total, count


class Scaler:
    def __init__(self, factor):
        self.factor = factor

    def apply(self, value):
        return value * self.factor

    def get_factor(self):
        return self.factor


class Example(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([[1.0], [2.0]]))
        self.ordinary = torch.tensor([9.0])


def axes_example():
    x = torch.tensor([[1, 2, 3], [4, 5, 6]])
    return dict(x=x, sum0=x.sum(dim=0), sum1=x.sum(dim=1),
                flat=x.reshape(-1), pairs=x.reshape(3, 2))


def broadcast_example():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    offset = torch.tensor([10.0, 20.0])
    return x, offset, x + offset


def matrix_products():
    a = torch.tensor([[1., 2.], [3., 4.]])
    b = torch.tensor([[5., 6.], [7., 8.]])
    q = torch.ones(2, 4, 8)
    k = torch.ones(2, 4, 8)
    return dict(matmul=a @ b, elementwise=a * b,
                scores=q @ k.transpose(-2, -1))


def main():
    torch.set_printoptions(precision=4, sci_mode=False)
    print("PyTorch:", torch.__version__)
    x, result = first_program()
    print("x:", x)
    print("shape:", tuple(x.shape), "dtype:", x.dtype, "device:", x.device)
    print("x+1:", result)
    token_to_id = {"我": 0, "喜欢": 2, "喝": 3, "<eos>": 6}
    print("列表与字典:", tokens_to_ids(["我", "喜欢", "喝"], token_to_id))
    print("循环与条件:", collect_until_eos(["我", "喜欢", "喝", "<eos>"], token_to_id))
    total, count = value_and_length([0, 2, 3])
    print("返回与解包:", total, count)
    a, b = Scaler(2), Scaler(3)
    print("类与实例:", a.apply(4), b.apply(4))
    axes = axes_example()
    print("dim=0:", axes["sum0"].tolist(), "dim=1:", axes["sum1"].tolist())
    print("reshape(-1):", axes["flat"].tolist())
    print("reshape(3,2):", axes["pairs"].tolist())
    _, _, broadcast = broadcast_example()
    print("广播:", broadcast.tolist())
    print("item:", x.sum().item(), "tolist:", x.tolist())


if __name__ == "__main__":
    main()
