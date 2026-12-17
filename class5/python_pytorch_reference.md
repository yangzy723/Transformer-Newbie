# 第五课：Python、PyTorch 与模型代码详解

配合 [PPT](class5_pytorch.pptx)、[Notebook](demo.ipynb) 和 [逐页代码对照](knowledge_code_map.md) 阅读。课件讲授约 60 分钟；学生逐行运行、修改和检查结果另留约 20 分钟。

## 1. Python、PyTorch、模型与权重

Python 是编程语言。变量、列表、函数、类、循环与条件判断都属于 Python。

PyTorch 是深度学习框架。在 Python 中通过 `import torch` 使用它，主要用到四部分：

| 部分 | 作用 | 本课中的例子 |
|---|---|---|
| Tensor | 保存数值并执行向量、矩阵和批量运算 | token ID、Embedding 输出、Q/K/V、logits |
| torch.nn | 提供层，组织子层并管理参数 | Embedding、Linear、LayerNorm、MultiheadAttention |
| Autograd | 记录可求导运算的关系，反向计算梯度 | `loss.backward()` |
| torch.optim | 根据梯度执行参数更新 | `torch.optim.SGD`、`optimizer.step()` |

Transformer 是模型架构。程序决定这些层的组合方式；训练决定层中的参数数值。随课的 `tiny_transformer.pt` 保存已经训练的参数、配置和词表，PyTorch 负责加载并执行计算。

## 2. 安装、运行文件与运行 Notebook

以下命令在仓库根目录的终端运行：

```bash
conda env create -f environment.yml
conda activate newbie
python -m ipykernel install --user --name newbie --display-name "Python (newbie)"
python class5/code/basics.py
```

`conda env create` 创建 `newbie` 并安装仓库声明的全部依赖；`conda activate newbie` 让当前终端使用这个环境中的 Python；`ipykernel install` 把它注册为 Notebook 内核。已有环境只需激活；更新依赖时运行 `conda env update -n newbie -f environment.yml`。`import torch` 是写在 Python 文件或 Notebook 单元内部的语句，用来加载安装好的包。

使用 Notebook 时，在编辑器或 Jupyter 中打开 `class5/demo.ipynb`，选择 `Python (newbie)` 内核，然后从第一个单元开始顺序执行。JupyterLab 已包含在统一环境中，激活后直接启动：

```bash
python -m jupyterlab class5/demo.ipynb
```

第一段数值程序：

```python
import torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(x + 1)
```

输出：

```text
tensor([[2., 3.],
        [4., 5.]])
```

## 3. 怎样读一条调用

```python
from torch import nn

layer = nn.Linear(in_features=2, out_features=4, bias=False)
```

- `from torch import nn`：导入 `torch.nn`，后续用简称 `nn`。
- `nn.Linear`：访问 nn 模块中的 Linear 类。
- `(...)`：调用 Linear 创建一层，传入输入宽度、输出宽度和偏置选项。
- `in_features=2`：这里的等号指定关键字参数；对应的位置参数写法为 `nn.Linear(2, 4, bias=False)`。
- 最左边的 `layer =`：把创建好的层绑定到名字 layer。
- `False` 是布尔值，表示关闭偏置；模型完整版本中的许多 Linear 使用默认偏置。

对象创建后，可以访问属性，也可以执行方法或调用：

| 表达式 | 含义 |
|---|---|
| `layer.weight` | 访问这一层保存的权重张量 |
| `layer.weight.shape` | 查看权重形状 |
| `layer.weight.numel()` | 调用方法，统计权重元素总数 |
| `layer(x)` | 使用这一层的现有参数处理输入 x |
| `x.shape` | 属性，没有括号 |
| `x.sum()` | 方法调用，有括号 |

## 4. 列表、字典、索引与循环

```python
tokens = ["我", "喜欢", "喝"]
token_to_id = {"我": 0, "喜欢": 2, "喝": 3}

ids = []
for token in tokens:
    ids.append(token_to_id[token])
```

`tokens` 是列表，保存 token 的先后顺序；`token_to_id` 是字典，通过字符串键找到整数值。`tokens[0]` 得到列表第一项“我”，`token_to_id["我"]` 得到字典中的 ID 0。

循环每次让 token 指向列表中的下一项；字典查询得到对应 ID，append 把这个 ID 追加到列表。最后 ids 为 `[0,2,3]`。这里已经给出 token 边界；整段文本的编码仍由 `model.encode` 完成。

| 语法 | 具体结果或作用 |
|---|---|
| `tokens[:2]` | 前两项，右边界 2 不包含在内 |
| `tokens[-1]` | 最后一项“喝” |
| `len(tokens)` | 3 |
| `range(3)` | 依次产生 0、1、2 |
| `token == "<eos>"` | 比较是否为结束标记，得到布尔结果 |
| `break` | 退出当前循环 |

Python 使用缩进表示代码块。循环里的语句通常缩进 4 个空格；嵌套在 if 里的语句再缩进一级。`=` 赋值，`==` 比较。

Python 列表与 Tensor 的同名运算可能有不同规则：

```python
[1, 2] + [3, 4]                                # [1,2,3,4]：列表拼接
torch.tensor([1, 2]) + torch.tensor([3, 4])     # tensor([4,6])：逐元素相加
```

## 5. 函数、返回值与解包

```python
def value_and_length(values):
    total = sum(values)
    count = len(values)
    return total, count

total, count = value_and_length([0, 2, 3])
```

def 创建函数；括号中是输入参数；函数被调用时才运行函数体。return 将结果交给调用处。这里返回一个元组 `(5,3)`，左侧两个名字分别接收两项，称为解包。

Transformer 代码中的：

```python
context, _ = self.attention(...)
```

也是接收两个返回项。context 用于残差相加；下划线是普通变量名，按习惯表示这个返回项后续不用。本课 `need_weights=False`，所以第二项为 None。

## 6. 类、实例、self 与 nn.Module

```python
class Scaler:
    def __init__(self, factor):
        self.factor = factor

    def apply(self, value):
        return value * self.factor

a = Scaler(2)
b = Scaler(3)
```

Scaler 是类；a 和 b 是两个实例，各自保存 factor。创建 a 时，`__init__` 接收 factor=2，并把它存为 a.factor。`a.apply(4)` 调用时，Python 自动把 a 作为 self 传入，因此计算的是 `4 * a.factor`，得到 8。

神经网络模型继承 `nn.Module`。`super().__init__()` 初始化父类的管理机制；把层赋给 self 的属性后，它们的参数可以被父模型统一找到：

```python
class TinyFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(2, 4, bias=False)
        self.activation = nn.ReLU()
        self.down = nn.Linear(4, 2, bias=False)

    def forward(self, x):
        return self.down(self.activation(self.up(x)))
```

创建模型时创建这些层；后续每次 `model(x)` 调用都复用已有层和参数。PyTorch 通过 Module 的调用机制执行 forward；前向计算本身不更新参数。

普通整数属性不会自动成为可训练参数。使用 `nn.Parameter` 声明可学习张量，或使用 Linear、Embedding 等已经创建并登记好参数的层。

## 7. 张量：形状、类型、设备与索引

```python
ids = torch.tensor([[0, 2, 3]], dtype=torch.long)
x = torch.tensor([[1.0, -2.0]], dtype=torch.float32)
```

| 属性 | 含义 | 本例 |
|---|---|---|
| shape | 每个轴有多少项 | ids 为 [1,3]，x 为 [1,2] |
| dtype | 元素类型 | ID 为整数 long；向量为 float32 |
| device | 张量所在设备 | 本课统一为 cpu |

`x = x.to("cpu")` 获取目标设备上的结果并保留它；做模型计算时，输入与相关参数需要位于相容的设备。

当隐藏表示的形状为 `[B,T,D]=[2,4,16]`：

| 索引 | 得到什么 | 形状 |
|---|---|---|
| `hidden[0]` | 第一条样本的全部位置 | [4,16] |
| `hidden[:, -1, :]` | 每条样本最后位置的向量 | [2,16] |
| `hidden[:, -1:, :]` | 同样取最后位置，但保留长度为1的时间轴 | [2,1,16] |

整数索引通常去掉该轴；切片保留该轴。冒号表示选择这个轴的全部元素。

## 8. dim、reshape、转置与广播

对 `x=[[1,2,3],[4,5,6]]`：

| 表达式 | 结果 | 含义 |
|---|---|---|
| `x.sum(dim=0)` | [5,7,9] | 沿行轴求和，得到每列总和 |
| `x.sum(dim=1)` | [6,15] | 沿列轴求和，得到每行总和 |
| `x.sum(dim=-1)` | [6,15] | -1 在 dim 中表示最后一轴 |
| `x.reshape(-1)` | [1,2,3,4,5,6] | -1 在 reshape 中表示自动推算长度 |
| `x.reshape(3,2)` | [[1,2],[3,4],[5,6]] | 保留元素顺序，调整形状 |
| `x.transpose(0,1)` | [[1,4],[2,5],[3,6]] | 交换两个轴，结果与 reshape 不同 |

在注意力中，`q @ k.transpose(-2,-1)` 交换 K 的最后两个轴，让特征维参与点积；前面的 batch、head 轴保留。

广播从最后一轴对齐形状。长度相同，或某一侧长度为 1，可以沿该轴扩展计算。示例：

```python
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
offset = torch.tensor([10.0, 20.0])
y = x + offset
# [[11,22],[13,24]]
```

位置 Embedding 使用同样规则：内容向量 `[2,4,16]` 加上位置向量 `[4,16]`，后者视为 `[1,4,16]`，在两条样本上使用同一组位置向量。广播不增加可学习参数。

## 9. 数学里的权重与 PyTorch 的存储

第四课手算采用行向量右乘：`u @ W1`，其中 u 为 [1,2]、W1 为 [2,4]。

`nn.Linear(2,4)` 把 weight 存成 [4,2]，实际计算 `u @ weight.T + bias`。因此载入手算参数时使用：

```python
with torch.no_grad():
    layer.weight.copy_(W1.T)
```

no_grad 让这次参数赋值不被记录为求导计算；权重本身仍是可训练参数。随后用相同参数运行第四课 FFN，结果仍为 `[1,2]`。

with 管理一个临时上下文，作用于其下方的缩进代码。离开代码块后恢复之前的梯度记录状态。函数前的 `@torch.inference_mode()` 是装饰器写法，表示每次调用该函数都在这个推理上下文中执行。

完整 Transformer 将模型宽度改为16，FFN宽度改为32；二维手算与16维完整模型遵循相同的运算规则。

## 10. 训练和推理怎样对应

| 阶段 | 输入 | 核心语句 | 结果 |
|---|---|---|---|
| 前向 | ID [B,T] | `logits = model(ids)` | 词表分数 [B,T,V] |
| 损失 | logits 与错位目标 | `CrossEntropyLoss(...)` | 一个标量 Tensor |
| 反向 | loss | `loss.backward()` | 参数的 .grad |
| 更新 | 参数与已有梯度 | `optimizer.step()` | 新参数 |
| 生成 | 最后位置分数 | `softmax → argmax → cat` | 追加一个 token ID |

CrossEntropyLoss 接收原始 logits，内部包含 log_softmax；训练代码在传入损失前不做 Softmax。`reshape(-1,7)` 将 [2,4,7] 组织成 [8,7]，目标 [2,4] 对应组织成 [8]。

`backward()` 求梯度，`step()` 更新参数。每次反向之前用 `zero_grad()` 清理上一步累积的梯度。梯度与参数形状相同，例如 LM Head 的 weight 和 weight.grad 都为 [7,16]。

`loss.item()` 得到便于显示的 Python 数值；用于反向传播的是原来的 loss Tensor。`tolist()` 适合打印、检查，模型内部的可求导计算继续使用 Tensor。

`model.eval()` 切换模块行为；`torch.inference_mode()` 关闭该段运算的梯度记录。生成时一起使用。train/eval 本身都不执行参数更新。

生成端常用语句：

| 语句 | 输入与输出 | 与前课的对应 |
|---|---|---|
| `logits[:, -1, :]` | [B,T,V] → [B,V] | 选择最后位置的词表分数 |
| `softmax(dim=-1)` | [B,V] → [B,V] | 沿词表轴得到概率 |
| `argmax(dim=-1, keepdim=True)` | [B,V] → [B,1] | 贪心选取ID，并保留用于追加的轴 |
| `torch.cat([ids,next_id], dim=1)` | [B,T] 与 [B,1] → [B,T+1] | 把新token接回输入 |

完整程序中另外几种简写：

| 写法 | 怎样阅读 |
|---|---|
| `for name, p in model.named_parameters():` | 每次得到一对“名字、参数”，解包到name与p |
| `[token_to_id[t] for t in tokens]` | 列表推导式：逐个查字典并收集结果，与前面的for/append等价 |
| `print(f"loss={loss.item():.4f}")` | f字符串：花括号中放表达式，.4f表示显示四位小数 |
| `if __name__ == "__main__":` | 直接运行当前文件时执行下方入口；作为模块导入时不执行该入口 |

## 11. 顺序运行完整流程

```bash
python class5/code/basics.py
python class5/code/infer.py --text 我喜欢喝
python class5/code/train.py
python class5/code/infer.py --checkpoint class5/outputs/trained.pt --text 我喜欢喝
```

第二条命令使用随课权重；第四条使用刚训练的权重。完整模型真实计算 Embedding、因果注意力、FFN 和输出层，生成“我喜欢喝茶”并在 EOS 处停止。

具体页码、Notebook 单元、示例函数与源码行号见 [知识代码对照](knowledge_code_map.md)。PyTorch 官方入门材料见 [Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)；Python 语法可查阅 [控制流与函数](https://docs.python.org/3/tutorial/controlflow.html) 和 [类](https://docs.python.org/3/tutorial/classes.html)。
