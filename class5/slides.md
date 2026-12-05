# 第五课：用 PyTorch 运行 Transformer

28 页，60 分钟。正文来自 PPT 的同一排版源；数值来自实际训练和推理。


## 01 · 用 PyTorch 运行一个 Transformer

同一份模型完成文本编码、前向计算、训练更新和逐 token 生成。

文本 → ID

我 / 喜欢 / 喝 → [0,2,3]

Embedding + 位置

[1,3] → [1,3,16]

因果 Transformer Block

Norm · Attention · FFN

最终 Norm → LM Head

[1,3,16] → [1,3,7]

最后位置 → Softmax

7 个 token 的概率

选择并追加 ID

茶 → [0,2,3,4]

追加后重新查表

随课权重的实际输出：我喜欢喝 → 茶 → <eos>；你喜欢喝 → 牛奶 → <eos>。

模型仅 2743 个参数，可在 CPU 上完成训练和生成。


## 02 · 程序里的数据、参数与计算

输入决定本次算什么，参数决定怎样算；一次前向计算产生新的中间结果。

对象

程序表示

本课的具体例子

何时变化

输入数据

inputs / targets

整数 ID，[2,4]

更换文本或样本时

模型参数

model.parameters()

Embedding、各层权重与偏置

optimizer.step() 时

中间结果

x / h / logits

向量 [2,4,16]、分数 [2,4,7]

每次前向重新计算

损失与梯度

loss / parameter.grad

标量 loss；梯度与参数同形状

前向计算损失；
反向计算梯度

课堂词表：0 我 / 1 你 / 2 喜欢 / 3 喝 / 4 茶 / 5 牛奶 / 6 <eos>

model.py 定义模型；train.py 更新参数；infer.py 加载参数并生成文本。


## 03 · 张量：把数字组织成可计算的数据

标量、向量、矩阵和批量序列，都由 Tensor 的形状描述。

对象

具体例子

shape

含义

标量

0.5

[]

一个数

向量

[1, -2]

[2]

一个位置的两个分量

矩阵

[[1,-2], [0.5,0.2]]

[2,2]

两行，每行两个分量

批量序列

两条序列，每条四个向量

[2,4,16]

B=2，T=4，D=16

x = torch.tensor([[1.0, -2.0], [0.5, 0.2]])

print(x.shape)

[2, 2]


## 04 · token ID 是整数，向量和权重是浮点数

Python 列表保存元素；PyTorch 张量还带有 dtype、shape 和数值运算规则。

ID：查表地址

ids = torch.tensor(

    [[0, 2, 3]],

    dtype=torch.long,

)

向量：参与连续数值运算

x = torch.tensor(

    [[1.0, -2.0]],

    dtype=torch.float32,

)

属性

ids

x

shape

[1,3]

[1,2]

dtype

torch.int64（long）

torch.float32

ID 从 0 开始编号；ID=3 是查表地址，不是数值大小所代表的语义。


## 05 · 索引：取一条样本，或取最后一个位置

冒号保留该轴，整数索引取出一项；生成时要保留 batch 维。

训练输入 ids：[B,T] = [2,4]

样本

位置0

位置1

位置2

位置3

第0条

0 我

2 喜欢

3 喝

4 茶

第1条

1 你

2 喜欢

3 喝

5 牛奶

ids[0]

ids[:, -1]

hidden[:, -1, :]

[0,2,3,4]      shape [4]

[4,5]                shape [2]

每条最后位置的向量：[2,16]


## 06 · 矩阵乘法与逐元素乘法

@ 组合行与列，* 只将对应位置相乘；它们计算的是不同结果。

A = [[1,2], [3,4]]    B = [[5,6], [7,8]]

矩阵乘法：A @ B

逐元素乘法：A * B

[[19, 22],

 [43, 50]]

[[ 5, 12],

 [21, 32]]

左上角：1×5 + 2×7 = 19

左上角：1×5 = 5

Attention 的 QK 匹配用矩阵乘法；SwiGLU 的两路特征用逐元素乘法。


## 07 · 转置：让 Q 与 K 的特征维相遇

批量矩阵乘法保留前面的维度，最后两个维度按矩阵乘法规则计算。

以一组单头 Q/K 为例：2 条样本，每条 4 个位置，每个匹配向量 8 维。

Q

[2,4,8]

@

K 转置

[2,8,4]

匹配分数

[2,4,4]

scores = q @ k.transpose(-2, -1)

轴

是否改变

结果中的含义

batch 轴 2

保留，各样本独立计算

仍为 2 条样本

特征轴 8

点积时求和消去

每个 query 与每个 key 一个分数


## 08 · 参数：模型中需要被学习的张量

nn.Parameter 赋给 nn.Module 的属性后，会被登记为模型参数。

class Example(nn.Module):

    def __init__(self):

        super().__init__()

        self.w = nn.Parameter(

            torch.tensor([[1.0], [2.0]])

        )

        self.ordinary = torch.tensor([9.0])

自动登记的参数

w：shape [2,1]
requires_grad=True
grad 初始为 None

list(example.named_parameters())

# contains w, not ordinary

model.parameters() 提供
交给优化器的参数。


## 09 · Linear：权重按 [输出宽度, 输入宽度] 存储

nn.Linear(2,4) 把每个二维向量映射成四维向量，不改变前面的 batch 与时间轴。

layer = nn.Linear(2, 4, bias=False)

with torch.no_grad():

    layer.weight.copy_(W1.T)

y = layer(U)

沿用第四课的 W1

数学 W1：[2,4]
PyTorch weight：[4,2]
bias=False：没有偏置

U = [[1., -2.]]

y = [[1., -1., -2., 2.]]

no_grad 中载入手算权重。

$$
y=xW^{\mathsf{T}}+b,\quad x:[1,2],\ W:[4,2],\ y:[1,4]
$$


## 10 · 第四课 FFN：同一组权重，得到同一结果

升维、ReLU、下投影，对应 Linear、ReLU、Linear 三次调用。

输入 U

[1,-2]

Linear(2,4)

[1,-1,-2,2]

ReLU

[1,0,0,2]

Linear(4,2)

[1,2]

a = ffn.up(U)

h = ffn.activation(a)

y = ffn.down(h)

两个 Linear 的参数已经设置为第四课的 W1、W2；偏置均关闭。

相同输入与权重，
输出仍为 [1,2]。


## 11 · 用 nn.Module 把层组织成一个模型

__init__ 创建子层，forward 规定数据经过这些层的顺序。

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

创建模型

ffn = TinyFFN()
创建并登记子层。

执行前向

y = ffn(U)
按 forward 的顺序计算。

参数由优化器更新。


## 12 · Embedding：按 ID 查表，再加上位置向量

内容表与位置表都可训练；相加后仍然为每个位置保留一个 D 维向量。

对象

形状

具体含义

token_embedding.weight

[7,16]

7 个 token，每个对应 16 个可学习的数

position_embedding.weight

[16,16]

最多 16 个位置，每个对应 16 个数

positions = torch.arange(ids.shape[1])

token_vectors = model.token_embedding(ids)

position_vectors = model.position_embedding(positions)

x = token_vectors + position_vectors

[2,4,16] + [4,16] → [2,4,16]：两条样本使用相同的位置编号 0、1、2、3。


## 13 · 完整模型：层与参数都能逐一定位

7 个 token、16 维表示、2 个注意力头、1 个 Block，共 2743 个参数。

TinyTransformer.__init__ 中的子层

self.token_embedding = nn.Embedding(7, 16)

self.position_embedding = nn.Embedding(16, 16)

self.block = Block(16, 2, 32)

self.norm = nn.LayerNorm(16)

self.lm_head = nn.Linear(16, 7)

模块

参数量

两个 Embedding

368

一个 Block

2224

最终 Norm

32

LM Head

119

for name, p in model.named_parameters():

    print(name, p.shape, p.numel())

合计 2743


## 14 · forward：从 ID 序列得到每个位置的词表分数

输入 [B,T]，中间表示 [B,T,D]，输出 logits 为 [B,T,V]。

def forward(self, ids):

    positions = torch.arange(ids.shape[1], device=ids.device)

    x = self.token_embedding(ids) + self.position_embedding(positions)

    x = self.block(x)

    return self.lm_head(self.norm(x))

计算位置

输入形状

输出形状

查表并加入位置

IDs [2,4]

[2,4,16]

Block → 最终 Norm

[2,4,16]

[2,4,16]

LM Head

[2,4,16]

logits [2,4,7]


## 15 · Block：两次子层计算，两次残差相加

注意力读取可见上下文，FFN 分别处理各位置；两次相加都保留 D 维接口。

Block.forward 的核心计算

u = self.norm1(x)

context, _ = self.attention(

    u, u, u, attn_mask=mask,

    need_weights=False,

)

h = x + context

return h + self.ffn(self.norm2(h))

Attention 内部

分别投影出 Q/K/V；
2 个头，每个头 8 维。

FFN 内部

Linear(16,32) → ReLU
→ Linear(32,16)

x、context、h 和输出都为 [B,T,16]。


## 16 · 因果 mask：每个位置只能读取自身和前文

在 nn.MultiheadAttention 的布尔 attn_mask 中，True 表示该连接被屏蔽。

4 个位置：行是 query，列是 key

query / key

0

1

2

3

0

可读

禁止

禁止

禁止

1

可读

可读

禁止

禁止

2

可读

可读

可读

禁止

3

可读

可读

可读

可读

mask = torch.triu(

    torch.ones(

        4, 4, dtype=torch.bool

    ),

    diagonal=1,

)

True 位于严格上三角，表示禁止读取未来位置。

实测：把最后一个输入从“茶”换成“牛奶”，前三个位置的 logits 保持不变。


## 17 · 推理：取最后位置，得到下一 token 概率

已训练模型输入“我喜欢喝”，得到 [1,3,7] 的 logits；最后一行用于续写。

logits = trained(ids)

last = logits[:, -1, :]

probs = last.softmax(dim=-1)

next_id = probs.argmax(dim=-1)

输入：[0,2,3] → 我 / 喜欢 / 喝
logits：[1,3,7]
last、probs：[1,7]

贪心选择 ID=4，对应 token“茶”。

token

logit

概率

我

-0.608

0.0010

你

-0.871

0.0007

喜欢

-0.634

0.0009

喝

-1.823

0.0003

茶

6.337

0.9957

牛奶

-0.325

0.0013

<eos>

-2.404

0.0002


## 18 · 自回归：预测一次，追加一个 ID，再算一次

新 token 成为下一步输入的一部分；生成结束标记 <eos> 后停止。

步骤

本次输入

本次输出形状

追加的 token

1

我 / 喜欢 / 喝

[1,3,7]

茶：p=0.9957

2

我 / 喜欢 / 喝 / 茶

[1,4,7]

<eos>：p=0.9987

logits = model(ids)

next_id = logits[:, -1, :].argmax(-1, keepdim=True)

ids = torch.cat([ids, next_id], dim=1)

if next_id.item() == EOS_ID:

    break

循环每次追加一个 ID；完整函数还设置生成步数与最大上下文长度。


## 19 · 训练样本：把一句话错开一位

输入当前位置，目标是它后面的 token；同一条序列提供多个监督位置。

原句：我 / 喜欢 / 喝 / 茶 / <eos>

任务

位置0

位置1

位置2

位置3

输入

我

喜欢

喝

茶

目标

喜欢

喝

茶

<eos>

inputs  = full[:, :-1]

targets = full[:, 1:]

两条原句组成 full：[2,5]
错位后 inputs、targets：[2,4]
每条句子提供 4 个预测目标。

另一条原句：你 / 喜欢 / 喝 / 牛奶 / <eos>；同样错开一位构造训练对。


## 20 · 交叉熵：目标 token 的概率越高，损失越小

训练使用所有位置的原始 logits，平均计算 2×4=8 个预测任务的损失。

目标概率为 0.1，单位置损失约 2.303；提高到 0.9，损失约 0.105。

loss_fn = nn.CrossEntropyLoss()

loss = loss_fn(

    logits.reshape(-1, 7),

    targets.reshape(-1),

)

8 个位置一起计算

logits：[2,4,7] → [8,7]
targets：[2,4] → [8]
返回平均损失：一个标量。

CrossEntropyLoss 接收原始 logits；内部已包含 log_softmax，不先手动做 Softmax。

$$
L=-\frac{1}{BT}\sum_{b,t}\log p_\theta\!\left(y_{b,t}\mid x_{b,\leq t}\right)
$$


## 21 · backward：从一个标量 loss 求出参数梯度

计算图记录运算关系；反向传播按链式法则求导，不修改参数值。

w = nn.Parameter(torch.tensor(1.0))

loss = (w - 3) ** 2

loss.backward()

时刻

w

w.grad

前向后

1

None

backward 后

1

-4

loss=4；backward 算出“w 增大时，loss 当前怎样变化”，参数本身仍为 1。

推广到矩阵：weight.shape=[7,16]，weight.grad.shape 也为 [7,16]。

$$
L=(w-3)^2,\qquad \frac{\partial L}{\partial w}=2(w-3)
$$


## 22 · step：优化器使用梯度更新参数

SGD 按 w←w−ηg 更新；下一次 loss 必须用更新后的参数重新计算。

SGD 按 w←w-ηg 更新；下一次 loss 必须用更新后的参数重新计算。

optimizer = torch.optim.SGD([w], lr=0.1)

optimizer.step()

new_loss = (w - 3) ** 2

重新前向计算

旧 loss：4
新 loss：2.56

操作

改变什么

保留什么

backward()

写入或累加 .grad

参数值不变

step()

根据梯度更新参数

旧梯度、已算出的 loss 不自动刷新

zero_grad()

清理上次累积的梯度

参数值不变

$$
w_{\mathrm{new}}=w_{\mathrm{old}}-\eta g=1-0.1\times(-4)=1.4
$$


## 23 · 训练循环：每次更新都重新计算预测与损失

一次训练步包含清理梯度、前向、损失、反向和参数更新。

model.train()

optimizer = torch.optim.SGD(model.parameters(), lr=0.2)

loss_fn = nn.CrossEntropyLoss()



for step in range(300):

    optimizer.zero_grad()

    logits = model(inputs)

    loss = loss_fn(logits.reshape(-1, 7), targets.reshape(-1))

    loss.backward()

    optimizer.step()

每次循环都是一次新的前向和反向；同一批两条样本产生 8 个位置的平均损失。


## 24 · 训练结果：损失下降，参数确实发生变化

固定随机种子，SGD 学习率 0.2；两条样本重复训练 300 步。

实际记录的训练损失

0

1

2

1

100

200

300

更新前

loss

1

1.8474

2

1.2891

10

0.3154

50

0.0439

100

0.0086

200

0.0032

300

0.0019

第一次更新的一个权重：0.08097 - 0.2 × (-0.05893) ≈ 0.09275


## 25 · 同一个输入，训练前后的预测不同

训练改变参数；输入编码、模型结构和贪心选择规则保持相同。

固定输入：我 / 喜欢 / 喝；比较同一个下一 token 分布

候选 token

随机初始化的模型

300 步训练后的模型

茶

0.2107

0.9957

牛奶

0.0675

0.0013

<eos>

0.2494

0.0002

我喜欢喝 → 茶 → <eos>

你喜欢喝 → 牛奶 → <eos>


## 26 · eval 与 inference_mode 负责不同的事情

模式切换影响模块行为；梯度开关决定是否记录用于求导的运算。

操作

负责什么

会更新参数吗

model.train()

切换为训练模式，例如启用 Dropout

不会

model.eval()

切换为评估模式，例如关闭 Dropout

不会；仍可求导

torch.inference_mode()

关闭该代码段的梯度记录

不会

optimizer.step()

使用已有梯度执行优化器更新

会

model.eval()

with torch.inference_mode():

    logits = model(ids)

推理时，两者配合使用。


## 27 · 保存与加载：恢复参数后再运行同一个模型

权重、模型配置和 token ID 的对应关系，需要一起保存并正确恢复。

torch.save({

    "config": CONFIG,

    "vocab": VOCAB,

    "state_dict": model.state_dict(),

}, path)

三个部分共同恢复

config：层的尺寸
vocab：ID 与文本的对应
state_dict：各参数的数值

save_checkpoint(model, path)

restored = load_checkpoint(path)

实际核对：重新加载前后，相同输入得到相同 logits，贪心生成结果也相同。


## 28 · 独立运行：训练、加载、生成

从仓库根目录运行两条命令，得到可保存、可重新加载的 Transformer 权重。

python class5/code/train.py

python class5/code/infer.py \

    --checkpoint class5/outputs/trained.pt \

    --text 我喜欢喝

输出：我喜欢喝 → 茶 → <eos>；显示文本为“我喜欢喝茶”。

前课知识

第五课中的实现

Token、Embedding、位置

encode / nn.Embedding / position_embedding

Q/K/V、因果注意力

nn.MultiheadAttention / attn_mask

Norm、FFN、残差

nn.LayerNorm / nn.Linear / nn.ReLU / 相加

loss、梯度、生成

CrossEntropyLoss / backward / step / generate
