# 第五课逐页教案

40 页，60 分钟讲授。配套 [Notebook](demo.ipynb)、[语法与接口详解](python_pytorch_reference.md) 与 [代码](code/model.py)。

## 课前准备

在课前安装依赖并顺序执行 Notebook；课堂使用 CPU。准备两个窗口：PPT 和 Notebook。开场加载 assets/tiny_transformer.pt，训练部分另建随机参数模型。Notebook 用 trained 表示随课模型，用 model 表示正在学习、训练的模型。

本节的60分钟安排以讲解与教师演示为主；若学生逐行跟练，另留约20分钟。开场单元由教师提前运行，环境与路径准备不占用课堂讲解时间。新语法先运行短例，再到模型中定位相同写法。

## 时间安排

| 时间（分钟） | PPT | 内容 |
|---|---|---|
| 0–1 | 01 | 用 PyTorch 运行一个 Transformer |
| 1–3 | 02 | Python、PyTorch 与 Transformer 的关系 |
| 3–4 | 03 | PyTorch 提供哪些工具 |
| 4–6 | 04 | 运行第一段 PyTorch 程序 |
| 6–7 | 05 | 读一行代码：名字、属性、调用与关键字 |
| 7–9 | 06 | 列表与字典：保存顺序，建立 token 到 ID 的对应 |
| 9–11 | 07 | for、if 与缩进：逐项执行并判断停止条件 |
| 11–13 | 08 | 函数：明确输入、处理与返回值 |
| 13–14 | 09 | 返回多个结果：元组、解包与下划线 |
| 14–16 | 10 | 类、实例与 self：每个对象保存自己的状态 |
| 16–17 | 11 | 程序里的数据、参数与计算 |
| 17–19 | 12 | 张量：把数字组织成可计算的数据 |
| 19–20 | 13 | token ID 是整数，向量和权重是浮点数 |
| 20–21 | 14 | 读取张量信息与结果：shape、dtype、device |
| 21–23 | 15 | 索引：取一条样本，或取最后一个位置 |
| 23–25 | 16 | dim 与 reshape：指定计算轴，重新组织形状 |
| 25–26 | 17 | 广播：同一组分量加到多行 |
| 26–28 | 18 | 矩阵乘法与逐元素乘法 |
| 28–29 | 19 | 转置：对齐 Q/K 点积的特征维 |
| 29–31 | 20 | 参数：模型中需要被学习的张量 |
| 31–33 | 21 | Linear：权重按 [输出宽度, 输入宽度] 存储 |
| 33–34 | 22 | 第四课 FFN：同一组权重，得到同一结果 |
| 34–36 | 23 | 用 nn.Module 把层组织成一个模型 |
| 36–38 | 24 | Embedding：按 ID 查表，再加上位置向量 |
| 38–39 | 25 | 完整模型：层与参数都能逐一定位 |
| 39–41 | 26 | forward：从 ID 序列得到每个位置的词表分数 |
| 41–43 | 27 | Block：两次子层计算，两次残差相加 |
| 43–44 | 28 | 因果 mask：每个位置只能读取自身和前文 |
| 44–46 | 29 | 推理：取最后位置，得到下一 token 概率 |
| 46–47 | 30 | 自回归：预测一次，追加一个 ID，再算一次 |
| 47–49 | 31 | 训练样本：把一句话错开一位 |
| 49–51 | 32 | 交叉熵：目标 token 的概率越高，损失越小 |
| 51–52 | 33 | backward：从一个标量 loss 求出参数梯度 |
| 52–53 | 34 | step：优化器使用梯度更新参数 |
| 53–55 | 35 | 训练循环：每次更新都重新计算预测与损失 |
| 55–56 | 36 | 训练结果：损失下降，参数确实发生变化 |
| 56–57 | 37 | 同一个输入，训练前后的预测不同 |
| 57–58 | 38 | eval 与 inference_mode 负责不同的事情 |
| 58–59 | 39 | 保存与加载：恢复参数后再运行同一个模型 |
| 59–60 | 40 | 独立运行：训练、加载、生成 |

## 01 · 用 PyTorch 运行一个 Transformer

**时长：1 分钟。** 从随课权重运行两条生成，指出这不是给定分数表。沿图解释编码、位置、因果 Block、最终 Norm、LM Head 和解码。开场使用已训练权重，之后训练部分另建随机模型。

**运行与定位**：Notebook 单元 1；[generate](code/model.py#L73)。


## 02 · Python、PyTorch 与 Transformer 的关系

**时长：2 分钟。** 用三个层级区分语言、工具和架构。PyTorch通过import torch使用，提供张量计算、自动求导、神经网络层和优化器；模型结构和数据仍由程序定义。框架本身不等于训练好的大模型。

**运行与定位**：Notebook 单元 2；[first_program](code/basics.py#L6)。


## 03 · PyTorch 提供哪些工具

**时长：1 分钟。** 按一条训练语句链解释torch.tensor、nn.Linear、loss.backward和torch.optim.SGD的职责。nn 是 torch.nn 的导入简称。前向由已定义的层和运算执行，Autograd记录关系并在反向求导。

**运行与定位**：Notebook 单元 2；[train](code/train.py#L16)。


## 04 · 运行第一段 PyTorch 程序

**时长：2 分钟。** 课前按根目录environment.yml创建newbie；课堂先conda activate newbie，再运行code/basics.py。区分终端命令、python文件路径和文件内部的Python语句。Notebook选择Python (newbie)内核，并从第一单元顺序执行。展示2×2张量加1的实际结果。

**运行与定位**：Notebook 单元 2；[first_program](code/basics.py#L6)。


## 05 · 读一行代码：名字、属性、调用与关键字

**时长：1 分钟。** 逐项解释layer=nn.Linear(in_features=2,out_features=4,bias=False)。创建对象与执行layer(x)不同；layer.weight是属性，layer.parameters()是方法调用。True/False是布尔值。

**运行与定位**：Notebook 单元 3；[TinyFFN.__init__](code/examples.py#L12)。


## 06 · 列表与字典：保存顺序，建立 token 到 ID 的对应

**时长：2 分钟。** tokens是有序字符串列表，token_to_id是字典。tokens[0]与token_to_id['我']分别表示序号索引与键查询。演示append、len和切片，得到[0,2,3]。此处已给出token边界，整段文本仍由model.encode处理。

**运行与定位**：Notebook 单元 4；[tokens_to_ids](code/basics.py#L11)。


## 07 · for、if 与缩进：逐项执行并判断停止条件

**时长：2 分钟。** 遍历我/喜欢/喝/EOS；EOS时break跳出循环，未遇EOS才append。=赋值，==比较。range(3)产生0、1、2。把这些语法对应到训练步数循环和生成停止条件。

**运行与定位**：Notebook 单元 5；[collect_until_eos](code/basics.py#L18)。


## 08 · 函数：明确输入、处理与返回值

**时长：2 分钟。** 用tokens_to_ids(tokens,token_to_id)展示两个输入和一个返回列表；ids是函数内的局部变量，result接收返回值。不执行调用只定义函数，不会自动运行函数体。展示位置参数与关键字参数的同一次调用。

**运行与定位**：Notebook 单元 6；[tokens_to_ids](code/basics.py#L11)。


## 09 · 返回多个结果：元组、解包与下划线

**时长：1 分钟。** value_and_length返回(total,count)，使用total,count=...解包。a,b=Scaler等后续不混淆。context,_=attention中下划线也是普通变量名，习惯表示后续不用的返回项；need_weights=False时第二项为None。

**运行与定位**：Notebook 单元 7；[value_and_length](code/basics.py#L27)。


## 10 · 类、实例与 self：每个对象保存自己的状态

**时长：2 分钟。** Scaler(2)与Scaler(3)是两个对象，factor各自独立，apply(4)得到8与12。a.apply(4)调用时Python将a自动传给self。factor是普通整数属性，不是可训练参数。后续用nn.Module为层和参数增加注册管理。

**运行与定位**：Notebook 单元 8；[Scaler](code/basics.py#L33)。


## 11 · 程序里的数据、参数与计算

**时长：1 分钟。** 用 inputs、model.parameters()、logits 和 loss 区分对象。输入与激活不是参数；同一套权重被所有位置和样本共享。介绍 model.py、train.py、infer.py 三个入口。

**运行与定位**：Notebook 单元 1；[TinyTransformer](code/model.py#L51)。


## 12 · 张量：把数字组织成可计算的数据

**时长：2 分钟。** 按 0、1、2、3 维展示具体数值；一个 token 的表示对应最后一维，batch 与时间是独立轴。shape 是每个轴的长度，而不是参数量。

**运行与定位**：Notebook 单元 9；[first_program](code/basics.py#L6)。


## 13 · token ID 是整数，向量和权重是浮点数

**时长：1 分钟。** 展示 long ID 与 float32 向量；ID 仅用于索引，不能直接当作语义大小。区分 Python list 的加法拼接与 Tensor 的逐元素加法。

**运行与定位**：Notebook 单元 9；[training_batch](code/model.py#L28)。


## 14 · 读取张量信息与结果：shape、dtype、device

**时长：1 分钟。** 课堂固定CPU。x.to('cpu')返回目标设备上的张量，应保留返回结果；模型.to(device)与输入.to(device)配套。item只适用于单元素张量，tolist转换为Python数值或嵌套列表；两者用于查看结果。

**运行与定位**：Notebook 单元 10；[main](code/basics.py#L72)。


## 15 · 索引：取一条样本，或取最后一个位置

**时长：2 分钟。** inputs 为 2×4，hidden 为 2×4×16。解释 ids[0]、ids[:,-1]、hidden[:,-1,:] 的轴变化；-1 表示最后一项。

**运行与定位**：Notebook 单元 11；[generate](code/model.py#L73)。


## 16 · dim 与 reshape：指定计算轴，重新组织形状

**时长：2 分钟。** x=[[1,2,3],[4,5,6]]。sum(dim=0)跨两行相加得[5,7,9]；sum(dim=1)每行求和得[6,15]；dim=-1表示最后一轴。reshape(-1)自动推算为6，reshape(3,2)保留元素顺序。区分索引-1、dim=-1和reshape里的-1。

**运行与定位**：Notebook 单元 12；[axes_example](code/basics.py#L51)。


## 17 · 广播：同一组分量加到多行

**时长：1 分钟。** x=[2,2]、offset=[2]，逐行加[10,20]得[[11,22],[13,24]]。广播不要求手动复制数据。连接位置向量[4,16]加到[2,4,16]，最左缺失轴视为1；不要把这种扩展解释成创建新的可学习参数。

**运行与定位**：Notebook 单元 13；[broadcast_example](code/basics.py#L57)。


## 18 · 矩阵乘法与逐元素乘法

**时长：2 分钟。** 两组明确 2×2 矩阵，同时给出 @ 与 * 的结果。逐项算左上角，避免把 Attention 点积和 SwiGLU 门控乘法混淆。

**运行与定位**：Notebook 单元 14；[matrix_products](code/basics.py#L63)。


## 19 · 转置：对齐 Q/K 点积的特征维

**时长：1 分钟。** 以一个注意力头的 Q/K 为例：[B,T,d_h]=[2,4,8]，2 是 batch。K.transpose(-2,-1) 后为 [2,8,4]，结果 [2,4,4]。完整模型有两个头，合在一起为 [B,H,T,d_h]=[2,2,4,8]，每个头独立按相同规则计算。此页全1张量用于核对形状，实际Q/K由投影生成。

**运行与定位**：Notebook 单元 14；[matrix_products](code/basics.py#L63)。


## 20 · 参数：模型中需要被学习的张量

**时长：2 分钟。** 比较 Parameter 属性与普通 Tensor 属性；展示 named_parameters、requires_grad 和初始 grad=None。requires_grad=True 的普通张量也能求梯度，但不会仅凭这个标志自动注册到模型。

**运行与定位**：Notebook 单元 15；[Example](code/basics.py#L44)。


## 21 · Linear：权重按 [输出宽度, 输入宽度] 存储

**时长：2 分钟。** 用第四课 W1 的转置设置 Linear.weight，bias=False。代码中的 weight=[4,2]，数学行向量计算为 u@weight.T；输出 [1,-1,-2,2]。

**运行与定位**：Notebook 单元 15；[make_ffn](code/examples.py#L24)。


## 22 · 第四课 FFN：同一组权重，得到同一结果

**时长：1 分钟。** 沿用 u=[1,-2]、W1=[2,4]、W2=[4,2]、零偏置；结果 [1,2]。样例 make_ffn 已在 no_grad 中载入相同矩阵，防止把默认随机初始化当成手算权重。

**运行与定位**：Notebook 单元 16；[make_ffn](code/examples.py#L24)。


## 23 · 用 nn.Module 把层组织成一个模型

**时长：2 分钟。** 完整展示 TinyFFN 类。解释 self、super().__init__、__init__ 与 forward 的区别；model(x) 触发前向调用，不是更新权重。up/down 的权重自动被父模型发现。

**运行与定位**：Notebook 单元 16；[TinyFFN](code/examples.py#L11)。


## 24 · Embedding：按 ID 查表，再加上位置向量

**时长：2 分钟。** 课堂编码为固定词表最长匹配，不重新训练 BPE。两条序列长 4，token 表 [7,16]，位置表 [16,16]，positions=[0,1,2,3]；位置向量 [4,16] 向 batch 维广播。

**运行与定位**：Notebook 单元 17；[TinyTransformer.forward](code/model.py#L60)。


## 25 · 完整模型：层与参数都能逐一定位

**时长：1 分钟。** 展示 TinyTransformer 中的层定义与参数清单。Block=[2224]、两个 Embedding=[368]、最终 Norm=[32]、LM Head=[119] 合计 2743。课堂模型使用 ReLU 与可学习位置表，与前课已介绍的结构对应。

**运行与定位**：Notebook 单元 18；[TinyTransformer.__init__](code/model.py#L52)。


## 26 · forward：从 ID 序列得到每个位置的词表分数

**时长：2 分钟。** 按源码逐行追踪 TinyTransformer.forward；token 与 position 相加，经过 Block，再最终 Norm，最后 LM Head。明确模型本体返回 logits，Softmax 与解码在生成端处理。

**运行与定位**：Notebook 单元 18；[TinyTransformer.forward](code/model.py#L60)。


## 27 · Block：两次子层计算，两次残差相加

**时长：2 分钟。** 展示 Block.forward 的核心 5 行及形状。attention(u,u,u) 三个输入相同是自注意力的来源，内部仍有不同的 Q/K/V 投影权重。2头各宽8；拼接输出投影后恢复16。mask 构造在下一页。

**运行与定位**：Notebook 单元 18；[Block.forward](code/model.py#L42)。


## 28 · 因果 mask：每个位置只能读取自身和前文

**时长：1 分钟。** 以4位置上三角矩阵解释 bool mask，行是 query，列是 key。此接口 True=禁止；不要推广到所有PyTorch接口。实际更换最后一个输入，核对前三位置 logits 不变，验证无未来信息泄漏。

**运行与定位**：Notebook 单元 19；[Block.forward](code/model.py#L42)。


## 29 · 推理：取最后位置，得到下一 token 概率

**时长：2 分钟。** 使用随课 checkpoint，展示7词表分数与概率，茶概率0.9957。解释 logits[:,-1,:] 为 [1,7]，softmax(dim=-1) 对词表轴归一化。argmax 为贪心选择。

**运行与定位**：Notebook 单元 20；[generate](code/model.py#L73)。


## 30 · 自回归：预测一次，追加一个 ID，再算一次

**时长：1 分钟。** 展示两步真实 trace：我喜欢喝→茶、我喜欢喝茶→EOS，T从3变4。torch.cat dim=1追加时间轴。max_new_tokens 限制循环；课堂完整前缀重算，无KV cache。完整实现见 model.generate。

**运行与定位**：Notebook 单元 20；[generate](code/model.py#L73)。


## 31 · 训练样本：把一句话错开一位

**时长：2 分钟。** 两条等长样本，无需padding；full=[2,5]，输入full[:,:-1]=[2,4]，目标full[:,1:]=[2,4]。我/你提供不同上下文，分别学茶/牛奶。两句数据用于记忆与流程核对，不当成泛化验证。

**运行与定位**：Notebook 单元 21；[training_batch](code/model.py#L28)。


## 32 · 交叉熵：目标 token 的概率越高，损失越小

**时长：2 分钟。** 解释展平将 [2,4,7] 变 [8,7]，targets变[8]且次序相同。CrossEntropyLoss内部包含log_softmax，不先外部softmax；损失为平均负对数目标概率。初始loss来自随机模型1.847409。

**运行与定位**：Notebook 单元 21；[train](code/train.py#L16)。


## 33 · backward：从一个标量 loss 求出参数梯度

**时长：1 分钟。** L=(w-3)^2,w=1，loss4，梯度-4。w.grad初始None、backward后-4、w仍1。对矩阵参数grad形状与参数相同，同一参数在各样本与位置的贡献累积。

**运行与定位**：Notebook 单元 22；[gradient_example](code/examples.py#L32)。


## 34 · step：优化器使用梯度更新参数

**时长：1 分钟。** 延续同一个标量，lr0.1，w1→1.4，loss4→2.56。step不会清空梯度，zero_grad在下一次backward前清理，默认可能置None。保存的旧loss张量数值仍4。

**运行与定位**：Notebook 单元 22；[gradient_example](code/examples.py#L32)。


## 35 · 训练循环：每次更新都重新计算预测与损失

**时长：2 分钟。** 展示与train.py相同SGD0.2与300步循环。每步使用同一批2条样本和8监督位置，model.train()设置训练模式；不是只在循环外算一次loss。

**运行与定位**：Notebook 单元 23；[train](code/train.py#L16)。


## 36 · 训练结果：损失下降，参数确实发生变化

**时长：1 分钟。** 曲线展示记录点，初始loss1.8474，最后更新后0.001887；step300记录是最后更新前0.001895。展示lm_head.weight[4,0]的第一次SGD更新，明确这是矩阵中的一个元素。

**运行与定位**：Notebook 单元 23；[train](code/train.py#L16)。


## 37 · 同一个输入，训练前后的预测不同

**时长：1 分钟。** 对我喜欢喝，随机初始茶概率0.210745→0.995652；生成我喜欢喝茶和你喜欢喝牛奶。这里展示训练样本上的学习结果，泛化需要另准备测试集。

**运行与定位**：Notebook 单元 24；[generate](code/model.py#L73)。


## 38 · eval 与 inference_mode 负责不同的事情

**时长：1 分钟。** model.train/eval管理Dropout等模块的行为，eval本身不冻结参数；inference_mode停止本段梯度记录，不自动切eval。课堂Dropout=0，但API职责仍需分清。训练需要grad，推理两者配合。

**运行与定位**：Notebook 单元 24；[generate](code/model.py#L73)。


## 39 · 保存与加载：恢复参数后再运行同一个模型

**时长：1 分钟。** 展示save_checkpoint字典与load_checkpoint：config、vocab、state_dict；weights_only加载CPU，创建模型再load_state_dict。验证加载前后相同输入logits完全相同，区别于只保存生成文本。

**运行与定位**：Notebook 单元 25；[save_checkpoint](code/model.py#L97)。


## 40 · 独立运行：训练、加载、生成

**时长：1 分钟。** 运行train.py默认输出outputs/trained.pt，再infer.py明确使用这个文件。默认infer加载assets随课权重，两种用途在教案说明。课后改两条训练句的饮品对应，重新训练观察参数学习；仅运行词表内文本。

**运行与定位**：Notebook 单元 25；[main](code/infer.py#L13)。


## 课堂结果与讲解边界

模型为 decoder-only 的 Pre-Norm 因果结构。ReLU FFN 与可学习位置表均为前课已讲结构；注意力由 nn.MultiheadAttention 完成，内部包含独立 Q/K/V 投影。固定小词表使用最长匹配编码，完整文本编码、模型计算与生成循环均实际执行。

两句训练数据用于展示样本学习。训练数据上 loss 下降不表示已具备通用语言能力。生成实现完整前缀重算，未使用 KV Cache；输出长度受位置表与生成步数限制。

PPT 中所有训练数值以 assets/lesson_report.json 为准。打印的 step loss 是对应更新前的损失；最终 loss 另做一次前向计算。不同 PyTorch 版本可能带来末位浮点差异。

## 课后练习

1. 打印 lm_head.weight 和其梯度的形状，解释为什么相同。
2. 将生成函数的 argmax 替换为 torch.multinomial(probabilities, 1)，比较多次输出。
3. 在 model.training_batch 中交换两句中的“茶”和“牛奶”，重新训练，比较相同提示词的续写。仅改变输入文字不会改变模型已学习的参数。

## 参考接口

- [Python：控制流与函数](https://docs.python.org/3/tutorial/controlflow.html)
- [Python：类与实例](https://docs.python.org/3/tutorial/classes.html)
- [PyTorch：张量](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)
- [PyTorch：创建模型、训练、保存](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html)
- [Linear：权重形状](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)
- [MultiheadAttention：mask 与参数](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html)
- [Autograd 与模式](https://docs.pytorch.org/docs/stable/notes/autograd.html)
