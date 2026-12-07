# 第五课知识与代码对照

25 个代码单元按授课顺序执行。每页页脚标注对应单元与源码行号；表中的源码列给出示例函数或完整模型中的对应入口。

| PPT | 知识 | Notebook | 源码定位 |
|---|---|---|---|
| 01 | 用 PyTorch 运行一个 Transformer | 单元 1 | [generate](code/model.py#L73) |
| 02 | Python、PyTorch 与 Transformer 的关系 | 单元 2 | [first_program](code/basics.py#L6) |
| 03 | PyTorch 提供哪些工具 | 单元 2 | [train](code/train.py#L16) |
| 04 | 运行第一段 PyTorch 程序 | 单元 2 | [first_program](code/basics.py#L6) |
| 05 | 读一行代码：名字、属性、调用与关键字 | 单元 3 | [TinyFFN.__init__](code/examples.py#L12) |
| 06 | 列表与字典：保存顺序，建立 token 到 ID 的对应 | 单元 4 | [tokens_to_ids](code/basics.py#L11) |
| 07 | for、if 与缩进：逐项执行并判断停止条件 | 单元 5 | [collect_until_eos](code/basics.py#L18) |
| 08 | 函数：明确输入、处理与返回值 | 单元 6 | [tokens_to_ids](code/basics.py#L11) |
| 09 | 返回多个结果：元组、解包与下划线 | 单元 7 | [value_and_length](code/basics.py#L27) |
| 10 | 类、实例与 self：每个对象保存自己的状态 | 单元 8 | [Scaler](code/basics.py#L33) |
| 11 | 程序里的数据、参数与计算 | 单元 1 | [TinyTransformer](code/model.py#L51) |
| 12 | 张量：把数字组织成可计算的数据 | 单元 9 | [first_program](code/basics.py#L6) |
| 13 | token ID 是整数，向量和权重是浮点数 | 单元 9 | [training_batch](code/model.py#L28) |
| 14 | 读取张量信息与结果：shape、dtype、device | 单元 10 | [main](code/basics.py#L69) |
| 15 | 索引：取一条样本，或取最后一个位置 | 单元 11 | [generate](code/model.py#L73) |
| 16 | dim 与 reshape：指定计算轴，重新组织形状 | 单元 12 | [axes_example](code/basics.py#L48) |
| 17 | 广播：同一组分量加到多行 | 单元 13 | [broadcast_example](code/basics.py#L54) |
| 18 | 矩阵乘法与逐元素乘法 | 单元 14 | [matrix_products](code/basics.py#L60) |
| 19 | 转置：对齐 Q/K 点积的特征维 | 单元 14 | [matrix_products](code/basics.py#L60) |
| 20 | 参数：模型中需要被学习的张量 | 单元 15 | [Example](code/basics.py#L41) |
| 21 | Linear：权重按 [输出宽度, 输入宽度] 存储 | 单元 15 | [make_ffn](code/examples.py#L24) |
| 22 | 第四课 FFN：同一组权重，得到同一结果 | 单元 16 | [make_ffn](code/examples.py#L24) |
| 23 | 用 nn.Module 把层组织成一个模型 | 单元 16 | [TinyFFN](code/examples.py#L11) |
| 24 | Embedding：按 ID 查表，再加上位置向量 | 单元 17 | [TinyTransformer.forward](code/model.py#L60) |
| 25 | 完整模型：层与参数都能逐一定位 | 单元 18 | [TinyTransformer.__init__](code/model.py#L52) |
| 26 | forward：从 ID 序列得到每个位置的词表分数 | 单元 18 | [TinyTransformer.forward](code/model.py#L60) |
| 27 | Block：两次子层计算，两次残差相加 | 单元 18 | [Block.forward](code/model.py#L42) |
| 28 | 因果 mask：每个位置只能读取自身和前文 | 单元 19 | [Block.forward](code/model.py#L42) |
| 29 | 推理：取最后位置，得到下一 token 概率 | 单元 20 | [generate](code/model.py#L73) |
| 30 | 自回归：预测一次，追加一个 ID，再算一次 | 单元 20 | [generate](code/model.py#L73) |
| 31 | 训练样本：把一句话错开一位 | 单元 21 | [training_batch](code/model.py#L28) |
| 32 | 交叉熵：目标 token 的概率越高，损失越小 | 单元 21 | [train](code/train.py#L16) |
| 33 | backward：从一个标量 loss 求出参数梯度 | 单元 22 | [gradient_example](code/examples.py#L32) |
| 34 | step：优化器使用梯度更新参数 | 单元 22 | [gradient_example](code/examples.py#L32) |
| 35 | 训练循环：每次更新都重新计算预测与损失 | 单元 23 | [train](code/train.py#L16) |
| 36 | 训练结果：损失下降，参数确实发生变化 | 单元 23 | [train](code/train.py#L16) |
| 37 | 同一个输入，训练前后的预测不同 | 单元 24 | [generate](code/model.py#L73) |
| 38 | eval 与 inference_mode 负责不同的事情 | 单元 24 | [generate](code/model.py#L73) |
| 39 | 保存与加载：恢复参数后再运行同一个模型 | 单元 25 | [save_checkpoint](code/model.py#L97) |
| 40 | 独立运行：训练、加载、生成 | 单元 25 | [main](code/infer.py#L13) |

## 独立程序

- [basics.py](code/basics.py)：第一段程序、Python语法、维度、广播与矩阵运算。
- [model.py](code/model.py)：词表、编码、Block、完整模型、生成、保存与加载。
- [examples.py](code/examples.py)：第四课 FFN、Parameter 与标量梯度。
- [train.py](code/train.py)：完整 SGD 训练循环。
- [infer.py](code/infer.py)：加载权重，打印逐步预测并生成。
- [计算报告](assets/lesson_report.json)：PPT 中实际参数、损失、概率和生成过程。
