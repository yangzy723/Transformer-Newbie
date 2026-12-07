# Transformer Newbie

面向会一点 Python、没学过深度学习的同学，通过能逐行解释的代码理解 Transformer。

## 第一节课：三个问题，60 分钟

**文字怎么变成数字？怎样混合上下文？怎样选出下一个 token？**

全课沿用“我 喜欢 喝”这个例子。课堂代码只用 Python 标准库，无需安装包。

```bash
python3 class1/code/lesson.py
```

从 **[class1 教学入口](class1/README.md)** 开始：

- [简明版 PPT：16 页，含讲者备注](class1/class1_simple.pptx)
- [教师讲稿：按分钟、按输入和输出讲解](class1/teacher_guide.md)
- [学生讲义：三个步骤和两次 Softmax](class1/student_handout.md)
- [Notebook：六个短单元，保留实际执行输出](class1/demo.ipynb)

课堂脚本采用人工二维向量和输出参数，展示一次计算；完整模型训练保留在 [optional/](class1/optional/README.md)，供后续课程使用。

## 第二节课：Token、Embedding 与位置信息，60 分钟

文本为什么这样切分？token ID 为什么查成向量？模型怎样获得顺序信息？

从 **[class2 教学入口](class2/README.md)** 开始：

- [20 页授课 PPT](class2/class2_tokens_embeddings_positions.pptx)
- [第二课教案](class2/teacher_guide.md)
- [课堂 Notebook](class2/demo.ipynb)
- [学生讲义](class2/student_handout.md)

第二课包含加权 BPE 与 rank 编码、真实 ByteLevel Tokenizers 配置、PyTorch embedding 梯度和下一 token 训练，以及正弦编码、RoPE 推导和多头接口。使用本地语料与配置，安装依赖后可离线运行。


## 第三节课：复习与 Attention，60 分钟

距离前两课较久时，先用25分钟恢复知识链路，再用同一组小矩阵深入Q/K/V、缩放、因果mask、逐行Softmax与V的加权汇总。

从 **[class3 教学入口](class3/README.md)** 开始：

- [36页课堂PPT](class3/class3_attention.pptx) / [PDF](class3/class3_attention.pdf)
- [逐页教案](class3/teacher_guide.md) / [学生讲义](class3/student_handout.md)
- [课堂Notebook](class3/demo.ipynb)，含实际执行输出
- [整套预览](class3/assets/slides_preview.jpg)

三个实验分别修改V、K和未来输入，观察权重、输出与因果性。下一课接多头、输出投影、残差、Norm和FFN，后续安排见[课程地图](class3/course_map.md)。

## 第四节课：Transformer Block 与输出采样

**30页，60分钟。** 从完整 Transformer 数据流开始，解释 Norm、多头注意力、FFN 和非线性激活，再计算词表分数、概率与不同采样方法。

从 **[class4 教学入口](class4/README.md)** 开始：

- [30页PPT](class4/class4_ffn_activation_sampling.pptx) / [PDF](class4/class4_ffn_activation_sampling.pdf)
- [整套预览](class4/assets/slides_preview.jpg) / [逐页教案](class4/teacher_guide.md)
- [20个已执行代码单元的Notebook](class4/demo.ipynb) / [知识代码对照](class4/knowledge_code_map.md)

输出层与后续采样沿用同一组 logits；各数值算例均可离线复算。

## 第五节课：用 PyTorch 运行 Transformer

**40 页，约60分钟讲授，逐行跟练另留约20分钟。** 从 Python 与 PyTorch 的关系、安装运行和基本语法开始，再学习张量、矩阵、参数与模型类，用同一个小型因果 Transformer 完成推理、训练、自回归生成与权重保存。

从 **[class5 教学入口](class5/README.md)** 开始：

- [40 页课堂 PPT](class5/class5_pytorch.pptx) / [PDF](class5/class5_pytorch.pdf)
- [25 个已执行代码单元的 Notebook](class5/demo.ipynb)
- [Python / PyTorch 详解](class5/python_pytorch_reference.md) / [基础短例](class5/code/basics.py)
- [逐页教案](class5/teacher_guide.md) / [知识代码对照](class5/knowledge_code_map.md)
- [整套预览](class5/assets/slides_preview.jpg)
- [模型](class5/code/model.py) / [训练](class5/code/train.py) / [推理](class5/code/infer.py)

CPU 运行，无需下载模型。随课提供实际训练权重，重新训练后可生成“我喜欢喝茶”和“你喜欢喝牛奶”。
