# 第五课：用 PyTorch 运行 Transformer

**40 页，约60分钟讲授；逐行跟练另留约20分钟。** 先解释 PyTorch 是什么、怎样运行和阅读 Python 程序，再通过短例学习张量与参数，最后用同一个小型 Transformer 完成前向、训练、生成与保存加载。全部在 CPU 上运行，无需下载模型或语料。

| 材料 | 内容 |
|---|---|
| [课堂 PPTX](class5_pytorch.pptx) / [PDF](class5_pytorch.pdf) | 完整数据流、张量形状、参数与梯度、实际训练及生成 |
| [课堂 Notebook](demo.ipynb) | 25 个已执行代码单元，保留真实输出 |
| [Python / PyTorch 详解](python_pytorch_reference.md) | 安装与运行、语法、类、张量、维度与模型代码的具体对应 |
| [逐页教案](teacher_guide.md) | 60 分钟安排、代码操作、数值说明与课后练习 |
| [知识代码对照](knowledge_code_map.md) | 每页对应的 Notebook 单元、示例函数或模型入口及实际源码行号 |
| [整套预览](assets/slides_preview.jpg) / [文字稿](slides.md) | 快速备课与检索 |
| [训练报告](assets/lesson_report.json) | 参数形状、损失、概率、更新记录与生成轨迹 |
| [随课权重](assets/tiny_transformer.pt) | 已用两句课堂样本训练的小型模型 |

## 课堂安排

| 时间 | 内容 |
|---|---|
| 0–6 分钟 | 完整生成演示；Python、PyTorch、模型与参数；安装与运行 |
| 6–17 分钟 | 赋值与调用、列表与字典、循环与条件、函数、解包、类与 self |
| 17–29 分钟 | Tensor、类型与设备、索引、dim、reshape、广播、乘法与转置 |
| 29–36 分钟 | Parameter、Linear、第四课 FFN、nn.Module |
| 36–47 分钟 | Embedding、完整模型、因果 mask、推理与自回归生成 |
| 47–56 分钟 | 错位目标、交叉熵、梯度、SGD、实际训练与参数变化 |
| 56–60 分钟 | 训练后生成、模式切换、保存加载与独立运行 |

逐页时间以教案中的60分钟表为准，课堂以教师讲解与演示为主。Notebook 提供完整模型定义与可修改单元；每页页脚直接标出对应的单元编号和源码位置。基础短例的知识与数字先单独讲清，再到完整模型中找到相同的语法和操作。

## 安装与运行

使用根目录 [environment.yml](../environment.yml) 定义的 `newbie` 环境，首次创建见[安装说明](../README.md)。在仓库根目录运行：

```bash
conda activate newbie
python class5/code/basics.py
python class5/code/infer.py --text 我喜欢喝
python class5/code/infer.py --text 你喜欢喝
```

Notebook 选择 `Python (newbie)` 内核并从第一个代码单元开始执行。统一环境已包含 JupyterLab、ipykernel 和课件制作依赖。

默认加载随课权重，实际生成如下：

```text
我喜欢喝 → 茶 → <eos>       显示：我喜欢喝茶
你喜欢喝 → 牛奶 → <eos>     显示：你喜欢喝牛奶
```

从随机参数重新训练，再使用自己训练的权重：

```bash
python class5/code/train.py
python class5/code/infer.py \
    --checkpoint class5/outputs/trained.pt \
    --text 我喜欢喝
```

默认 300 次 SGD 更新，学习率 0.2；运行记录中损失约从 1.8474 降到 0.001887。模型有 2743 个参数。Notebook 顺序执行还会验证参数和梯度形状、因果性及保存加载的一致性。

## 模型与数据

- 结构：Token Embedding + 可学习 Position Embedding → 一个 Pre-Norm 因果 Block → 最终 LayerNorm → LM Head。
- 配置：D=16、2 个头、FFN 宽度 32、ReLU、最大上下文 16 个 token；输出词表 7 项。
- 词表：`我、你、喜欢、喝、茶、牛奶、<eos>`；最长匹配编码，ID 与随课权重配套。
- 训练句：`我喜欢喝茶<eos>`、`你喜欢喝牛奶<eos>`；等长样本构成 batch=2。
- 生成：贪心选择，遇到 EOS 或长度上限停止。每步重算完整前缀。

两句训练数据用于展示可学习参数和完整程序流程；生成结果反映对课堂样本的学习。第二课的 BPE 与 RoPE 不在本课重新实现。

## 源码

| 文件 | 职责 |
|---|---|
| [basics.py](code/basics.py) | 第一段PyTorch程序、列表字典、循环函数、类、dim、reshape、广播与矩阵运算 |
| [model.py](code/model.py) | 编码、Block、模型、生成、保存与加载 |
| [examples.py](code/examples.py) | 对应第四课的 FFN 与标量梯度 |
| [train.py](code/train.py) | 完整训练循环 |
| [infer.py](code/infer.py) | 命令行推理入口 |

## 重建与检查

制作课件需同时保留前几课的原生绘图工具和字体配置。

```bash
conda activate newbie
python class5/tools/build_materials.py
python class5/tools/check_experiments.py
python class5/tools/check_materials.py
```

完整构建会实际训练、重建并执行 Notebook，再生成可编辑 PPT、矢量文字 PDF 和预览。只调整排版时使用 `--slides-only` 保留已执行 Notebook。制作过程文件保存在忽略版本控制的 `outputs/`。
