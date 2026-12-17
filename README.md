# Transformer Newbie

面向会一点 Python、尚未系统学习深度学习的同学。五节课依次讲解 Transformer 的数据流、输入表示、注意力、FFN 与生成，以及 PyTorch 实现；每课包含 PPT、Notebook、代码与教案。

## 创建统一的 Conda 环境

在仓库根目录执行：

```bash
conda env create -f environment.yml
conda activate newbie
python -m ipykernel install --user --name newbie --display-name "Python (newbie)"
python tools/check_repository.py
```

环境名为 `newbie`，使用 Python 3.13。所有课程共用这个环境；不再创建 `.venv`，也不往 `base` 安装课程依赖。Conda 管理 Python，全部 Python 包集中列在 [environment.yml](environment.yml) 的 `pip` 部分，由该环境内的 pip 安装。

| 用途 | 依赖 |
|---|---|
| 张量、模型与训练 | PyTorch 2.14.1、TorchVision 0.29.1、NumPy |
| 真实 BPE 分词 | Tokenizers 0.22.2 |
| Notebook 编辑与执行 | JupyterLab、ipykernel、nbformat、nbclient |
| PPT、PDF、图表与检查 | python-pptx、Matplotlib、Pillow、fonttools、PyYAML |

这些依赖均由环境文件安装，包括各课 `requirements*.txt` 中列出的包。PyTorch 与 TorchVision 使用[官方配套版本](https://pytorch.org/get-started/previous-versions/)，默认配置不固定 CUDA 后缀，适用于本机 Mac 的 CPU 课程实验。Linux NVIDIA 机器需要特定 CUDA 构建时，请在 `newbie` 内按官方安装页替换同版本的 PyTorch / TorchVision；是否启用 GPU 以 `torch.cuda.is_available()` 为准。

仓库更新依赖后，在根目录执行：

```bash
conda env update -n newbie -f environment.yml
conda activate newbie
python -m pip check
```

## 运行 Notebook

VS Code 会建议安装 Microsoft 的 Python、Pylance 和 Jupyter 扩展。打开整个仓库文件夹，再打开任意一课的 `demo.ipynb`，在右上角选择内核 **Python (newbie)**，从第一个代码单元开始顺序运行。重启内核后需要重新执行导入单元。

也可以在激活环境后启动浏览器界面：

```bash
python -m jupyterlab class5/demo.ipynb
```

Notebook 内可用以下语句核对解释器，路径应包含 Conda 的 `envs/newbie`：

```python
import sys
print(sys.executable)
```

## 课程材料

| 课程 | 内容 | 入口 |
|---|---|---|
| 第一课 | token、向量、注意力加权与下一 token 预测 | [材料与运行说明](class1/README.md) |
| 第二课 | BPE、Embedding、梯度与位置编码 | [材料与运行说明](class2/README.md) |
| 第三课 | Q/K/V、点积、因果遮罩与多头注意力 | [材料与运行说明](class3/README.md) |
| 第四课 | Norm、FFN、激活函数、LM Head 与采样 | [材料与运行说明](class4/README.md) |
| 第五课 | Python / PyTorch、完整前向、训练与生成 | [材料与运行说明](class5/README.md) |
| 模型练习 | 线性回归、MLP、CNN、ResNet、Attention、GPT | [运行说明](models/README.md) |

第一至第五课的课堂实验在 CPU 上运行，不需要下载大模型。`models/` 中的 MNIST 与 Shakespeare 练习首次运行需要下载数据。

第五课可直接完成一次训练和推理：

```bash
python class5/code/basics.py
python class5/code/infer.py --text 我喜欢喝
python class5/code/train.py
python class5/code/infer.py --checkpoint class5/outputs/trained.pt --text 我喜欢喝
```

## 一致性检查与课件制作

```bash
python tools/check_repository.py
python class1/optional/check_demo.py
python class2/tools/check_experiments.py
python class3/tools/check_experiments.py
python class4/tools/check_experiments.py
python class5/tools/check_experiments.py
```

`check_repository.py` 检查依赖、Python 语法、Notebook 结构与内核、文档中的本地链接及环境说明。各课的 `check_experiments.py` 检查计算结果；`check_materials.py` 检查已有课件与代码对应关系。

制作课件的 Python 包已经包含在 `newbie` 中。生成中文 PPT / PDF 还需要系统字体：Office 自带的等线，或 Linux 的 Noto Sans CJK；也可设置 `CLASS2_FONT_REGULAR`、`CLASS2_FONT_BOLD`、`CLASS2_FONT_FAMILY` 指定字体。这些是系统字体文件，不是 pip 包。

```bash
python class5/tools/build_materials.py --slides-only
python class5/tools/check_materials.py
```

`--slides-only` 保留 Notebook。完整构建会按源码模板重新生成 Notebook；修改课堂代码时，应同时修改对应的生成模板。训练输出、下载数据和本地环境目录已由 `.gitignore` 排除，随课权重仍保留在版本控制中。
