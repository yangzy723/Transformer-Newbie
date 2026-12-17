# 模型练习

使用仓库根目录的 [environment.yml](../environment.yml)，环境统一命名为 `newbie`。从仓库根目录运行：

```bash
conda activate newbie
python models/LinearRegression.py
```

| 文件 | 任务 | 数据 | 保存文件 |
|---|---|---|---|
| [LinearRegression.py](LinearRegression.py) | 学习 `y = 3x + 2` | 随机生成 | 不保存 |
| [MLP.py](MLP.py) | 全连接网络识别手写数字 | MNIST | `models/outputs/mnist_mlp.pt` |
| [CNN.py](CNN.py) | 卷积网络识别手写数字 | MNIST | `models/outputs/mnist_cnn.pt` |
| [ResNet.py](ResNet.py) | 残差卷积网络识别手写数字 | MNIST | `models/outputs/mnist_resnet.pt` |
| [Attention.py](Attention.py) | 根据查询 key 找回对应 value | 随机生成 | `models/outputs/attention_model.pt` |
| [Transformer.py](Transformer.py) | 字符级 GPT 训练与生成 | Tiny Shakespeare | `models/outputs/mini_gpt.pt`、`generated.txt` |

MNIST 和 Shakespeare 首次运行需要网络，数据统一下载到 `models/data/`。输出统一保存到 `models/outputs/`，路径相对脚本位置确定，不受终端当前目录影响。下载数据和训练权重均不提交到 Git。

脚本优先使用可用的 CUDA，否则使用 CPU。这里保留独立、从上到下执行的训练程序；直接运行或导入脚本都会启动训练。CNN / ResNet / GPT 的完整训练比课堂小模型耗时更长，建议先运行第五课的端到端演示。

```bash
python models/MLP.py
python models/CNN.py
python models/ResNet.py
python models/Attention.py
python models/Transformer.py
```
