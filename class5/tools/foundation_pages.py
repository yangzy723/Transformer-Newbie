"""从 Python 的阅读规则进入 PyTorch；每页都有具体语句与结果。"""
from layout import *


def draw(c, item, r):
    k=item["kind"]
    if k=="pytorch_what":
        table(c,["层级","它是什么","本课怎样使用"],[
            ["Python","编程语言：变量、函数、类和流程控制","用 Python 文件描述数据与计算步骤"],
            ["PyTorch","深度学习框架；在 Python 中 import torch","提供 Tensor、层、求导和优化器"],
            ["Transformer","架构：组合注意力、FFN 与 Norm","用 nn.Module 组织成可运行的模型"],
            ["模型参数","训练得到的具体数值","保存为 .pt 文件，加载后用于推理"],
        ],y=2.12,widths=[.18,.43,.39],row_h=.73,size=19)
        text(c,.9,6.12,11.5,"写程序需要语言，计算与训练使用框架，模型结构决定这些运算怎样组合。",20,TEAL)
    elif k=="pytorch_tools":
        table(c,["工具","负责的工作","课堂代码"],[
            ["torch.Tensor","保存向量、矩阵与批量数据；执行数值运算","x = torch.tensor(...)"],
            ["torch.nn","提供层，并管理模型中的子层与参数","layer = nn.Linear(2, 4)"],
            ["Autograd","根据前向计算关系，自动计算梯度","loss.backward()"],
            ["torch.optim","根据梯度更新已登记的参数","optimizer.step()"],
        ],y=2.12,widths=[.20,.44,.36],row_h=.73,size=19)
        code(c,["import torch","from torch import nn"],x=.95,y=5.89,w=5.05,size=20,line_h=.35)
        text(c,6.75,5.88,5.6,"nn 是导入后的简称：\nnn.Linear 就是 torch.nn.Linear。",20)
    elif k=="first_program":
        label(c,.85,2.08,11.5,"终端：安装依赖，或启动一个 Python 文件")
        code(c,["python -m pip install -r class5/requirements.txt",
                "python class5/code/basics.py"],x=.95,y=2.65,w=11.35,size=19,line_h=.37)
        label(c,.85,3.65,6.0,"Python 文件或 Notebook 单元")
        code(c,["import torch","x = torch.tensor([[1., 2.], [3., 4.]])",
                "print(x + 1)"],x=.95,y=4.22,w=6.8,size=19,line_h=.40)
        output(c,["tensor([[2., 3.],","        [4., 5.]])"],x=8.4,y=4.62,w=3.9,size=20,line_h=.40)
        text(c,.9,6.18,11.5,"Notebook 中选择安装了 torch 的 Python 解释器，按从上到下的顺序运行单元。",19)
    elif k=="syntax":
        code(c,["layer = nn.Linear(","    in_features=2, out_features=4, bias=False",
                ")"],x=.95,y=2.15,w=11.35,size=22,line_h=.38)
        table(c,["写法","含义","同类例子"],[
            ["layer = ...","把创建的对象绑定到名字 layer","loss = loss_fn(logits, targets)"],
            ["nn.Linear(...)","找到 Linear，并调用它创建一层","torch.tensor(...) 创建张量"],
            ["bias=False","False 为布尔值，表示关闭偏置","lr=0.2 指定学习率"],
            ["layer.weight / layer(x)","前者取属性，后者执行计算","x.shape 是属性；x.numel() 是方法"],
        ],y=3.64,widths=[.26,.36,.38],row_h=.63,size=17.5)
    elif k=="collections":
        label(c,.85,2.1,6.8,"列表保存顺序；字典建立查找关系")
        code(c,['tokens = ["我", "喜欢", "喝"]',
                'token_to_id = {"我": 0, "喜欢": 2, "喝": 3}',
                'first_token = tokens[0]',
                'first_id = token_to_id[first_token]'],x=.95,y=2.75,w=7.0,size=20,line_h=.44)
        box(c,8.65,2.62,3.75,2.40,"具体结果",
            'tokens[0] → "我"\nfirst_id → 0\nlen(tokens) → 3',MINT,TEAL)
        table(c,["写法","作用","本课用途"],[
            ["tokens[:2]","取前两项，右边界不包含在内","构造序列片段"],
            ["ids.append(3)","把一个值追加到列表末尾","收集每个 token 对应的 ID"],
        ],y=5.30,widths=[.24,.38,.38],row_h=.46,size=18)
    elif k=="control_flow":
        code(c,['tokens = ["我", "喜欢", "喝", "<eos>"]',"ids = []",
                "for token in tokens:",'    if token == "<eos>":',"        break",
                "    ids.append(token_to_id[token])","print(ids)"],
             x=.95,y=2.23,w=7.25,size=20,line_h=.43)
        box(c,8.75,2.11,3.65,2.52,"执行到哪一步",
            "依次处理：我、喜欢、喝。\n遇到 <eos> 时退出循环。\n结果：[0,2,3]",MINT,TEAL)
        text(c,8.8,5.05,3.6,"= 是赋值；== 是比较。\n缩进的语句属于上方代码块。",19)
        text(c,.9,6.18,11.5,"range(3) 依次给出 0、1、2；训练循环用它控制更新次数。",20)
    elif k=="functions":
        code(c,["def tokens_to_ids(tokens, token_to_id):","    ids = []",
                "    for token in tokens:","        ids.append(token_to_id[token])",
                "    return ids","", "result = tokens_to_ids(tokens, token_to_id)"],
             x=.95,y=2.25,w=7.25,size=19,line_h=.43)
        box(c,8.75,2.12,3.65,2.55,"这次调用的输入与输出",
            "输入：token 列表、ID 字典。\n处理：逐个查找并收集。\n返回：[0,2,3]",MINT,TEAL)
        text(c,8.8,5.13,3.6,"def 定义函数；\n括号调用函数；\nreturn 返回计算结果。",19)
        text(c,.9,6.20,7.4,"result 接收返回值；ids 是函数内创建的局部变量。",19)
    elif k=="returns":
        code(c,["def value_and_length(values):","    total = sum(values)",
                "    count = len(values)","    return total, count","",
                "total, count = value_and_length([0, 2, 3])"],
             x=.95,y=2.22,w=8.0,size=19,line_h=.40)
        text(c,9.6,2.72,2.7,"返回一个元组：\n(5, 3)",21,TEAL,True)
        text(c,9.6,4.02,2.7,"解包后：\ntotal=5\ncount=3",20)
        code(c,["context, _ = self.attention(...)"],x=.95,y=5.38,w=7.2,size=21)
        text(c,.9,6.18,11.5,"_ 也是一个变量名；通常表示接收了这个返回项，但后续不使用它。",20)
    elif k=="python_class":
        code(c,["class Scaler:","    def __init__(self, factor):",
                "        self.factor = factor","", "    def apply(self, value):",
                "        return value * self.factor"],
             x=.95,y=2.24,w=6.5,size=20,line_h=.42)
        code(c,["a = Scaler(2)","b = Scaler(3)","a.apply(4)  # 8","b.apply(4)  # 12"],
             x=8.1,y=2.55,w=4.1,size=21,line_h=.43)
        text(c,.9,5.40,11.5,"a、b 是两个实例，各自保存 factor。调用 a.apply(4) 时，self 指向 a。",21)
        text(c,.9,6.19,11.5,"神经网络使用 nn.Module 组织层和参数；self 仍然指向当前实例。",20,TEAL)
    elif k=="device":
        code(c,["x = torch.tensor([[1., 2.], [3., 4.]])",
                'x = x.to("cpu")',"total = x.sum()",
                "number = total.item()","values = x.tolist()"],
             x=.95,y=2.26,w=7.1,size=20,line_h=.43)
        table(c,["表达式","本例结果"],[
            ["x.shape","[2,2]"],["x.dtype","torch.float32"],
            ["x.device","cpu"],["total.item()","10.0"],
        ],x=8.65,y=2.18,w=3.8,widths=[.53,.47],row_h=.52,size=18)
        text(c,.9,5.45,11.5,"item() 取出单元素张量中的一个 Python 数值；tolist() 得到 Python 列表。",20)
        text(c,.9,6.20,11.5,"本课统一使用 CPU；迁移设备时，模型参数与参与运算的输入应放在相容设备上。",19)
    elif k=="axes":
        code(c,["x = torch.tensor([[1, 2, 3], [4, 5, 6]])"],x=.95,y=2.2,w=11.3,size=22)
        table(c,["表达式","实际结果","含义"],[
            ["x.sum(dim=0)","[5,7,9]","跨行求和，得到每列之和"],
            ["x.sum(dim=1)","[6,15]","跨列求和，得到每行之和"],
            ["x.reshape(-1)","[1,2,3,4,5,6]","根据元素总数推算长度为 6"],
            ["x.reshape(3,2)","[[1,2],[3,4],[5,6]]","保留元素次序，组织成三行两列"],
        ],y=3.15,widths=[.29,.31,.40],row_h=.62,size=19)
        text(c,.9,6.35,11.5,"dim=-1 指最后一轴；索引 -1 取最后一项；reshape 中的 -1 表示自动推算。",19,TEAL)
    elif k=="broadcast":
        code(c,["x = torch.tensor([[1., 2.], [3., 4.]])",
                "offset = torch.tensor([10., 20.])","y = x + offset"],
             x=.95,y=2.22,w=7.1,size=20,line_h=.43)
        output(c,["[[11., 22.],"," [13., 24.]]"],x=8.65,y=2.72,w=3.65,size=23,line_h=.43)
        text(c,.9,4.12,11.5,"第一行：[1,2] + [10,20]；第二行：[3,4] + [10,20]。",22)
        table(c,["对象","对齐后的形状","相加结果"],[
            ["本页示例","[2,2] + [1,2]","[2,2]"],
            ["内容向量 + 位置向量","[2,4,16] + [1,4,16]","[2,4,16]"],
        ],y=4.89,widths=[.32,.39,.29],row_h=.53,size=19)
    else:
        return False
    return True
