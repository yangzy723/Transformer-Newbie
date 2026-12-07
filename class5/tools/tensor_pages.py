"""张量到 nn.Module：明确的数值、形状与可执行语句。"""
from layout import *


def draw(c,item,r):
    k=item["kind"]
    if k=="tensor":
        table(c,["对象","具体例子","shape","含义"],[
            ["标量","0.5","[]","一个数"],
            ["向量","[1, -2]","[2]","一个位置的两个分量"],
            ["矩阵","[[1,-2], [0.5,0.2]]","[2,2]","两行，每行两个分量"],
            ["批量序列","两条序列，每条四个向量","[2,4,16]","B=2，T=4，D=16"],
        ],widths=[.13,.35,.15,.37],row_h=.65,size=19)
        code(c,["x = torch.tensor([[1.0, -2.0], [0.5, 0.2]])","print(x.shape)"],x=.95,y=5.70,w=8.0,size=19)
        text(c,9.6,5.80,2.5,"[2, 2]",25,TEAL,True)
    elif k=="dtype":
        label(c,.8,2.15,5.7,"ID：查表地址")
        code(c,["ids = torch.tensor(","    [[0, 2, 3]],","    dtype=torch.long,",
                ")"],x=.95,y=2.75,w=5.3,size=20)
        label(c,7.0,2.15,5.5,"向量：参与连续数值运算",TEAL)
        code(c,["x = torch.tensor(","    [[1.0, -2.0]],","    dtype=torch.float32,",
                ")"],x=7.10,y=2.75,w=5.15,size=20)
        table(c,["属性","ids","x"],[
            ["shape","[1,3]","[1,2]"],["dtype","torch.int64（long）","torch.float32"],
        ],y=4.65,row_h=.55,widths=[.2,.4,.4],size=19)
        text(c,.85,6.39,11.6,"ID 从 0 开始编号；ID=3 是查表地址，不是数值大小所代表的语义。",19)
    elif k=="index":
        label(c,.8,2.10,5.3,"训练输入 ids：[B,T] = [2,4]")
        table(c,["样本","位置0","位置1","位置2","位置3"],[
            ["第0条","0 我","2 喜欢","3 喝","4 茶"],
            ["第1条","1 你","2 喜欢","3 喝","5 牛奶"],
        ],y=2.70,widths=[.16,.21,.21,.21,.21],row_h=.62,size=20)
        code(c,["ids[0]","ids[:, -1]","hidden[:, -1, :]"],x=.95,y=4.88,w=5.0,size=21,line_h=.48)
        text(c,6.6,4.88,5.7,"[0,2,3,4]      shape [4]",21)
        text(c,6.6,5.36,5.7,"[4,5]                shape [2]",21)
        text(c,6.6,5.84,5.7,"每条最后位置的向量：[2,16]",21,TEAL)
    elif k=="multiply":
        code(c,["A = [[1,2], [3,4]]    B = [[5,6], [7,8]]"],x=1.0,y=2.17,w=11.1,size=23)
        label(c,.85,3.05,5.5,"矩阵乘法：A @ B")
        label(c,7.1,3.05,5.2,"逐元素乘法：A * B",TEAL)
        code(c,["[[19, 22],"," [43, 50]]"],x=1.1,y=3.75,w=4.8,size=25,line_h=.52)
        code(c,["[[ 5, 12],"," [21, 32]]"],x=7.35,y=3.75,w=4.6,size=25,line_h=.52)
        text(c,.9,5.32,5.45,"左上角：1×5 + 2×7 = 19",21)
        text(c,7.1,5.32,5.2,"左上角：1×5 = 5",21)
        text(c,.9,6.12,11.6,"Attention 的 QK 匹配用矩阵乘法；SwiGLU 的两路特征用逐元素乘法。",20)
    elif k=="transpose":
        text(c,.85,2.10,11.6,"以一组单头 Q/K 为例：2 条样本，每条 4 个位置，每个匹配向量 8 维。",21)
        node(c,.9,3.0,3.0,"Q","[2,4,8]")
        text(c,4.12,3.22,.5,"@",29,BLUE,True)
        node(c,4.85,3.0,3.3,"K 转置","[2,8,4]",MINT,TEAL)
        arrow(c,8.42,3.47,9.08,3.47)
        node(c,9.40,3.0,3.0,"匹配分数","[2,4,4]")
        code(c,["scores = q @ k.transpose(-2, -1)"],x=1.0,y=4.63,w=11.2,size=23)
        table(c,["轴","是否改变","结果中的含义"],[
            ["batch 轴 2","保留，各样本独立计算","仍为 2 条样本"],
            ["特征轴 8","点积时求和消去","每个 query 与每个 key 一个分数"],
        ],y=5.31,row_h=.48,widths=[.2,.35,.45],size=18)
    elif k=="parameter":
        code(c,["class Example(nn.Module):","    def __init__(self):","        super().__init__()",
                "        self.w = nn.Parameter(","            torch.tensor([[1.0], [2.0]])", "        )",
                "        self.ordinary = torch.tensor([9.0])"],x=.95,y=2.27,w=7.15,size=18,line_h=.37)
        box(c,8.65,2.13,3.8,2.45,"自动登记的参数","w：shape [2,1]\nrequires_grad=True\ngrad 初始为 None",MINT,TEAL)
        code(c,["list(example.named_parameters())","# contains w, not ordinary"],x=.95,y=5.41,w=7.15,size=18)
        text(c,8.7,5.20,3.7,"model.parameters() 提供\n交给优化器的参数。",20)
    elif k=="linear":
        equation(c,r"y=xW^{\mathsf{T}}+b,\quad x:[1,2],\ W:[4,2],\ y:[1,4]",.8,2.05,11.7,.70,28)
        code(c,["layer = nn.Linear(2, 4, bias=False)","with torch.no_grad():",
                "    layer.weight.copy_(W1.T)","y = layer(U)"],x=.95,y=3.25,w=6.8,size=19,line_h=.39)
        box(c,8.5,3.12,3.95,2.25,"沿用第四课的 W1","数学 W1：[2,4]\nPyTorch weight：[4,2]\nbias=False：没有偏置",MINT,TEAL)
        code(c,["U = [[1., -2.]]", "y = [[1., -1., -2., 2.]]"],x=.95,y=5.42,w=7.1,size=21,line_h=.40)
        text(c,8.55,5.55,3.75,"with no_grad()：\n赋值过程不记录求导。",19)
    elif k=="ffn":
        node(c,.85,2.50,2.30,"输入 U","[1,-2]")
        arrow(c,3.30,2.97,3.73,2.97)
        node(c,3.93,2.50,2.50,"Linear(2,4)","[1,-1,-2,2]")
        arrow(c,6.58,2.97,7.01,2.97)
        node(c,7.21,2.50,2.10,"ReLU","[1,0,0,2]",MINT,TEAL)
        arrow(c,9.46,2.97,9.89,2.97)
        node(c,10.09,2.50,2.45,"Linear(4,2)","[1,2]")
        code(c,["a = ffn.up(U)","h = ffn.activation(a)","y = ffn.down(h)"],x=1.0,y=4.45,w=6.0,size=23,line_h=.46)
        text(c,7.8,4.40,4.6,"两个 Linear 的参数已经设置为第四课的 W1、W2；偏置均关闭。",21)
        text(c,7.8,5.75,4.6,"相同输入与权重，\n输出仍为 [1,2]。",21,TEAL,True)
    elif k=="module":
        code(c,["class TinyFFN(nn.Module):","    def __init__(self):","        super().__init__()",
                "        self.up = nn.Linear(2, 4, bias=False)","        self.activation = nn.ReLU()",
                "        self.down = nn.Linear(4, 2, bias=False)","", "    def forward(self, x):",
                "        a = self.up(x)","        h = self.activation(a)","        return self.down(h)"],
             x=.95,y=2.2,w=7.50,size=17.5,line_h=.35)
        label(c,9.0,2.25,3.3,"创建模型")
        text(c,9.0,2.80,3.3,"ffn = TinyFFN()\n创建并登记子层；\n参数随实例保留。",20)
        label(c,9.0,4.05,3.3,"执行前向",TEAL)
        text(c,9.0,4.60,3.3,"y = ffn(U)\n按 forward 的顺序计算。",20)
        text(c,9.0,5.91,3.3,"参数由优化器更新。",19)
    else:return False
    return True
