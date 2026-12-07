"""同一 Transformer 从文本到 logits 的真实运行过程。"""
from layout import *


def draw(c,item,r):
    k=item["kind"]
    if k=="opening":
        node(c,.85,2.30,3.05,"文本 → ID","我 / 喜欢 / 喝 → [0,2,3]")
        arrow(c,4.06,2.77,4.48,2.77)
        node(c,4.68,2.30,3.50,"Embedding + 位置","[1,3] → [1,3,16]")
        arrow(c,8.34,2.77,8.76,2.77)
        node(c,8.96,2.30,3.55,"因果 Transformer Block","Norm · Attention · FFN")
        arrow(c,10.72,3.43,10.72,3.98)
        node(c,8.96,4.16,3.55,"最终 Norm → LM Head","[1,3,16] → [1,3,7]")
        arrow(c,8.75,4.63,8.33,4.63)
        node(c,4.68,4.16,3.50,"最后位置 → Softmax","7 个 token 的概率")
        arrow(c,4.48,4.63,4.06,4.63)
        node(c,.85,4.16,3.05,"选择并追加 ID","茶 → [0,2,3,4]",MINT,TEAL)
        c.path([(2.38,4.16),(2.38,3.73),(.50,3.73),(.50,1.99),(6.43,1.99),(6.43,2.30)],
               color=ORANGE,width=2.2,head=.12)
        text(c,.85,3.42,1.50,"追加后重新查表",13,ORANGE,True)
        text(c,.9,5.65,11.5,"随课权重的实际输出：我喜欢喝 → 茶 → <eos>；你喜欢喝 → 牛奶 → <eos>。",21,TEAL,True)
        text(c,.9,6.25,11.4,"模型仅 2743 个参数，可在 CPU 上完成训练和生成。",20)
    elif k=="objects":
        table(c,["对象","程序表示","本课的具体例子","何时变化"],[
            ["输入数据","inputs / targets","整数 ID，[2,4]","更换文本或样本时"],
            ["模型参数","model.parameters()","Embedding、各层权重与偏置","optimizer.step() 时"],
            ["中间结果","x / h / logits","向量 [2,4,16]、分数 [2,4,7]","每次前向重新计算"],
            ["损失与梯度","loss / parameter.grad","loss 是标量；\n梯度与参数同形","前向计算损失；\n反向计算梯度"],
        ],widths=[.14,.24,.33,.29],row_h=.73,size=18.5)
        text(c,.9,5.82,11.5,"课堂词表：0 我 / 1 你 / 2 喜欢 / 3 喝 / 4 茶 / 5 牛奶 / 6 <eos>",18,TEAL)
        text(c,.9,6.35,11.5,"model.py 定义模型；train.py 更新参数；infer.py 加载参数并生成文本。",18)
    elif k=="embedding":
        table(c,["对象","形状","具体含义"],[
            ["token_embedding.weight","[7,16]","7 个 token，每个对应 16 个可学习的数"],
            ["position_embedding.weight","[16,16]","最多 16 个位置，每个对应 16 个数"],
        ],y=2.10,widths=[.37,.15,.48],row_h=.60,size=19)
        code(c,["positions = torch.arange(ids.shape[1])", "token_vectors = model.token_embedding(ids)",
                "position_vectors = model.position_embedding(positions)","x = token_vectors + position_vectors"],
             x=.95,y=4.13,w=11.4,size=20,line_h=.41)
        text(c,.9,6.07,11.5,"[2,4,16] + [4,16] → [2,4,16]：两条样本使用相同的位置编号 0、1、2、3。",20,TEAL)
    elif k=="model":
        label(c,.85,2.08,7.4,"TinyTransformer.__init__ 中的子层")
        code(c,["self.token_embedding = nn.Embedding(7, 16)","self.position_embedding = nn.Embedding(16, 16)",
                "self.block = Block(16, 2, 32)","self.norm = nn.LayerNorm(16)","self.lm_head = nn.Linear(16, 7)"],
             x=.95,y=2.75,w=7.60,size=17.5,line_h=.44)
        table(c,["模块","参数量"],[
            ["两个 Embedding","368"],["一个 Block","2224"],["最终 Norm","32"],["LM Head","119"],
        ],x=9.0,y=2.65,w=3.5,widths=[.69,.31],row_h=.52,size=18)
        code(c,["for name, p in model.named_parameters():","    print(name, p.shape, p.numel())"],
             x=.95,y=5.70,w=7.60,size=18,line_h=.36)
        text(c,9.1,5.82,3.3,"合计 2743",24,TEAL,True)
    elif k=="forward":
        code(c,["def forward(self, ids):","    positions = torch.arange(ids.shape[1], device=ids.device)",
                "    x = self.token_embedding(ids) + self.position_embedding(positions)",
                "    x = self.block(x)","    return self.lm_head(self.norm(x))"],
             x=.95,y=2.25,w=11.4,size=18,line_h=.43)
        table(c,["计算位置","输入形状","输出形状"],[
            ["查表并加入位置","IDs [2,4]","[2,4,16]"],
            ["Block → 最终 Norm","[2,4,16]","[2,4,16]"],
            ["LM Head","[2,4,16]","logits [2,4,7]"],
        ],y=4.87,row_h=.46,widths=[.4,.3,.3],size=18)
    elif k=="block":
        label(c,.85,2.1,7.0,"Block.forward 的核心计算")
        code(c,["u = self.norm1(x)","context, _ = self.attention(","    u, u, u, attn_mask=mask,",
                "    need_weights=False,", ")", "h = x + context", "return h + self.ffn(self.norm2(h))"],
             x=.95,y=2.75,w=7.0,size=19,line_h=.40)
        box(c,8.6,2.60,3.9,1.72,"Attention 内部","分别投影出 Q/K/V；\n2 个头，每个头 8 维。")
        box(c,8.6,4.53,3.9,1.78,"FFN 内部","Linear(16,32) → ReLU\n→ Linear(32,16)",MINT,TEAL)
        text(c,.9,6.18,7.2,"x、context、h 和输出都为 [B,T,16]。",20)
    elif k=="mask":
        label(c,.85,2.1,5.3,"4 个位置：行是 query，列是 key")
        table(c,["query / key","0","1","2","3"],[
            ["0","可读","禁止","禁止","禁止"],
            ["1","可读","可读","禁止","禁止"],
            ["2","可读","可读","可读","禁止"],
            ["3","可读","可读","可读","可读"],
        ],x=.85,y=2.7,w=5.8,widths=[.32,.17,.17,.17,.17],row_h=.48,size=17)
        code(c,["mask = torch.triu(","    torch.ones(","        4, 4, dtype=torch.bool", "    ),", "    diagonal=1,", ")"],
             x=7.25,y=2.8,w=5.0,size=19,line_h=.37)
        text(c,7.15,5.33,5.1,"True 位于严格上三角，表示禁止读取未来位置。",21,TEAL)
        text(c,.9,6.15,11.5,"实测：把最后一个输入从“茶”换成“牛奶”，前三个位置的 logits 保持不变。",20)
    elif k=="inference":
        code(c,["logits = trained(ids)","last = logits[:, -1, :]",
                "probs = last.softmax(dim=-1)","next_id = probs.argmax(dim=-1)"],
             x=.95,y=2.3,w=6.35,size=20,line_h=.42)
        text(c,.95,4.39,6.1,"输入：[0,2,3] → 我 / 喜欢 / 喝\nlogits：[1,3,7]\nlast、probs：[1,7]",21)
        text(c,.95,5.95,6.1,"贪心选择 ID=4，对应 token“茶”。",21,TEAL,True)
        rows=[[word,f"{z:.3f}",f"{p:.4f}"] for word,z,p in zip(r["vocab"],r["trained_logits"],r["trained_probabilities"])]
        table(c,["token","logit","概率"],rows,x=7.8,y=2.18,w=4.6,widths=[.40,.30,.30],row_h=.48,size=19)
    elif k=="generation":
        table(c,["步骤","本次输入","本次输出形状","追加的 token"],[
            ["1","我 / 喜欢 / 喝","[1,3,7]","茶：p=0.9957"],
            ["2","我 / 喜欢 / 喝 / 茶","[1,4,7]","<eos>：p=0.9987"],
        ],y=2.15,widths=[.09,.40,.20,.31],row_h=.66,size=19)
        code(c,["logits = model(ids)","next_id = logits[:, -1, :].argmax(-1, keepdim=True)",
                "ids = torch.cat([ids, next_id], dim=1)","if next_id.item() == EOS_ID:","    break"],
             x=.95,y=4.30,w=11.3,size=20,line_h=.38)
        text(c,.9,6.38,11.5,"keepdim=True 保留 [B,1]；cat(dim=1) 把新 ID 追加到序列轴。",19)
    else:return False
    return True
