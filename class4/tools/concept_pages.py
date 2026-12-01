"""模型数据流、设计动机与非线性行为的页面。"""
from layout import *


def draw(c, item, r):
    k=item['kind']
    if k=='opening':
        label(c,.90,2.03,11.45,'课堂序列：我／喜欢／喝    B=1，T=3；D 为模型宽度，V 为词表大小。',size=20)
        stages=[(.90,2.78,'Tokenizer','文本 → ID 序列'),(4.00,2.78,'Embedding','查表 [B,T,D]'),
                (7.10,2.78,'Blocks × N','更新 [B,T,D]'),(10.20,2.78,'最终 Norm','归一化各位置'),
                (10.20,4.64,'最后位置 g','提取 [B,D]'),(7.10,4.64,'LM Head','分数 [B,V]'),
                (4.00,4.64,'Softmax','概率 [B,V]'),(.90,4.64,'解码选择','新 token ID')]
        for x,y,title,detail in stages:
            node(c,x,y,2.20,.90,title,detail,fill=SAND if y>4 else PALE,
                 color=ORANGE if y>4 else BLUE,size=23 if title!='最终 Norm' else 21)
        for a,b in [(3.28,3.82),(6.38,6.92),(9.48,10.02)]:arrow(c,a,3.23,b,3.23)
        arrow(c,11.30,3.86,11.30,4.46)
        for a,b in [(10.02,9.48),(6.92,6.38),(3.82,3.28)]:arrow(c,a,5.09,b,5.09,ORANGE)
        text(c,6.15,3.96,4.35,.35,'RoPE 在各 Block 内作用于 Q/K。',18,TEAL)
        c.path([(2.00,4.46),(2.00,4.10),(5.10,4.10),(5.10,3.86)],color=ORANGE,width=2.3)
        text(c,2.45,3.71,2.30,.30,'追加到 ID 序列',16,ORANGE)
        note(c,.95,6.05,11.30,'选择出的 ID 追加到输入序列，下一轮查表并使用扩展后的上下文重新计算。',20)
    elif k=='norm_purpose':
        rows=r['norm_scale']
        rowtable(c,.90,2.18,7.15,['子层输入','LayerNorm 后（γ=1，β=0）'],[
            [vec(n['input'],0),vec(n['output'],4)] for n in rows
        ],[.40,.60],size=21,row_h=.68)
        card(c,8.65,2.18,3.70,2.20,'归一化的作用','减去均值，除以标准差，\n控制进入子层的数值尺度。\n\n缩放 γ 与偏移 β 可学习。',fill=MINT,color=TEAL,body_size=19)
        label(c,.92,4.40,11.40,'分数尺度对 Softmax 的影响（独立对照）',size=21)
        rowtable(c,.90,4.96,7.15,['分数','Softmax 概率'],[
            ['[1,2]',vec([1/(1+math.e),math.e/(1+math.e)],4)],
            ['[10,20]',vec([1/(1+math.exp(10)),1/(1+math.exp(-10))],5)]
        ],[.40,.60],size=21,row_h=.57)
        para(c,8.68,4.96,3.62,'分数整体放大，概率分布更集中。\n\nPre-Norm 在子层计算前归一化，原表示仍沿残差路径保留。',19)
    elif k=='heads_purpose':
        m=r['multihead']
        label(c,.92,2.04,11.42,'同一个查询位置：“喝”。示例给定两头相同的 V，比较两组位置权重。',size=20)
        rowtable(c,.90,2.70,11.45,['来源位置','V 向量','头 1 权重','头 2 权重'],[
            [word,vec(v,0),f'{a:.1f}',f'{b:.1f}']
            for word,v,a,b in zip(['我','喜欢','喝'],m['values'],m['a1'],m['a2'])
        ],[.20,.28,.26,.26],size=24,row_h=.71)
        eq(c,r'z^{(1)}=0.7[1,0]+0.2[0,1]+0.1[1,1]=[0.8,0.3]',x=.95,y=5.53,w=11.25,h=.43,size=27)
        eq(c,r'z^{(2)}=0.1[1,0]+0.2[0,1]+0.7[1,1]=[0.8,0.9]',x=.95,y=6.13,w=11.25,h=.43,size=27)
    elif k=='heads':
        label(c,.92,2.04,11.40,'D=4，H=2，每头宽度 d_h=2；拼接在特征轴进行，位置数保持不变。',size=20)
        node(c,.90,2.95,2.28,.90,'头 1 输出','[0.8, 0.3]',size=22)
        node(c,.90,4.22,2.28,.90,'头 2 输出','[0.8, 0.9]',fill=MINT,color=TEAL,size=22)
        c.path([(3.35,3.40),(3.75,3.40),(3.75,3.98),(4.12,3.98)],color=BLUE,width=2.3)
        c.path([(3.35,4.67),(3.75,4.67),(3.75,3.98)],color=TEAL,width=2.3,arrow=False)
        node(c,4.30,3.46,3.48,1.04,'[0.8,0.3,0.8,0.9]','Concat：[4]',size=22)
        node(c,8.43,3.46,1.62,1.04,'× W_O','[4,4]',size=22)
        arrow(c,7.96,3.98,8.25,3.98)
        label(c,10.70,2.71,1.65,'W_O',size=20)
        table(c,10.40,3.22,1.95,r['multihead']['w_o'],cell_h=.45,size=20)
        eq(c,r'[0.8,0.3,0.8,0.9]W_O=[1.6,1.2,0.8,0.9]',x=.95,y=5.63,w=11.35,h=.55,size=29)
        note(c,.95,6.30,11.30,'每个头提供一组汇总特征，输出投影学习怎样组合这些特征，输出宽度仍为 D。',20)
    elif k=='ffn_purpose':
        rowtable(c,.90,2.26,11.45,['模块','计算范围','主要运算'],[
            ['Attention','读取多个可见位置','用位置权重汇总 V'],
            ['FFN','逐位置处理当前向量','投影、非线性激活、再投影'],
        ],[.20,.36,.44],size=23,row_h=.85)
        label(c,.94,4.73,11.30,'一个非线性特征变换的例子',size=22)
        eq(c,r'[a,b]\longmapsto[|a|,|b|],\qquad [1,-2]\longmapsto[1,2]',x=.96,y=5.23,w=11.25,h=.60,size=33)
        note(c,.95,6.25,11.25,'FFN 学习输入特征之间的组合；D 维输出作为残差更新，加回该位置原来的表示。',20)
    elif k=='affine':
        eq(c,r'f(u)=(uW_1+b_1)W_2+b_2',y=2.18,h=.58,size=34)
        eq(c,r'=u(W_1W_2)+(b_1W_2+b_2)=uW_*+b_*',y=3.03,h=.73,size=32)
        rowtable(c,.90,4.30,11.45,['计算形式','输入到输出的形状','可表达的函数'],[
            ['两层直接相接','D → d_ff → D','一次仿射映射 uW*+b*'],
            ['中间加入激活 φ','D → d_ff → D','可产生分段仿射或平滑非线性映射'],
        ],[.27,.28,.45],size=21,row_h=.73)
        note(c,.94,6.35,11.25,'W*=W₁W₂，b*=b₁W₂+b₂；合并后的输入与输出仍为 D 维。',18)
    elif k=='activation_effects':
        eq(c,r'\frac{\partial L}{\partial a_j}=\frac{\partial L}{\partial r_j}\,\phi^{\prime}(a_j),\qquad r_j=\phi(a_j)',y=2.01,h=.65,size=29)
        rowtable(c,.90,3.01,11.45,['激活函数','同一 FFN 的输出','局部导数 φ′(−1)','局部导数 φ′(1)'],[
            [a['name'],vec(a['output'],4),f"{a['slope_negative']:.4f}",f"{a['slope_positive']:.4f}"]
            for a in r['activation_effects']
        ],[.20,.32,.24,.24],size=22,row_h=.73)
        para(c,.95,5.95,11.25,'L 为损失。局部导数通过链式法则参与参数梯度的计算。\nReLU 在负区间导数为 0；GELU、SiLU 的斜率连续变化。',20)
    elif k=='closing':
        rowtable(c,.90,2.05,11.45,['模块','输入 → 输出','作用'],[
            ['Norm','每个位置 [D] → [D]','控制子层输入尺度'],
            ['多头 Attention','向量序列 → 上下文汇总','并行学习多组位置匹配'],
            ['FFN','D → d_ff → D','非线性特征变换'],
            ['LM Head','最后位置 [D] → 分数 [V]','为词表候选计算得分'],
            ['Softmax','分数 [V] → 概率 [V]','指数化并归一化'],
            ['解码选择','概率分布 → 一个 token ID','贪心或按筛选后的概率采样'],
        ],[.24,.39,.37],size=20,row_h=.54)
        from output_pages import hyperlink
        hyperlink(c,.95,5.95,6.4,'Attention Is All You Need：多头与 FFN','https://arxiv.org/html/1706.03762v7',16)
        hyperlink(c,7.6,5.95,4.65,'Pre-Norm：归一化与训练稳定性','https://proceedings.mlr.press/v119/xiong20b.html',16)
        note(c,.95,6.38,11.20,'下一课：将词表分数与真实目标对齐，计算交叉熵损失，并通过梯度更新参数。',16)
    else:
        return False
    return True
