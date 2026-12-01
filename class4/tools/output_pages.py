"""输出层、概率与解码：沿用同一组 logits。"""
import math
from layout import *

WORDS=['牛奶','茶','水']
PROB_COLORS=[ORANGE,'CC8B4A','F2D7B7']


def hyperlink(c,x,y,w,title,url,size=17.5):
    text(c,x,y,w,.4,title,size,BLUE,True)
    for paragraph in c.slide.shapes[-1].text_frame.paragraphs:
        for run in paragraph.runs:run.hyperlink.address=url


def bullets(c,x,y,w,items,size=21,gap=.14):
    for value in items:y=para(c,x,y,w,value,size)+gap
    return y


def probability_strip(c,x,y,w,probabilities,height=.50):
    offset=0
    for color,p in zip(PROB_COLORS,probabilities):
        c.rect(x+w*offset,y,w*p,height,color,False);offset+=p


def draw(c,item,r):
    kind=item['kind'];lm=r['lm_head'];s=r['sampling'];base=s['base_probabilities']
    if kind=='lm_head':
        for x,w,title,detail in [(.85,2.35,'全部 Block','更新每个位置'),(3.60,2.35,'最终 Norm','逐位置归一化'),(6.35,2.35,'最后位置 g','本例 [1,2]'),(9.10,3.25,'LM Head','D 维 → V 个分数')]:
            node(c,x,2.02,w,.88,title,detail,size=21)
        for a,b in [(3.2,3.6),(5.95,6.35),(8.7,9.1)]:arrow(c,a,2.46,b,2.46)
        label(c,.90,3.19,4.35,'W_LM [2,3]，偏置为 0',size=20)
        table(c,.90,3.81,4.35,lm['weights'],labels=['特征 0','特征 1'],columns=WORDS,cell_h=.59,size=24)
        eq(c,r'z=gW_{\mathrm{LM}}=[2,1,0]',x=.90,y=5.57,w=4.35,h=.55,size=29)
        rowtable(c,5.78,3.20,6.57,['候选 / ID','按矩阵列求和','logit'],[
            ['牛奶 / 0','1×0 + 2×1','2'],['茶 / 1','1×1 + 2×0','1'],['水 / 2','1×(-2) + 2×1','0']
        ],[.25,.55,.20],size=20,row_h=.64)
        para(c,5.80,5.90,6.50,'每一列对应词表中的一个 token。logit 是相对分数，可以为任意实数。',21)
    elif kind=='softmax':
        z=lm['logits'];shift=[v-max(z) for v in z];exps=[math.exp(v) for v in shift]
        eq(c,r'p_i=\frac{e^{z_i-\max(z)}}{\sum_j e^{z_j-\max(z)}}',x=.85,y=2.0,w=7.20,h=.75,size=30)
        rowtable(c,.85,3.0,7.30,['候选','logit','减最大值','指数','概率'],[
            [word,f'{v:g}',f'{a:g}',f'{e:.4f}',f'{p:.4f}'] for word,v,a,e,p in zip(WORDS,z,shift,exps,base)
        ],[.17,.13,.22,.23,.25],size=19.5,row_h=.67)
        label(c,8.70,2.52,3.65,'词表概率',ORANGE,20)
        bars(c,8.70,3.10,3.65,WORDS,base,color=ORANGE,row_h=.78)
        para(c,.90,5.72,11.45,f'指数之和约为 {sum(exps):.4f}，逐项相除后得到概率。减去相同常数保持 Softmax 结果，同时限制指数的最大值为 1。',20)
        text(c,.90,6.43,5.50,.35,'Attention：对可见输入位置归一化。',19,BLUE)
        text(c,6.70,6.43,5.65,.35,'输出层：对词表候选归一化。',19,ORANGE)
    elif kind=='selection':
        text(c,.92,2.12,11.40,.44,'贪心：argmax([2,1,0]) → ID 0「牛奶」',24,ORANGE,True)
        x,y,w=.95,3.75,11.25
        probability_strip(c,x,y,w,base,height=.68)
        offset=0
        for i,(word,p) in enumerate(zip(WORDS,base)):
            text(c,x+offset*w,y+.16,w*p,.38,word,23,WHITE if i<2 else INK,True,True);offset+=p
        marker=x+.8*w;arrow(c,marker,3.31,marker,3.69,ORANGE)
        text(c,7.0,2.78,5.35,.40,'随机数 r=0.8 → ID 1「茶」',22,ORANGE,True,True)
        ticks=[0,base[0],sum(base[:2]),1]
        for v in ticks:text(c,x+w*v-.35,4.57,.75,.35,f'{v:.4f}' if v not in (0,1) else str(v),17.5,MUTED,center=True)
        rowtable(c,.95,5.20,11.25,['牛奶的区间','茶的区间','水的区间'],[
            ['[0,0.6652)','[0.6652,0.9100)','[0.9100,1)']
        ],size=22,row_h=.57)
        note(c,.96,6.32,11.25,'r 从 [0,1) 均匀抽取；区间长度等于选择概率，区间左闭右开。',19)
    elif kind=='temperature':
        eq(c,r'p_i(\tau)=\frac{\exp(z_i/\tau)}{\sum_j\exp(z_j/\tau)},\qquad\tau>0',x=.85,y=2.02,w=8.1,h=.68,size=29)
        text(c,9.10,2.17,3.20,.38,'固定 z=[2,1,0]',20,MUTED)
        rowtable(c,.90,3.05,5.30,['τ','牛奶','茶','水'],[
            [f"{a['temperature']:g}",*[f'{p:.4f}' for p in a['probabilities']]] for a in s['temperatures']
        ],[.13,.29,.29,.29],size=21,row_h=.73)
        for i,word in enumerate(WORDS):
            xx=7.0+i*1.8;c.rect(xx,2.94,.15,.15,PROB_COLORS[i],False);text(c,xx+.23,2.86,1.5,.32,word,18,INK)
        for i,a in enumerate(s['temperatures']):probability_strip(c,6.85,3.67+i*.73,5.45,a['probabilities'])
        para(c,.95,5.94,11.25,'低正温度扩大分数差异，概率更集中；高温度缩小差异，分布更平缓。\n正温度保持候选排序；本课实现将 τ=0 单独定义为贪心选择。',20)
    elif kind=='topk':
        top=s['top_k'];mass=top['retained_mass'];q=top['probabilities']
        rowtable(c,.90,2.65,7.20,['候选','原概率','保留','归一化后'],[
            [word,f'{p:.4f}','是' if v>0 else '否',f'{v:.4f}'] for word,p,v in zip(WORDS,base,q)
        ],[.18,.26,.18,.38],size=22,row_h=.76)
        label(c,8.70,2.65,3.65,'Top-k=2 后的分布',ORANGE,19)
        bars(c,8.70,3.35,3.65,WORDS,q,color=ORANGE,row_h=.78)
        eq(c,r'p_i^{\prime}=\frac{p_i}{p_0+p_1},\qquad i\in\{0,1\}',x=.95,y=5.90,w=7.10,h=.50,size=27)
        note(c,8.70,5.89,3.63,f'保留总概率约为 {mass:.4f}；水的概率置为 0。',19)
    elif kind=='topp':
        threshold=.8;cumulative=0;rows=[]
        for i,(word,p) in enumerate(zip(WORDS,base)):
            cumulative+=p
            rows.append([word,f'{p:.4f}',f'{cumulative:.4f}',('继续加入' if i==0 else '保留后停止' if i==1 else '不再加入')])
        rowtable(c,.90,2.19,7.65,['降序候选','概率','累计概率','p=0.8'],rows,[.23,.20,.25,.32],size=20,row_h=.60)
        para(c,9.02,2.32,3.28,'第一项 0.6652 < 0.8。\n\n加入第二项后，累计约 0.9100，达到阈值。\n\n保留牛奶和茶，再归一化。',20)
        label(c,.94,4.91,11.30,'同一分布，不同阈值',size=20)
        from lesson import top_p
        cases=[top_p(base,p) for p in [.6,.8,.95,1]]
        rowtable(c,.90,5.43,11.45,['阈值 p','0.6','0.8','0.95','1.0'],[
            ['保留项',*['、'.join(WORDS[i] for i in a['indices']) for a in cases]],
            ['新概率',*[vec(a['probabilities'],3) for a in cases]],
        ],[.13,.17,.24,.23,.23],size=18.5,row_h=.40)
    elif kind=='decode':
        code(c,[
            'from lesson import softmax, top_k, top_p, sample_index',
            '',
            'def choose(z, tau, k, p, rng):',
            '    if tau == 0:',
            '        return max(range(len(z)), key=lambda i: z[i])',
            '    q = softmax(z, tau)',
            '    if k is not None:',
            '        q = top_k(q, k)["probabilities"]',
            '    if p is not None:',
            '        q = top_p(q, p)["probabilities"]',
            '    return sample_index(q, rng)',
        ],x=.98,y=2.22,w=11.22,size=18.5,line_h=.30)
        rowtable(c,.95,5.78,11.30,['z','tau','k / p','rng'],[
            ['词表分数','正温度；0 表示贪心','候选数 / 累计阈值','随机数发生器']
        ],[.20,.27,.29,.24],size=18,row_h=.43)
    elif kind=='generation':
        for i,(title,detail) in enumerate([('前向计算','当前输入 → 最后位置 logits'),('解码选择','词表分数 → 一个 ID'),('追加与检查','EOS 或长度上限停止')]):
            x=.85+i*3.95;node(c,x,2.02,3.55,.86,title,detail,fill=PALE if i==0 else SAND,color=BLUE if i==0 else ORANGE,size=21)
            if i<2:arrow(c,x+3.55,2.45,x+3.95,2.45,ORANGE)
        code(c,['def generate(forward, ids, choose, eos, limit):','    ids = list(ids)','    for _ in range(limit):','        z = forward(ids)','        token = choose(z)','        ids.append(token)','        if token == eos: break','    return ids'],x=.98,y=3.22,w=7.65,size=18.8,line_h=.33)
        label(c,9.10,3.31,3.25,'forward 的输入与输出',size=19)
        para(c,9.10,3.91,3.25,'输入：当前 ID 列表。\n\n输出：最后位置的分数。\n形状：[V]。\n\n从 [B,T,V] 中提取\n[0,-1,:]（本例 B=1）。',19)
        note(c,.98,6.11,7.60,'我 喜欢 喝 → 追加「牛奶」→ 重新计算后续概率',19,BLUE)
        note(c,.95,6.35,11.25,'choose 返回一个 ID；eos 是结束符 ID；limit 是最多新增的 token 数。',17.5)
    elif kind=='train_infer':
        label(c,.90,2.08,5.35,'训练：比较预测与真实后续 token',size=21)
        label(c,6.85,2.08,5.40,'生成：参数固定，输入增长',color=ORANGE,size=21)
        c.line(6.48,2.10,6.48,5.35,LINE)
        bullets(c,.90,2.85,5.35,['输入：[我, 喜欢, 喝]','目标：[喜欢, 喝, 牛奶]','logits → 交叉熵损失','反向传播 → 优化器更新参数'],21,.18)
        bullets(c,6.85,2.85,5.40,['输入：当前已有上下文','前向 → 最后位置的 logits','解码 → 追加一个新 ID','重新前向，继续生成'],21,.18)
        code(c,['from torch.nn import functional as F','loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())','# logits: [B,T,V] -> [B*T,V] ; target: [B,T] -> [B*T]'],x=.98,y=5.65,w=11.22,size=18,line_h=.32)
    else:return False
    return True
