"""按课件顺序生成可运行的数值 Notebook。"""
import json
from pathlib import Path
from textwrap import dedent
from content import slides


def build(root):
    root=Path(root)
    if (root/'class4').is_dir():root=root/'class4'
    page={item['kind']:item['page'] for item in slides()}
    cells=[]
    def add(kind,source):
        cell=dict(cell_type=kind,id=f'class4-{len(cells):02d}',metadata={},source=dedent(source).strip()+'\n')
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    def section(title,kinds,body,code):
        refs='、'.join(str(n) for n in sorted(page[k] for k in kinds))
        add('markdown',f'## {title} · PPT {refs}\n\n'+body)
        add('code',code)
    add('markdown',r'''
    # 第四课：Transformer Block 与输出采样

    依次计算 Norm、多头汇总、FFN、激活函数、LM Head 与解码。矩阵采用行向量右乘约定。
    FFN 使用二维输入与给定权重；多头示例使用 D=4、H=2。
    输出端由同一个 LM Head 产生 logits=[2,1,0]，后续所有采样实验均沿用这组分数。
    ''')
    add('markdown','## 准备：向量、矩阵与标量函数\n\n`vecmat` 将输入与矩阵每列分别点积；`layer_norm` 沿一个位置的特征维统计。')
    add('code','''
    import math
    import random
    from pathlib import Path
    import sys

    here = Path.cwd()
    course = here if (here / 'code' / 'lesson.py').exists() else here / 'class4'
    sys.path.insert(0, str(course / 'code'))
    import lesson

    def vecmat(vector, matrix):
        return [sum(vector[i] * matrix[i][j] for i in range(len(vector)))
                for j in range(len(matrix[0]))]

    def layer_norm(vector, eps=1e-5):
        mean = sum(vector) / len(vector)
        variance = sum((x - mean) ** 2 for x in vector) / len(vector)
        return [(x - mean) / math.sqrt(variance + eps) for x in vector], mean, variance

    def softmax(z, tau=1):
        weights = [math.exp((x - max(z)) / tau) for x in z]
        return [w / sum(weights) for w in weights]

    def relu(x): return max(0, x)
    def gelu(x): return x * 0.5 * (1 + math.erf(x / math.sqrt(2)))
    def silu(x): return x / (1 + math.exp(-x))
    def rounded(xs): return [round(x, 4) for x in xs]
    def close(xs, ys): return len(xs)==len(ys) and all(abs(x-y) < 1e-9 for x,y in zip(xs,ys))

    W1 = [[1, -1, 0, 0], [0, 0, 1, -1]]
    W2 = [[1, 0], [1, 0], [0, 1], [0, 1]]
    u = [1, -2]
    print('输入与参数已准备，W1 形状 [2,4]，W2 形状 [4,2]。')
    ''')
    section('Norm 与数值尺度',['norm_purpose','norm'],
        '对比整体相差十倍的输入。γ=1、β=0、ε=1e-5；归一化后的微小差别来自 ε。再独立比较分数尺度对 Softmax 的影响。','''
    for vector in ([1, 2, 3], [10, 20, 30], [1.3, 1.8]):
        normed, mean, variance = layer_norm(vector)
        print(vector, '均值', mean, '方差', variance, 'Norm', rounded(normed))
    for scores in ([1, 2], [10, 20]):
        print('分数', scores, 'Softmax', rounded(softmax(scores)))
    ''')
    section('多头权重、汇总与输出投影',['heads_purpose','heads'],
        '同一查询位置使用两组读取权重。本例给定相同的 V，观察不同权重产生的两个结果，再拼接并乘 W_O。','''
    values = [[1, 0], [0, 1], [1, 1]]
    weights_1 = [0.7, 0.2, 0.1]
    weights_2 = [0.1, 0.2, 0.7]
    head_1 = vecmat(weights_1, values)
    head_2 = vecmat(weights_2, values)
    combined = head_1 + head_2
    W_o = [[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1]]
    print('头 1：', rounded(head_1), '头 2：', rounded(head_2))
    print('拼接：', rounded(combined))
    print('输出投影：', rounded(vecmat(combined, W_o)))
    assert close(vecmat(combined, W_o), [1.6, 1.2, 0.8, 0.9])
    ''')
    section('两次仿射变换的合并',['affine'],
        r'无偏置时，$(uW_1)W_2=u(W_1W_2)$。本课具体矩阵的乘积为零；非线性效果在后续保持同一参数作对照。','''
    W_combined = [vecmat(row, W2) for row in W1]
    two_layers = vecmat(vecmat(u, W1), W2)
    one_layer = vecmat(u, W_combined)
    print('合并权重 W1W2：', W_combined)
    print('两层输出：', two_layers, '合并后：', one_layer)
    assert close(two_layers, one_layer)
    ''')
    section('升维投影',['ffn_shape','weights','expand'],
        '输入 [1,-2] 与 W1 的四列做点积。该矩阵将 [a,b] 变为 [a,-a,b,-b]，位置数保持不变。','''
    expanded = vecmat(u, W1)
    for j in range(4):
        column = [row[j] for row in W1]
        products = [u[i] * column[i] for i in range(2)]
        print('列', j, column, '逐项贡献', products, '求和', sum(products))
    print('升维结果：', expanded)
    ''')
    section('逐元素 ReLU',['relu'],
        '正值保留，非正值输出零。向量由四维输入得到四维激活结果。','''
    activated = [relu(x) for x in expanded]
    print('激活前：', expanded)
    print('激活后：', activated)
    ''')
    section('下投影与 FFN 输出',['project'],
        '四维激活结果与 W2 相乘，输出回到两维。','''
    update = vecmat(activated, W2)
    print('FFN 输出：', update)

    def ffn(vector, activation=relu):
        hidden = vecmat(vector, W1)
        return vecmat([activation(x) for x in hidden], W2)

    assert close(ffn(u), [1, 2])
    ''')
    section('相同参数下有无激活的对照',['nonlinearity'],
        '使用恒等函数替换 ReLU，观察输出变化。本例保留 ReLU 时得到逐分量绝对值；移除后恒为零。','''
    for vector in ([-2, 0], [0, 0], [2, 0], [1, -2]):
        print('输入', vector, 'ReLU', ffn(vector), '无激活', ffn(vector, lambda x: x))
    # 仿射函数保留中点关系；这里的绝对值函数不满足。
    assert ffn([0, 0]) != [(a+b)/2 for a,b in zip(ffn([-2, 0]), ffn([2, 0]))]
    ''')
    section('ReLU、GELU、SiLU 的函数值',['activations'],
        '在相同输入上比较三种函数的输出。GELU 使用精确 erf 公式；SiLU 使用 Sigmoid。','''
    print('x       ReLU       GELU       SiLU')
    for x in [-2, -1, 0, 1, 2]:
        print(f'{x:2d} {relu(x):10.4f} {gelu(x):10.4f} {silu(x):10.4f}')
    ''')
    section('FFN 输出与局部导数',['activation_effects'],
        r'固定输入和矩阵，只改变激活。用中心差分估计 $\phi^{\prime}(-1)$ 与 $\phi^{\prime}(1)$；局部导数通过链式法则参与整体梯度。','''
    eps = 1e-5
    for name, fn in [('ReLU', relu), ('GELU', gelu), ('SiLU', silu)]:
        slopes = [(fn(x+eps)-fn(x-eps))/(2*eps) for x in [-1, 1]]
        print(name, 'FFN 输出', rounded(ffn(u, fn)), '局部导数', rounded(slopes))
        assert close(slopes, [lesson.activation_derivative(name,x) for x in [-1,1]])
    ''')
    section('SwiGLU 的门控乘法',['swiglu'],
        '两组投影产生门控和另一组特征，逐元素相乘，再做输出投影。本例中间宽度 m=2，偏置为零。','''
    W_gate = [[1, 0], [0, 1]]
    W_up = [[1, 1], [0, 1]]
    W_down = [[1, 0], [0, 1]]
    gate = [silu(x) for x in vecmat(u, W_gate)]
    up = vecmat(u, W_up)
    product = [a*b for a,b in zip(gate, up)]
    print('门控', rounded(gate), '另一分支', up)
    print('逐元素乘积', rounded(product), '最终输出', rounded(vecmat(product,W_down)))
    ''')
    section('逐位置计算与参数共享',['positionwise','ffn_purpose'],
        '所有行共享 W1、W2。只修改第二行输入，比较变化发生在哪些输出位置。','''
    sequence = [[1, -2], [-1, 2], [0.5, 0.25]]
    before = [ffn(row) for row in sequence]
    changed = [row[:] for row in sequence]
    changed[1] = [-3, 2]
    after = [ffn(row) for row in changed]
    for i,(a,b) in enumerate(zip(before,after)):print('位置',i,a,'→',b)
    assert before[0] == after[0] and before[2] == after[2]
    assert before[1] != after[1]
    ''')
    section('归一化、FFN 与残差',['residual','block_code'],
        'h=[1.3,1.8] 经 LayerNorm 后进入同参数 ReLU FFN，分支输出与原 h 相加。','''
    h = [1.3, 1.8]
    normalized_h, mean, variance = layer_norm(h)
    expanded = vecmat(normalized_h, W1)
    activated = [relu(a) for a in expanded]
    update = vecmat(activated, W2)
    y = [base+delta for base,delta in zip(h,update)]
    for name,value in [('Norm(h)',normalized_h),('升维',expanded),('激活',activated),('FFN 输出',update),('残差结果',y)]:
        print(name,rounded(value))
    ''')
    section('LM Head 与 Softmax',['lm_head','softmax'],
        '最终表示 g=[1,2] 右乘 W_LM，得到牛奶、茶、水的分数 [2,1,0]。后续解码使用这一组分数及其概率。','''
    labels = ['牛奶', '茶', '水']
    g = [1, 2]
    W_vocab = [[0, 1, -2], [1, 0, 1]]
    lm_logits = vecmat(g, W_vocab)
    probabilities = softmax(lm_logits)
    shifted = [x-max(lm_logits) for x in lm_logits]
    print('logits',lm_logits,'减最大值',shifted)
    print('指数',rounded([math.exp(x) for x in shifted]))
    print('概率',list(zip(labels,rounded(probabilities))))
    assert lm_logits == [2,1,0]
    assert close(probabilities,lesson.build_report()['sampling']['base_probabilities'])
    ''')
    section('贪心与累计概率采样',['selection'],
        '贪心选分数最大项。采样将 [0,1) 按概率划分为区间，由均匀随机数所在区间确定 ID。','''
    def sample_index(q, rng):
        r = rng.random()
        cumulative = 0
        for i,p in enumerate(q):
            cumulative += p
            if r < cumulative: return i
        return len(q)-1

    greedy_id = max(range(len(lm_logits)),key=lambda i:lm_logits[i])
    print('贪心',greedy_id,labels[greedy_id])
    print('区间边界',0,probabilities[0],sum(probabilities[:2]),1)
    for r in [.12,.8,.95]:print('r',r,'→',lesson.inverse_cdf(probabilities,r))
    rng = random.Random(7)
    counts = [0,0,0]
    for _ in range(1000): counts[sample_index(probabilities,rng)] += 1
    print('固定同一分布，1000次抽样频数',counts)
    ''')
    section('温度与分布形状',['temperature'],
        '保持 logits=[2,1,0] 不变，比较正温度缩放的结果。','''
    for tau in [.5,1,2]:
        print('tau',tau,'概率',rounded(softmax(lm_logits,tau)))
    ''')
    section('Top-k、Top-p 与重新归一化',['topk','topp'],
        '候选按概率降序排列。Top-k 指定数量；Top-p 保留累计概率达到阈值的最短前缀。保留后都需重新归一化。','''
    def retained(q, indices):
        mass = sum(q[i] for i in indices)
        return [p/mass if i in indices else 0 for i,p in enumerate(q)]

    def keep_top_k(q,k):
        order = sorted(range(len(q)),key=lambda i:-q[i])
        return retained(q,order[:k])

    def keep_top_p(q,p):
        order = sorted(range(len(q)),key=lambda i:-q[i])
        kept, mass = [], 0
        for i in order:
            kept.append(i); mass += q[i]
            if mass+1e-15 >= p: break
        return retained(q,kept)

    print('Top-k=2',rounded(keep_top_k(probabilities,2)))
    for p in [.6,.8,.95,1]:print('Top-p',p,rounded(keep_top_p(probabilities,p)))
    ''')
    section('组合解码',['decode'],
        '正温度下依次计算概率、可选 Top-k、可选 Top-p、重新归一化与采样；tau=0 使用贪心。','''
    def choose(z,tau,k,p,rng):
        if tau == 0: return max(range(len(z)),key=lambda i:z[i])
        q = softmax(z,tau)
        if k is not None: q = keep_top_k(q,k)
        if p is not None: q = keep_top_p(q,p)
        return sample_index(q,rng)

    for tau in [.5,1,2]:
        q = keep_top_p(softmax(lm_logits,tau),.8)
        print('tau',tau,'Top-p=.8 的分布',rounded(q))
    token_id = choose(lm_logits,1,None,.8,random.Random(7))
    print('本次选择',token_id,labels[token_id])
    ''')
    section('自回归循环接口',['generation','train_infer'],
        'generate 接收前向与解码回调。下例用给定分数表定义前向回调，验证追加 ID、重新调用和 EOS 停止；词表在此扩展为七项。','''
    def generate(forward,ids,choose,eos,limit):
        ids = list(ids)
        for _ in range(limit):
            z = forward(ids)
            token = choose(z)
            ids.append(token)
            if token == eos: break
        return ids

    loop_vocab = ['我','喜欢','喝','牛奶','茶','水','<eos>']
    calls = []
    def lookup_forward(ids):
        calls.append(list(ids))
        z = [-10.0]*len(loop_vocab)
        if len(ids) == 3: z[3:6] = lm_logits
        else: z[6] = 10.0
        return z

    greedy_choose = lambda z: max(range(len(z)),key=lambda i:z[i])
    generated = generate(lookup_forward,[0,1,2],greedy_choose,6,4)
    print('每次前向接收的上下文',calls)
    print('结果',[loop_vocab[i] for i in generated])
    assert len(calls)==2 and generated==[0,1,2,3,6]
    ''')
    section('PyTorch：同参数 FFN 与 LayerNorm',['block_code','residual'],
        'PyTorch Linear 存储 [out,in]，复制右乘矩阵时使用转置。以下使用 float64、零偏置与同一个 ReLU；没有 torch 时跳过核对。','''
    try:
        import torch
    except ImportError:
        print('当前环境未安装 torch，跳过此单元。')
    else:
        ffn_torch = torch.nn.Sequential(torch.nn.Linear(2,4),torch.nn.ReLU(),torch.nn.Linear(4,2)).double()
        norm = torch.nn.LayerNorm(2,eps=1e-5).double()
        with torch.no_grad():
            ffn_torch[0].weight.copy_(torch.tensor(W1,dtype=torch.float64).T)
            ffn_torch[2].weight.copy_(torch.tensor(W2,dtype=torch.float64).T)
            ffn_torch[0].bias.zero_();ffn_torch[2].bias.zero_()
            tensor_h = torch.tensor(h,dtype=torch.float64)
            tensor_update = ffn_torch(norm(tensor_h))
            torch.testing.assert_close(tensor_update,torch.tensor(update,dtype=torch.float64))
        print('PyTorch FFN 输出',tensor_update.tolist())
        print('PyTorch 残差输出',(tensor_h+tensor_update).tolist())
    ''')
    notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),nbformat=4,nbformat_minor=5)
    path=root/'demo.ipynb';path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n')
    return path


if __name__=='__main__':
    print(build(Path(__file__).resolve().parents[1]))
