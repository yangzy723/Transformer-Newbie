"""从目标序列到参数更新，再用相同模型重新生成。"""
from layout import *


def draw(c,item,r):
    k=item["kind"]
    if k=="targets":
        label(c,.85,2.08,11.5,"原句：我 / 喜欢 / 喝 / 茶 / <eos>")
        table(c,["任务","位置0","位置1","位置2","位置3"],[
            ["输入","我","喜欢","喝","茶"],
            ["目标","喜欢","喝","茶","<eos>"],
        ],y=2.68,widths=[.16,.21,.21,.21,.21],row_h=.65,size=23)
        code(c,["inputs  = full[:, :-1]","targets = full[:, 1:]"],x=.95,y=4.83,w=5.65,size=22,line_h=.42)
        text(c,7.2,4.68,5.1,"两条原句组成 full：[2,5]\n错位后 inputs、targets：[2,4]\n每条句子提供 4 个预测目标。",20)
        text(c,.9,6.23,11.5,"另一条原句：你 / 喜欢 / 喝 / 牛奶 / <eos>；同样错开一位构造训练对。",20)
    elif k=="loss":
        equation(c,r"L=-\frac{1}{BT}\sum_{b,t}\log p_\theta\!\left(y_{b,t}\mid x_{b,\leq t}\right)",.9,2.02,11.4,.82,31)
        text(c,.9,3.12,11.5,"目标概率为 0.1，单位置损失约 2.303；提高到 0.9，损失约 0.105。",21)
        code(c,["loss_fn = nn.CrossEntropyLoss()","loss = loss_fn(",
                "    logits.reshape(-1, 7),", "    targets.reshape(-1),", ")"],
             x=.95,y=3.97,w=6.3,size=20,line_h=.39)
        box(c,8.0,3.82,4.4,2.27,"8 个位置一起计算","logits：[2,4,7] → [8,7]\ntargets：[2,4] → [8]\n返回平均损失：一个标量。",MINT,TEAL)
        text(c,.9,6.31,11.5,"CrossEntropyLoss 接收原始 logits；内部已包含 log_softmax，不先手动做 Softmax。",19)
    elif k=="backward":
        equation(c,r"L=(w-3)^2,\qquad \frac{\partial L}{\partial w}=2(w-3)",.9,2.0,11.4,.78,31)
        code(c,["w = nn.Parameter(torch.tensor(1.0))","loss = (w - 3) ** 2","loss.backward()"],
             x=.95,y=3.35,w=6.9,size=21,line_h=.46)
        table(c,["时刻","w","w.grad"],[
            ["前向后","1","None"],["backward 后","1","-4"],
        ],x=8.35,y=3.18,w=4.0,widths=[.50,.20,.30],row_h=.66,size=20)
        text(c,.9,5.40,11.4,"loss=4；backward 算出“w 增大时，loss 当前怎样变化”，参数本身仍为 1。",21)
        text(c,.9,6.20,11.4,"推广到矩阵：weight.shape=[7,16]，weight.grad.shape 也为 [7,16]。",20,TEAL)
    elif k=="step":
        equation(c,r"w_{\mathrm{new}}=w_{\mathrm{old}}-\eta g=1-0.1\times(-4)=1.4",.9,2.03,11.4,.75,31)
        code(c,["optimizer = torch.optim.SGD([w], lr=0.1)","optimizer.step()",
                "new_loss = (w - 3) ** 2"],x=.95,y=3.35,w=7.4,size=20,line_h=.44)
        box(c,9.0,3.22,3.4,1.90,"重新前向计算","旧 loss：4\n新 loss：2.56",MINT,TEAL)
        table(c,["操作","改变什么","保留什么"],[
            ["backward()","写入或累加 .grad","参数值不变"],
            ["step()","根据梯度更新参数","旧梯度、已算出的 loss 不自动刷新"],
            ["zero_grad()","清理上次累积的梯度","参数值不变"],
        ],y=5.13,row_h=.43,widths=[.22,.33,.45],size=18)
    elif k=="loop":
        code(c,["model.train()","optimizer = torch.optim.SGD(model.parameters(), lr=0.2)",
                "loss_fn = nn.CrossEntropyLoss()", "", "for step in range(300):",
                "    optimizer.zero_grad()", "    logits = model(inputs)",
                "    loss = loss_fn(logits.reshape(-1, 7), targets.reshape(-1))",
                "    loss.backward()", "    optimizer.step()"],
             x=.95,y=2.22,w=11.4,size=19,line_h=.37)
        text(c,.9,6.24,11.5,"每次循环都是一次新的前向和反向；同一批两条样本产生 8 个位置的平均损失。",20)
    elif k=="training":
        label(c,.85,2.08,7.0,"实际记录的训练损失")
        x,y,w,h=1.15,2.92,6.35,2.65
        xp=lambda step:x+(step-1)/299*w
        yp=lambda loss:y+h-loss/2.0*h
        for value in [0,1,2]:
            yy=yp(value);c.line(x,yy,x+w,yy,LINE,width=.8)
            text(c,.80,yy-.12,.3,str(value),14,MUTED)
        c.line(x,y,x,y+h,MUTED,width=1)
        c.line(x,y+h,x+w,y+h,MUTED,width=1)
        for step in [1,100,200,300]:
            text(c,xp(step)-.22,y+h+.13,.52,str(step),14,MUTED,center=True)
        points=[(xp(a["step"]),yp(a["loss"])) for a in r["history"]]
        for a,b in zip(points,points[1:]):c.line(*a,*b,BLUE,width=2.7)
        for xx,yy in points:c.rect(xx-.035,yy-.035,.07,.07,BLUE,False)
        table(c,["更新前","loss"],[[str(a["step"]),f'{a["loss"]:.4f}'] for a in r["history"]],
              x=8.45,y=2.35,w=3.9,widths=[.5,.5],row_h=.41,size=18)
        u=r["first_update"]
        text(c,.9,6.12,11.5,
             f'第一次更新的一个权重：{u["before"]:.5f} − 0.2 × ({u["gradient"]:.5f}) ≈ {u["after"]:.5f}',20,TEAL)
    elif k=="after":
        rows=[]
        for token,i in [("茶",4),("牛奶",5),("<eos>",6)]:
            rows.append([token,f'{r["initial_probabilities"][i]:.4f}',f'{r["trained_probabilities"][i]:.4f}'])
        label(c,.85,2.10,11.5,"固定输入：我 / 喜欢 / 喝；比较同一个下一 token 分布")
        table(c,["候选 token","随机初始化的模型","300 步训练后的模型"],rows,y=2.73,
              widths=[.25,.35,.40],row_h=.61,size=22)
        box(c,.9,5.35,5.50,.98,"我喜欢喝 → 茶 → <eos>",fill=MINT,color=TEAL,size=22)
        box(c,6.85,5.35,5.55,.98,"你喜欢喝 → 牛奶 → <eos>",fill=PALE,size=22)
    elif k=="modes":
        table(c,["操作","负责什么","会更新参数吗"],[
            ["model.train()","切换为训练模式，例如启用 Dropout","不会"],
            ["model.eval()","切换为评估模式，例如关闭 Dropout","不会；仍可求导"],
            ["torch.inference_mode()","关闭该代码段的梯度记录","不会"],
            ["optimizer.step()","使用已有梯度执行优化器更新","会"],
        ],y=2.15,widths=[.31,.47,.22],row_h=.62,size=19)
        code(c,["model.eval()","with torch.inference_mode():","    logits = model(ids)"],
             x=.95,y=5.55,w=7.2,size=20,line_h=.35)
        text(c,8.7,5.55,3.65,"推理时，两者配合使用。",21,TEAL,True)
    elif k=="save":
        code(c,["torch.save({",'    "config": CONFIG,','    "vocab": VOCAB,',
                '    "state_dict": model.state_dict(),',"}, path)"],x=.95,y=2.35,w=7.1,size=20,line_h=.41)
        box(c,8.7,2.20,3.7,2.70,"三个部分共同恢复","config：层的尺寸\nvocab：ID 与文本的对应\nstate_dict：各参数的数值",MINT,TEAL)
        code(c,["save_checkpoint(model, path)","restored = load_checkpoint(path)"],
             x=.95,y=5.20,w=7.15,size=20,line_h=.42)
        text(c,.9,6.30,11.5,"实际核对：重新加载前后，相同输入得到相同 logits，贪心生成结果也相同。",19)
    elif k=="run":
        code(c,["python class5/code/train.py","python class5/code/infer.py \\",
                "    --checkpoint class5/outputs/trained.pt \\","    --text 我喜欢喝"],
             x=.95,y=2.24,w=11.4,size=21,line_h=.40)
        text(c,.9,4.10,11.5,"输出：我喜欢喝 → 茶 → <eos>；显示文本为“我喜欢喝茶”。",21,TEAL,True)
        table(c,["前课知识","第五课中的实现"],[
            ["Token、Embedding、位置","encode / nn.Embedding / position_embedding"],
            ["Q/K/V、因果注意力","nn.MultiheadAttention / attn_mask"],
            ["Norm、FFN、残差","nn.LayerNorm / nn.Linear / nn.ReLU / 相加"],
            ["loss、梯度、生成","CrossEntropyLoss / backward / step / generate"],
        ],y=4.85,row_h=.37,widths=[.36,.64],size=17.5)
    else:return False
    return True
