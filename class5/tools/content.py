"""第五课页序与教案；页面正文由原生排版器生成。"""
ROWS = [
    ("opening", "用 PyTorch 运行一个 Transformer", "同一份模型完成文本编码、前向计算、训练更新和逐 token 生成。", "完整程序", "从随课权重运行两条生成，指出这不是给定分数表。沿图解释编码、位置、因果 Block、最终 Norm、LM Head 和解码。开场使用已训练权重，之后训练部分另建随机模型。", "我喜欢喝", "2"),
    ("objects", "程序里的数据、参数与计算", "输入决定本次算什么，参数决定怎样算；一次前向计算产生新的中间结果。", "完整程序", "用 inputs、model.parameters()、logits 和 loss 区分对象。输入与激活不是参数；同一套权重被所有位置和样本共享。介绍 model.py、train.py、infer.py 三个入口。", "我喜欢喝", "2"),
    ("tensor", "张量：把数字组织成可计算的数据", "标量、向量、矩阵和批量序列，都由 Tensor 的形状描述。", "张量与运算", "按 0、1、2、3 维展示具体数值；一个 token 的表示对应最后一维，batch 与时间是独立轴。shape 是每个轴的长度，而不是参数量。", "", "3"),
    ("dtype", "token ID 是整数，向量和权重是浮点数", "Python 列表保存元素；PyTorch 张量还带有 dtype、shape 和数值运算规则。", "张量与运算", "展示 long ID 与 float32 向量；ID 仅用于索引，不能直接当作语义大小。区分 Python list 的加法拼接与 Tensor 的逐元素加法。", "", "2"),
    ("index", "索引：取一条样本，或取最后一个位置", "冒号保留该轴，整数索引取出一项；生成时要保留 batch 维。", "张量与运算", "inputs 为 2×4，hidden 为 2×4×16。解释 ids[0]、ids[:,-1]、hidden[:,-1,:] 的轴变化；-1 表示最后一项。", "", "2"),
    ("multiply", "矩阵乘法与逐元素乘法", "@ 组合行与列，* 只将对应位置相乘；它们计算的是不同结果。", "张量与运算", "两组明确 2×2 矩阵，同时给出 @ 与 * 的结果。逐项算左上角，避免把 Attention 点积和 SwiGLU 门控乘法混淆。", "", "2"),
    ("transpose", "转置：让 Q 与 K 的特征维相遇", "批量矩阵乘法保留前面的维度，最后两个维度按矩阵乘法规则计算。", "张量与运算", "以一个注意力头的 Q/K 为例：[B,T,d_h]=[2,4,8]，2 是 batch。K.transpose(-2,-1) 后为 [2,8,4]，结果 [2,4,4]。完整模型有两个头，合在一起为 [B,H,T,d_h]=[2,2,4,8]，每个头独立按相同规则计算。此页全1张量用于核对形状，实际Q/K由投影生成。", "", "2"),
    ("parameter", "参数：模型中需要被学习的张量", "nn.Parameter 赋给 nn.Module 的属性后，会被登记为模型参数。", "层与模型", "比较 Parameter 属性与普通 Tensor 属性；展示 named_parameters、requires_grad 和初始 grad=None。requires_grad=True 的普通张量也能求梯度，但不会仅凭这个标志自动注册到模型。", "", "2"),
    ("linear", "Linear：权重按 [输出宽度, 输入宽度] 存储", "nn.Linear(2,4) 把每个二维向量映射成四维向量，不改变前面的 batch 与时间轴。", "层与模型", "用第四课 W1 的转置设置 Linear.weight，bias=False。代码中的 weight=[4,2]，数学行向量计算为 u@weight.T；输出 [1,-1,-2,2]。", "", "2"),
    ("ffn", "第四课 FFN：同一组权重，得到同一结果", "升维、ReLU、下投影，对应 Linear、ReLU、Linear 三次调用。", "层与模型", "沿用 u=[1,-2]、W1=[2,4]、W2=[4,2]、零偏置；结果 [1,2]。样例 make_ffn 已在 no_grad 中载入相同矩阵，防止把默认随机初始化当成手算权重。", "", "2"),
    ("module", "用 nn.Module 把层组织成一个模型", "__init__ 创建子层，forward 规定数据经过这些层的顺序。", "层与模型", "完整展示 TinyFFN 类。解释 self、super().__init__、__init__ 与 forward 的区别；model(x) 触发前向调用，不是更新权重。up/down 的权重自动被父模型发现。", "", "2"),
    ("embedding", "Embedding：按 ID 查表，再加上位置向量", "内容表与位置表都可训练；相加后仍然为每个位置保留一个 D 维向量。", "完整前向", "课堂编码为固定词表最长匹配，不重新训练 BPE。两条序列长 4，token 表 [7,16]，位置表 [16,16]，positions=[0,1,2,3]；位置向量 [4,16] 向 batch 维广播。", "", "2"),
    ("model", "完整模型：层与参数都能逐一定位", "7 个 token、16 维表示、2 个注意力头、1 个 Block，共 2743 个参数。", "完整前向", "展示 TinyTransformer 中的层定义与参数清单。Block=[2224]、两个 Embedding=[368]、最终 Norm=[32]、LM Head=[119] 合计 2743。课堂模型使用 ReLU 与可学习位置表，与前课已介绍的结构对应。", "", "3"),
    ("forward", "forward：从 ID 序列得到每个位置的词表分数", "输入 [B,T]，中间表示 [B,T,D]，输出 logits 为 [B,T,V]。", "完整前向", "按源码逐行追踪 TinyTransformer.forward；token 与 position 相加，经过 Block，再最终 Norm，最后 LM Head。明确模型本体返回 logits，Softmax 与解码在生成端处理。", "", "2"),
    ("block", "Block：两次子层计算，两次残差相加", "注意力读取可见上下文，FFN 分别处理各位置；两次相加都保留 D 维接口。", "完整前向", "展示 Block.forward 的核心 5 行及形状。attention(u,u,u) 三个输入相同是自注意力的来源，内部仍有不同的 Q/K/V 投影权重。2头各宽8；拼接输出投影后恢复16。mask 构造在下一页。", "", "2"),
    ("mask", "因果 mask：每个位置只能读取自身和前文", "在 nn.MultiheadAttention 的布尔 attn_mask 中，True 表示该连接被屏蔽。", "完整前向", "以4位置上三角矩阵解释 bool mask，行是 query，列是 key。此接口 True=禁止；不要推广到所有PyTorch接口。实际更换最后一个输入，核对前三位置 logits 不变，验证无未来信息泄漏。", "", "2"),
    ("inference", "推理：取最后位置，得到下一 token 概率", "已训练模型输入“我喜欢喝”，得到 [1,3,7] 的 logits；最后一行用于续写。", "推理与生成", "使用随课 checkpoint，展示7词表分数与概率，茶概率0.9957。解释 logits[:,-1,:] 为 [1,7]，softmax(dim=-1) 对词表轴归一化。argmax 为贪心选择。", "我喜欢喝", "2"),
    ("generation", "自回归：预测一次，追加一个 ID，再算一次", "新 token 成为下一步输入的一部分；生成结束标记 <eos> 后停止。", "推理与生成", "展示两步真实 trace：我喜欢喝→茶、我喜欢喝茶→EOS，T从3变4。torch.cat dim=1追加时间轴。max_new_tokens 限制循环；课堂完整前缀重算，无KV cache。完整实现见 model.generate。", "我喜欢喝", "2"),
    ("targets", "训练样本：把一句话错开一位", "输入当前位置，目标是它后面的 token；同一条序列提供多个监督位置。", "训练与梯度", "两条等长样本，无需padding；full=[2,5]，输入full[:,:-1]=[2,4]，目标full[:,1:]=[2,4]。我/你提供不同上下文，分别学茶/牛奶。两句数据用于记忆与流程核对，不当成泛化验证。", "", "3"),
    ("loss", "交叉熵：目标 token 的概率越高，损失越小", "训练使用所有位置的原始 logits，平均计算 2×4=8 个预测任务的损失。", "训练与梯度", "解释展平将 [2,4,7] 变 [8,7]，targets变[8]且次序相同。CrossEntropyLoss内部包含log_softmax，不先外部softmax；损失为平均负对数目标概率。初始loss来自随机模型1.847409。", "", "2"),
    ("backward", "backward：从一个标量 loss 求出参数梯度", "计算图记录运算关系；反向传播按链式法则求导，不修改参数值。", "训练与梯度", "L=(w-3)^2,w=1，loss4，梯度-4。w.grad初始None、backward后-4、w仍1。对矩阵参数grad形状与参数相同，同一参数在各样本与位置的贡献累积。", "", "2"),
    ("step", "step：优化器使用梯度更新参数", "SGD 按 w←w−ηg 更新；下一次 loss 必须用更新后的参数重新计算。", "训练与梯度", "延续同一个标量，lr0.1，w1→1.4，loss4→2.56。step不会清空梯度，zero_grad在下一次backward前清理，默认可能置None。保存的旧loss张量数值仍4。", "", "2"),
    ("loop", "训练循环：每次更新都重新计算预测与损失", "一次训练步包含清理梯度、前向、损失、反向和参数更新。", "训练与梯度", "展示与train.py相同SGD0.2与300步循环。每步使用同一批2条样本和8监督位置，model.train()设置训练模式；不是只在循环外算一次loss。", "", "3"),
    ("training", "训练结果：损失下降，参数确实发生变化", "固定随机种子，SGD 学习率 0.2；两条样本重复训练 300 步。", "训练与梯度", "曲线展示记录点，初始loss1.8474，最后更新后0.001887；step300记录是最后更新前0.001895。展示lm_head.weight[4,0]的第一次SGD更新，明确这是矩阵中的一个元素。", "", "2"),
    ("after", "同一个输入，训练前后的预测不同", "训练改变参数；输入编码、模型结构和贪心选择规则保持相同。", "运行与复现", "对我喜欢喝，随机初始茶概率0.210745→0.995652；生成我喜欢喝茶和你喜欢喝牛奶。这里展示训练样本上的学习结果，泛化需要另准备测试集。", "我喜欢喝", "2"),
    ("modes", "eval 与 inference_mode 负责不同的事情", "模式切换影响模块行为；梯度开关决定是否记录用于求导的运算。", "运行与复现", "model.train/eval管理Dropout等模块的行为，eval本身不冻结参数；inference_mode停止本段梯度记录，不自动切eval。课堂Dropout=0，但API职责仍需分清。训练需要grad，推理两者配合。", "", "2"),
    ("save", "保存与加载：恢复参数后再运行同一个模型", "权重、模型配置和 token ID 的对应关系，需要一起保存并正确恢复。", "运行与复现", "展示save_checkpoint字典与load_checkpoint：config、vocab、state_dict；weights_only加载CPU，创建模型再load_state_dict。验证加载前后相同输入logits完全相同，区别于只保存生成文本。", "", "2"),
    ("run", "独立运行：训练、加载、生成", "从仓库根目录运行两条命令，得到可保存、可重新加载的 Transformer 权重。", "运行与复现", "运行train.py默认输出outputs/trained.pt，再infer.py明确使用这个文件。默认infer加载assets随课权重，两种用途在教案说明。课后改两条训练句的饮品对应，重新训练观察参数学习；仅运行词表内文本。", "", "2"),
]


def slides():
    return [dict(page=i, kind=r[0], title=r[1], subtitle=r[2], section=r[3],
                 notes=r[4], example=r[5], minutes=int(r[6])) for i, r in enumerate(ROWS, 1)]


SOURCES = [
    ("PyTorch：张量", "https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html"),
    ("PyTorch：创建模型、训练、保存", "https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html"),
    ("Linear：权重形状", "https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html"),
    ("MultiheadAttention：mask 与参数", "https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html"),
    ("Autograd 与模式", "https://docs.pytorch.org/docs/stable/notes/autograd.html"),
]
