"""生成与课件逐节对应的 Notebook；执行器另行保存真实输出。"""
import inspect
from pathlib import Path
import sys
import textwrap

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from examples import TinyFFN
from model import Block, TinyTransformer
from basics import Example, Scaler, tokens_to_ids, value_and_length
_tools_path = str(ROOT / "tools")
sys.path.insert(0, _tools_path)
from content import slides


def build():
    cells = [nb.v4.new_markdown_cell(
        "# 第五课：用 PyTorch 运行 Transformer\n\n"
        "先按根目录 environment.yml 创建并激活 newbie，选择 Python (newbie) 内核，从第一个单元顺序运行。"
        "先阅读 Python 与 PyTorch 的短例，再运行 Transformer。CPU 运行，不下载模型；仓库已提供课堂训练权重。\n\n"
        "小模型由 Token / Position Embedding、一个 Pre-Norm 因果 Block、最终 Norm 和 LM Head 组成。"
        "固定词表为 `我、你、喜欢、喝、茶、牛奶、<eos>`，使用最长匹配编码。"
        "训练数据只有两句，用于观察参数更新与样本学习，不用于评价语言泛化能力。")]

    page_numbers={item["kind"]: item["page"] for item in slides()}

    def section(title, kinds, explanation, source):
        kinds=kinds.split()
        pages="、".join(str(page_numbers[kind]) for kind in kinds)
        cells.append(nb.v4.new_markdown_cell(
            f"## {title} · PPT {pages}\n\n{explanation}",
            metadata={"lesson_kinds": kinds},
        ))
        cells.append(nb.v4.new_code_cell(
            textwrap.dedent(source).strip() + "\n",
            metadata={"lesson_kinds": kinds},
        ))

    section("运行准备与完整生成", "opening objects", "`trained` 加载随课权重；之后会另建随机参数模型用于训练。Python 路径从仓库根目录或 class5 目录均可识别。", '''
        from pathlib import Path
        import sys
        import torch
        from torch import nn

        root = Path.cwd()
        if (root / "class5").is_dir():
            root = root / "class5"
        if not (root / "code/model.py").is_file():
            raise RuntimeError("请从仓库根目录或 class5 目录打开 Notebook")
        sys.path.insert(0, str(root / "code"))
        from model import (VOCAB, CONFIG, encode, decode, training_batch,
                           new_model, load_checkpoint, save_checkpoint, generate)
        from examples import W1, W2, U
        torch.set_num_threads(1)
        torch.set_printoptions(precision=4, sci_mode=False)
        trained = load_checkpoint(root / "assets/tiny_transformer.pt")
        print("PyTorch:", torch.__version__)
        print("词表:", dict(enumerate(VOCAB)))
        for prompt in ["我喜欢喝", "你喜欢喝"]:
            text, trace = generate(trained, prompt)
            print(prompt, "→", text)
            print("逐步选择:", [row["token"] for row in trace])
        print("参数总数:", sum(p.numel() for p in trained.parameters()))
    ''')
    section("Python、PyTorch 与第一段程序", "pytorch_what pytorch_tools first_program",
            "Python 执行程序；PyTorch 是通过 `import torch` 使用的框架。`torch.nn` 提供神经网络层，Autograd 求梯度，optim 更新参数。终端命令是 `python class5/code/basics.py`；下面才是 Python 代码。", '''
        import torch
        from torch import nn
        x = torch.tensor([[1., 2.], [3., 4.]])
        print("x + 1:", x + 1)
        print("Tensor 类:", type(x).__name__)
        print("nn 所指模块:", nn.__name__)
        print("设备:", x.device)
    ''')
    section("赋值、属性、调用与关键字", "syntax",
            "`layer = ...` 给对象绑定名字；`nn.Linear(...)` 创建层；`layer.weight` 访问权重属性；`layer(x)` 执行计算。关键字参数把选项的名字写出来。", '''
        layer = nn.Linear(in_features=2, out_features=4, bias=False)
        x = torch.tensor([[1., -2.]])
        print("输入形状:", tuple(x.shape))
        print("权重形状:", tuple(layer.weight.shape))
        print("参数个数:", layer.weight.numel())
        print("是否有偏置:", layer.bias is not None)
        print("输出形状:", tuple(layer(x).shape))
    ''')
    section("列表、字典与 token ID", "collections",
            "列表按位置索引；字典按键查值。下列 token 已给出边界；完整文本的切分与编码见 model.encode。列表的 append 会修改列表，len 返回元素个数。", '''
        tokens = ["我", "喜欢", "喝"]
        token_to_id = {"我": 0, "喜欢": 2, "喝": 3, "<eos>": 6}
        first_token = tokens[0]
        first_id = token_to_id[first_token]
        print("第一项:", first_token, "ID:", first_id)
        print("前两项:", tokens[:2], "长度:", len(tokens))
        ids = []
        for token in tokens:
            ids.append(token_to_id[token])
        print("逐项查字典:", ids)
        print("列表加法:", [1, 2] + [3, 4])
        print("张量加法:", torch.tensor([1, 2]) + torch.tensor([3, 4]))
    ''')
    section("循环、条件与缩进", "control_flow",
            "`for` 每次取出一项；`if` 判断条件；`break` 退出当前循环。`==` 是比较，`=` 是赋值。Python 用缩进确定代码块。", '''
        tokens_with_eos = ["我", "喜欢", "喝", "<eos>"]
        ids = []
        for token in tokens_with_eos:
            if token == "<eos>":
                break
            ids.append(token_to_id[token])
        print("遇到EOS之前的IDs:", ids)
        print("range(3):", list(range(3)))
    ''')
    section("函数输入与返回值", "functions",
            "定义函数不执行函数体；调用时传入 tokens 和 token_to_id，return 返回结果。下面的函数定义与 code/basics.py 相同。", inspect.getsource(tokens_to_ids) + '''
result = tokens_to_ids(tokens, token_to_id)
same_result = tokens_to_ids(tokens=tokens, token_to_id=token_to_id)
print("位置参数调用:", result)
print("关键字参数调用:", same_result)
''')
    section("元组、解包与下划线", "returns",
            "`return total, count` 返回一个包含两项的元组；`total, count = ...` 将两项分别绑定到两个名字。下划线也是普通名字，只是通常表示不用的结果。", inspect.getsource(value_and_length) + '''
pair = value_and_length([0, 2, 3])
print(pair)
total, count = pair
print("原返回值:", pair, "类型:", type(pair).__name__)
print("解包后:", total, count)
total, _ = value_and_length([0, 2, 3])
print("只使用total:", total)
''')
    section("类、实例与 self", "python_class",
            "类把属性和方法组织在一起。Scaler(2) 创建一个实例，自动执行 __init__；a.apply(4) 中，self 是 a。下面的 factor 是普通整数属性，后面用 Parameter 声明可学习张量。", inspect.getsource(Scaler) + '''
a = Scaler(2)
b = Scaler(3)
print("各自的factor:", a.factor, b.factor)
print("各自的输出:", a.apply(4), b.apply(4))
c = Scaler(999)
print("方法读取factor:", c.get_factor())
''')
    section("张量与类型", "tensor dtype", "Python 的嵌套列表可以表示数表；Tensor 提供类型、形状、批量数值运算和自动求导能力。ID 使用 long，向量使用 float32。", '''
        numbers = [[1.0, -2.0], [0.5, 0.2]]
        x = torch.tensor(numbers, dtype=torch.float32)
        inputs, targets = training_batch()
        print("矩阵:", x, "shape:", tuple(x.shape), "dtype:", x.dtype)
        print("IDs:", inputs, "shape:", tuple(inputs.shape), "dtype:", inputs.dtype)
    ''')
    section("设备、属性与取出数值", "device",
            "`x.device` 表示数据所在设备。张量 .to 返回目标设备/类型上的结果，应保存这个返回值。`.item()` 只用于单元素张量；`.tolist()` 转为 Python 列表或数值，用于打印与检查。", '''
        x = torch.tensor([[1., 2.], [3., 4.]])
        x = x.to("cpu")
        total = x.sum()
        print("总和张量:", total)
        print("shape:", tuple(x.shape), "dtype:", x.dtype, "device:", x.device)
        print("张量标量:", total)
        print("Python数值:", total.item(), type(total.item()).__name__)
        print("Python列表:", x.tolist())
    ''')
    section("按轴索引与最后位置", "index", "冒号保留这个轴上的全部元素，整数索引选出一项并去掉这一轴。-1 在索引中表示最后一项。", '''
        inputs, targets = training_batch()
        print("输入与目标:", inputs, targets)
        hidden = torch.zeros(2, 4, 16)
        print("第一条:", inputs[0])
        print("每条最后一个 ID:", inputs[:, -1])
        print("最后位置向量:", tuple(hidden[:, -1, :].shape))
        print("切片保留位置轴:", tuple(hidden[:, -1:, :].shape))
    ''')
    section("dim 与 reshape", "axes",
            "dim 指定归约轴；dim=-1 指最后一轴。reshape 中的 -1 不是取最后一项，而是让 PyTorch 根据元素总数推算一个维度。reshape 不交换元素先后次序。", '''
        x = torch.tensor([[1, 2, 3], [4, 5, 6]])
        print("原矩阵:", x)
        print("所有元素之和:", x.sum())
        print("dim=0跨行相加:", x.sum(dim=0))
        print("dim=1每行求和:", x.sum(dim=1))
        print("dim=-1:", x.sum(dim=-1))
        print("reshape(-1):", x.reshape(-1))
        print("reshape(3,2):", x.reshape(3, 2))
        print("reshape(6,1):", x.reshape(6, 1))
    ''')
    section("广播与位置向量", "broadcast",
            "从末轴对齐，长度相同或其中一个为 1 的轴可以广播。offset=[2] 相当于 [1,2]，加到 x=[2,2] 的每行；Embedding 中位置向量沿 batch 轴使用同样的规则。", '''
        x = torch.tensor([[1., 2.], [3., 4.]])
        offset = torch.tensor([10., 20.])
        print("广播结果:", x + offset)
        print("显式扩展后:", x + offset.reshape(1, 2))
        content = torch.zeros(2, 4, 16)
        positions = torch.ones(4, 16)
        print("位置相加后的shape:", tuple((content + positions).shape))
    ''')
    section("乘法、转置与批量运算", "multiply transpose", "`@` 收缩内维，`*` 对应元素相乘；`transpose(-2,-1)` 只交换最后两个维度，保留 batch。", '''
        a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
        print("a @ b =", a @ b)
        print("a * b =", a * b)
        print("b.T =", b.T)
        q = torch.ones(2, 4, 8)
        k = torch.ones(2, 4, 8)
        scores = q @ k.transpose(-2, -1)
        print("Q:", tuple(q.shape), "K转置:", tuple(k.transpose(-2, -1).shape))
        print("scores:", tuple(scores.shape), "元素:", scores[0, 0, 0].item())
    ''')
    section("参数注册与 Linear", "parameter linear", "`Parameter` 挂在 Module 的属性上时自动登记；普通 Tensor 属性不会自动成为模型参数。Linear 的 weight 按 [out,in] 存储。", inspect.getsource(Example) + textwrap.dedent('''
        example = Example()
        print("登记的参数:", [(name, tuple(p.shape)) for name, p in example.named_parameters()])
        print("w.requires_grad:", example.w.requires_grad, "w.grad:", example.w.grad)
        layer = nn.Linear(2, 4, bias=False)
        with torch.no_grad():
            layer.weight.copy_(W1.T)
        print("weight:", layer.weight)
        print("weight shape:", tuple(layer.weight.shape))
        print("Linear 输出:", layer(U))
        torch.testing.assert_close(layer(U), U @ layer.weight.T)
    '''))
    section("把第四课 FFN 写成模型", "ffn module", "`__init__` 创建层，`forward` 规定顺序。下面的类与 code/examples.py 相同。权重来自第四课，故输出仍为 [1,2]。", inspect.getsource(TinyFFN) + '''
ffn = TinyFFN()
with torch.no_grad():
    ffn.up.weight.copy_(W1.T)
    ffn.down.weight.copy_(W2.T)
print("升维:", ffn.up(U))
print("激活:", ffn.activation(ffn.up(U)))
print("输出:", ffn(U))
print("参数:", [(name, tuple(p.shape)) for name, p in ffn.named_parameters()])
''')
    section("Embedding 与位置", "embedding", "两个 [B,T,D] 与 [T,D] 张量相加时，位置向量在 batch 维广播。同一位置编号在每条样本中重新从 0 开始。", '''
        model = new_model()
        inputs, targets = training_batch()
        positions = torch.arange(inputs.shape[1])
        token_vectors = model.token_embedding(inputs)
        position_vectors = model.position_embedding(positions)
        x = token_vectors + position_vectors
        print("IDs:", inputs)
        print("位置:", positions)
        print("token表:", tuple(model.token_embedding.weight.shape))
        print("位置表:", tuple(model.position_embedding.weight.shape))
        print("内容向量:", tuple(token_vectors.shape))
        print("位置向量:", tuple(position_vectors.shape))
        print("相加结果:", tuple(x.shape))
    ''')
    section("完整模型、参数与前向计算", "model forward block", "以下为真实运行的模型定义。注意力模块内部生成 Q/K/V、拆头、计算注意力并做输出投影；外部保留清晰的 Norm 与残差顺序。\n\n```python\n" + inspect.getsource(Block) + "\n" + inspect.getsource(TinyTransformer) + "```", '''
        model = new_model()
        inputs, targets = training_batch()
        positions = torch.arange(inputs.shape[1])
        x = model.token_embedding(inputs) + model.position_embedding(positions)
        h = model.block(x)
        g = model.norm(h)
        logits = model.lm_head(g)
        for name, tensor in [("IDs", inputs), ("Embedding", x), ("Block", h),
                             ("最终Norm", g), ("LM Head", logits)]:
            print(name, tuple(tensor.shape))
        for name, parameter in model.named_parameters():
            print(name, tuple(parameter.shape), "元素数:", parameter.numel())
        print("总参数:", sum(p.numel() for p in model.parameters()))
        torch.testing.assert_close(logits, model(inputs))
    ''')
    section("因果 mask 与未来输入", "mask", "此处使用 nn.MultiheadAttention 的布尔 attn_mask：True 表示禁止读取。把未来 token 换掉，较早位置的 logits 应保持不变。", '''
        length = 4
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
        print("mask（True=禁止）:\n", mask)
        model.eval()
        before = torch.tensor([[0, 2, 3, 4]])
        changed = torch.tensor([[0, 2, 3, 5]])
        with torch.inference_mode():
            earlier_a = model(before)[:, :3, :]
            earlier_b = model(changed)[:, :3, :]
        torch.testing.assert_close(earlier_a, earlier_b, rtol=0, atol=0.000001)
        print("前三个位置的最大差:", (earlier_a - earlier_b).abs().max().item())
    '''.replace('禁止）:\n', '禁止）:\\n'))
    section("推理、概率与自回归", "inference generation", "本单元使用开场加载的 trained 权重。每步完整重算前缀，贪心选取下一个 ID；遇到 EOS 停止。", '''
        ids = torch.tensor([encode("我喜欢喝")], dtype=torch.long)
        trained.eval()
        with torch.inference_mode():
            logits = trained(ids)
            last_logits = logits[:, -1, :]
            probs = last_logits.softmax(dim=-1)
            next_id = probs.argmax(dim=-1, keepdim=True)
            extended = torch.cat([ids, next_id], dim=1)
        print("完整 logits:", tuple(logits.shape), "最后位置:", tuple(last_logits.shape))
        for token, logit, probability in zip(VOCAB, last_logits[0], probs[0]):
            print(f"{token:6s} logit={logit.item(): .4f}, p={probability.item():.6f}")
        print("追加后的 IDs:", extended)
        text, trace = generate(trained, "我喜欢喝")
        for row in trace:
            print(row)
        print("输出:", text)
    ''')
    section("训练目标与交叉熵", "targets loss", "同一句话错开一位构造输入与目标。2×4=8 个位置共同计算平均损失；CrossEntropyLoss 接收原始 logits。", '''
        model = new_model()
        inputs, targets = training_batch()
        logits = model(inputs)
        loss_fn = nn.CrossEntropyLoss()
        flat_logits = logits.reshape(-1, len(VOCAB))
        flat_targets = targets.reshape(-1)
        loss = loss_fn(flat_logits, flat_targets)
        print("输入:", inputs)
        print("目标:", targets)
        print("分数:", tuple(logits.shape), "展平:", tuple(flat_logits.shape))
        print("目标展平:", tuple(flat_targets.shape))
        print("初始 loss:", loss.item())
        per_position = -logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(loss, per_position.mean())
        print("8个位置的平均负对数概率:", per_position.mean().item())
    ''')
    section("backward 求梯度，step 更新参数", "backward step", "用 L=(w−3)² 单独观察各操作。backward 不改变 w；step 不会自动重算 loss，也不会清除旧梯度。", '''
        w = nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([w], lr=0.1)
        optimizer.zero_grad()
        loss = (w - 3) ** 2
        print("前向后:", "w=", w.item(), "loss=", loss.item(), "grad=", w.grad)
        loss.backward()
        print("backward后:", "w=", w.item(), "grad=", w.grad.item())
        optimizer.step()
        print("step后:", "w=", w.item(), "旧grad=", w.grad.item())
        print("重新计算loss:", ((w - 3) ** 2).item())
        optimizer.zero_grad(set_to_none=True)
        print("清理后grad:", w.grad)
    ''')
    section("训练完整 Transformer", "loop training", "从相同随机种子重新初始化；SGD、学习率 0.2、300 次更新。固定的两条样本组成一个 batch；每个步骤都会重新前向、求梯度和更新参数。", '''
        model = new_model()
        inputs, targets = training_batch()
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
        history = []
        model.train()
        for step in range(1, 301):
            optimizer.zero_grad()
            logits = model(inputs)
            loss = loss_fn(logits.reshape(-1, 7), targets.reshape(-1))
            loss.backward()
            if step == 1:
                before = model.lm_head.weight[4, 0].item()
                gradient = model.lm_head.weight.grad[4, 0].item()
                print("参数shape:", tuple(model.lm_head.weight.shape),
                      "梯度shape:", tuple(model.lm_head.weight.grad.shape))
            optimizer.step()
            if step == 1:
                print("一个权重:", before, "梯度:", gradient,
                      "更新后:", model.lm_head.weight[4, 0].item())
            if step in [1, 2, 10, 50, 100, 200, 300]:
                history.append((step, loss.item()))
                print(f"step={step:3d}, 更新前loss={loss.item():.6f}")
        model.eval()
        with torch.inference_mode():
            final_loss = loss_fn(model(inputs).reshape(-1, 7), targets.reshape(-1))
        print("最后一次更新后的loss:", final_loss.item())
    ''')
    section("训练后的推理与模式切换", "after modes", "eval 切换 Dropout 等模块的行为；inference_mode 关闭本段计算的梯度记录。二者作用不同。这里重新使用刚训练好的 model。", '''
        model.eval()
        initial = new_model()
        ids = torch.tensor([encode("我喜欢喝")], dtype=torch.long)
        with torch.inference_mode():
            p_before = initial(ids)[:, -1, :].softmax(-1)
            p_after = model(ids)[:, -1, :].softmax(-1)
        print("茶的概率:", p_before[0, 4].item(), "→", p_after[0, 4].item())
        for prompt in ["我喜欢喝", "你喜欢喝"]:
            text, trace = generate(model, prompt)
            print(prompt, "→", text, "选择:", [row["token"] for row in trace])
        with torch.enable_grad():
            eval_logits = model(ids)
        print("eval状态:", not model.training, "仍可记录梯度:", eval_logits.requires_grad)
        print("inference_mode中的输出需要梯度:", p_after.requires_grad)
    ''')
    section("保存、加载与独立运行", "save run", "保存配置、词表和 state_dict；重新创建模型并恢复参数。相同输入的 logits 与贪心输出都应一致。", '''
        checkpoint = root / "outputs/notebook_trained.pt"
        save_checkpoint(model, checkpoint)
        restored = load_checkpoint(checkpoint)
        ids = torch.tensor([encode("我喜欢喝")], dtype=torch.long)
        with torch.inference_mode():
            torch.testing.assert_close(model(ids), restored(ids), rtol=0, atol=0)
        print("权重文件:", checkpoint)
        print("重新加载:", generate(restored, "我喜欢喝")[0])
        print("参数数:", sum(p.numel() for p in restored.parameters()))
        print("仓库根目录命令:")
        print("python class5/code/train.py")
        print("python class5/code/infer.py --checkpoint class5/outputs/trained.pt --text 我喜欢喝")
    ''')
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python (newbie)", "language": "python", "name": "newbie"},
        "language_info": {"name": "python", "version": sys.version.split()[0]},
    })
    nb.write(notebook, ROOT / "demo.ipynb")
    print(f"Notebook 模板：{sum(c.cell_type=='code' for c in cells)} 个代码单元")


if __name__ == "__main__":
    build()
