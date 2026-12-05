"""训练、检查课堂模型并生成所有课件数值的唯一来源。"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import torch
from torch import nn
from examples import U, W1, W2, gradient_example, make_ffn
from model import CONFIG, VOCAB, decode, encode, generate, load_checkpoint, new_model, training_batch
from train import train


def build():
    torch.set_num_threads(1)
    initial = new_model()
    inputs, targets = training_batch()
    with torch.inference_mode():
        initial_logits = initial(inputs)
        initial_loss = nn.functional.cross_entropy(initial_logits.reshape(-1, 7), targets.reshape(-1)).item()
        initial_probabilities = initial_logits[0, 2].softmax(-1).tolist()
    trained, history, first_update, final_loss = train(output=ROOT / "assets/tiny_transformer.pt", verbose=False)
    results = {}
    for prompt in ["我喜欢喝", "你喜欢喝"]:
        generated, trace = generate(trained, prompt)
        results[prompt] = dict(text=generated, trace=trace)
    with torch.inference_mode():
        logits = trained(torch.tensor([encode("我喜欢喝")]))
        probabilities = logits[0, -1].softmax(-1)
        initial_next = initial(torch.tensor([encode("我喜欢喝")]))[0, -1].softmax(-1)
        ffn = make_ffn()
        activation = ffn.up(U)
        relu = ffn.activation(activation)
        projected = ffn(U)
        reloaded = load_checkpoint(ROOT / "assets/tiny_transformer.pt")
        torch.testing.assert_close(logits, reloaded(torch.tensor([encode("我喜欢喝")])) , rtol=0, atol=0)
    report = dict(
        torch_version=torch.__version__, config=CONFIG, vocab=VOCAB,
        inputs=inputs.tolist(), targets=targets.tolist(),
        parameters=[dict(name=name, shape=list(p.shape), count=p.numel()) for name, p in trained.named_parameters()],
        total_parameters=sum(p.numel() for p in trained.parameters()),
        ffn=dict(input=U.tolist(), w1=W1.tolist(), w2=W2.tolist(),
                 linear=activation.tolist(), activation=relu.tolist(), output=projected.tolist()),
        gradient=gradient_example(), first_update=first_update,
        history=history, initial_loss=initial_loss, final_loss=final_loss,
        trained_logits=logits[0, -1].tolist(), trained_probabilities=probabilities.tolist(),
        initial_probabilities=initial_next.tolist(), generations=results,
        training_target_probabilities=initial_probabilities,
    )
    (ROOT / "assets").mkdir(parents=True, exist_ok=True)
    (ROOT / "assets/lesson_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    report = build()
    print(f"实际训练完成：{report['total_parameters']} 个参数，loss {report['initial_loss']:.6f} → {report['final_loss']:.6f}")
