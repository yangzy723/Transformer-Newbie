"""核对公式、参数、梯度、因果性、训练与端到端生成。"""
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
import torch
from torch import nn
from examples import U,W1,W2,make_ffn,gradient_example
from model import VOCAB,EOS_ID,encode,decode,generate,new_model,training_batch,save_checkpoint,load_checkpoint
from train import train
from basics import Example,tokens_to_ids,collect_until_eos,value_and_length,Scaler,axes_example,broadcast_example,matrix_products


def main():
    torch.set_num_threads(1)
    report=json.loads((ROOT/"assets/lesson_report.json").read_text())
    token_map={"我":0,"喜欢":2,"喝":3,"<eos>":6}
    assert tokens_to_ids(["我","喜欢","喝"],token_map)==[0,2,3]
    assert collect_until_eos(["我","<eos>","喝"],token_map)==[0]
    assert value_and_length([0,2,3])==(5,3)
    assert Scaler(2).apply(4)==8 and Scaler(3).apply(4)==12
    assert list(dict(Example().named_parameters()))==["w"]
    axes=axes_example()
    assert axes["sum0"].tolist()==[5,7,9] and axes["sum1"].tolist()==[6,15]
    assert axes["pairs"].reshape(-1).tolist()==axes["flat"].tolist()==[1,2,3,4,5,6]
    x,offset,broadcast=broadcast_example()
    torch.testing.assert_close(broadcast,torch.tensor([[11.,22.],[13.,24.]]))
    assert matrix_products()["matmul"].tolist()==[[19.,22.],[43.,50.]]
    assert matrix_products()["elementwise"].tolist()==[[5.,12.],[21.,32.]]
    assert matrix_products()["scores"].shape==(2,4,4)
    assert encode("我喜欢喝")==[0,2,3]
    assert encode("你喜欢喝牛奶<eos>")==[1,2,3,5,6]
    assert decode([1,2,3,5,6])=="你喜欢喝牛奶"
    try:
        encode("我喜欢喝咖啡")
    except ValueError:
        pass
    else:
        raise AssertionError("未知文本应明确拒绝")
    ffn=make_ffn()
    torch.testing.assert_close(ffn.up(U),U@W1)
    torch.testing.assert_close(ffn(U),torch.relu(U@W1)@W2)
    torch.testing.assert_close(ffn(U),torch.tensor([[1.,2.]]))
    g=gradient_example()
    assert g["before"]==1 and g["gradient"]==-4
    assert abs(g["after"]-1.4)<1e-6 and abs(g["new_loss"]-2.56)<1e-6

    model=new_model()
    inputs,targets=training_batch()
    assert inputs.shape==targets.shape==(2,4)
    assert inputs.dtype==targets.dtype==torch.long
    torch.testing.assert_close(inputs[:,1:],targets[:,:-1])
    assert targets[:,-1].tolist()==[EOS_ID,EOS_ID]
    assert sum(p.numel() for p in model.parameters())==report["total_parameters"]==2743
    logits=model(inputs)
    assert logits.shape==(2,4,7)
    loss=nn.functional.cross_entropy(logits.reshape(-1,7),targets.reshape(-1))
    manual=-logits.log_softmax(-1).gather(-1,targets.unsqueeze(-1)).mean()
    torch.testing.assert_close(loss,manual)
    loss.backward()
    for name,p in model.named_parameters():
        assert p.grad is not None and p.grad.shape==p.shape,name
        assert torch.isfinite(p.grad).all(),name
    for name in ["token_embedding.weight","block.attention.in_proj_weight","lm_head.weight"]:
        assert dict(model.named_parameters())[name].grad.abs().sum()>0,name

    model.eval()
    with torch.inference_mode():
        base=model(torch.tensor([[0,2,3,4]]))
        changed=model(torch.tensor([[0,2,3,5]]))
        torch.testing.assert_close(base[:,:3],changed[:,:3],rtol=0,atol=1e-6)
        truncated=model(torch.tensor([[0,2,3]]))
        torch.testing.assert_close(base[:,:3],truncated,rtol=1e-5,atol=1e-6)
    # eval 并没有关闭 autograd。
    assert model(inputs).requires_grad
    with torch.inference_mode():
        assert not model(inputs).requires_grad

    trained=load_checkpoint(ROOT/"assets/tiny_transformer.pt")
    for prompt,target in [("我喜欢喝","我喜欢喝茶"),("你喜欢喝","你喜欢喝牛奶")]:
        text,trace=generate(trained,prompt)
        assert text==target,(prompt,text)
        assert trace[-1]["token"]=="<eos>" and len(trace)==2
        assert [row["input_shape"] for row in trace]==[[1,3],[1,4]]
        assert [row["logits_shape"] for row in trace]==[[1,3,7],[1,4,7]]
        assert trace==report["generations"][prompt]["trace"]
    with torch.inference_mode():
        final_loss=nn.functional.cross_entropy(trained(inputs).reshape(-1,7),targets.reshape(-1)).item()
        assert final_loss<0.01 and abs(final_loss-report["final_loss"])<1e-6
    update=report["first_update"]
    assert abs(update["after"]-(update["before"]-update["lr"]*update["gradient"]))<1e-7
    with tempfile.TemporaryDirectory() as directory:
        file=Path(directory)/"weights.pt"
        save_checkpoint(trained,file)
        restored=load_checkpoint(file)
        with torch.inference_mode():
            torch.testing.assert_close(trained(inputs),restored(inputs),rtol=0,atol=0)
    _,_,_,short_loss=train(steps=20,output=None,verbose=False)
    assert short_loss<report["initial_loss"]/5,short_loss
    print("PASS：Python列表/字典/循环/函数/类、dim/reshape/广播/矩阵运算、")
    print("      FFN与手算、整数ID、目标错位、2743参数、交叉熵、全模型梯度形状、")
    print("      因果性、前缀计算一致性、SGD更新、训练下降、两条生成、EOS、保存加载。")


if __name__=="__main__":main()
