"""第五课的小型因果 Transformer：CPU 可运行，无需下载模型或语料。"""
import re

import torch
from torch import nn


VOCAB = ["我", "你", "喜欢", "喝", "茶", "牛奶", "<eos>"]
TOKEN_TO_ID = {token: i for i, token in enumerate(VOCAB)}
EOS_ID = TOKEN_TO_ID["<eos>"]
CONFIG = dict(vocab_size=len(VOCAB), width=16, heads=2, hidden=32, max_length=16)
SEED = 7


def encode(text):
    """固定课堂词表，优先匹配较长 token；这不是第二课的 BPE。"""
    pattern = "|".join(re.escape(t) for t in sorted(VOCAB, key=len, reverse=True))
    tokens = re.findall(pattern, text)
    if "".join(tokens) != text:
        raise ValueError(f"文本含有课堂词表以外的内容：{text!r}")
    return [TOKEN_TO_ID[token] for token in tokens]


def decode(ids):
    return "".join(VOCAB[int(i)] for i in ids if int(i) != EOS_ID)


def training_batch():
    sentences = ["我喜欢喝茶<eos>", "你喜欢喝牛奶<eos>"]
    full = torch.tensor([encode(text) for text in sentences], dtype=torch.long)
    return full[:, :-1], full[:, 1:]


class Block(nn.Module):
    def __init__(self, width=16, heads=2, hidden=32):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, width))

    def forward(self, x):
        length = x.shape[1]
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1)
        u = self.norm1(x)
        context, _ = self.attention(u, u, u, attn_mask=mask, need_weights=False)
        h = x + context
        return h + self.ffn(self.norm2(h))


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size=7, width=16, heads=2, hidden=32, max_length=16):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(max_length, width)
        self.block = Block(width, heads, hidden)
        self.norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab_size)

    def forward(self, ids):
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        x = self.block(x)
        return self.lm_head(self.norm(x))


def new_model():
    torch.manual_seed(SEED)
    return TinyTransformer(**CONFIG)


@torch.inference_mode()
def generate(model, text, max_new_tokens=8):
    """单条输入的贪心解码；完整前缀重算，便于观察数据流。"""
    model.eval()
    prompt = encode(text)
    if not prompt:
        raise ValueError("请输入至少一个课堂 token")
    ids = torch.tensor([prompt], dtype=torch.long)
    trace = []
    for _ in range(max_new_tokens):
        if ids.shape[1] >= model.position_embedding.num_embeddings:
            break
        logits = model(ids)
        probabilities = logits[:, -1, :].softmax(dim=-1)
        next_id = probabilities.argmax(dim=-1, keepdim=True)
        index = next_id.item()
        trace.append(dict(prefix=decode(ids[0]), token=VOCAB[index],
                          probability=probabilities[0, index].item(),
                          input_shape=list(ids.shape), logits_shape=list(logits.shape)))
        ids = torch.cat([ids, next_id], dim=1)
        if index == EOS_ID:
            break
    return decode(ids[0]), trace


def save_checkpoint(model, path):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config=CONFIG, vocab=VOCAB, state_dict=model.state_dict()), path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["vocab"] != VOCAB:
        raise ValueError("权重文件与课堂词表不匹配")
    model = TinyTransformer(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model
