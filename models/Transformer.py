
import math
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. Hyperparameters
# ==========================================

torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"

batch_size = 32
block_size = 128
max_iters = 3000

eval_interval = 300
eval_iters = 20

learning_rate = 3e-4

n_embd = 128
n_head = 4
n_layer = 4

dropout = 0.1


# ==========================================
# 2. Dataset
# ==========================================

data_path = ROOT / "data/input.txt"

if not data_path.exists():

    data_path.parent.mkdir(parents=True, exist_ok=True)

    url = (
        "https://raw.githubusercontent.com/"
        "karpathy/char-rnn/master/"
        "data/tinyshakespeare/input.txt"
    )

    print("Downloading dataset...")

    urllib.request.urlretrieve(url, data_path)

text = data_path.read_text(encoding="utf-8")

print("Dataset characters:", len(text))


# ==========================================
# 3. Character-level Tokenizer
# ==========================================

chars = sorted(list(set(text)))

vocab_size = len(chars)

# Character -> Token ID
stoi = {
    ch: i for i, ch in enumerate(chars)
}

# Token ID -> Character
itos = {
    i: ch for i, ch in enumerate(chars)
}


def encode(s):
    return [stoi[ch] for ch in s]


def decode(ids):
    return "".join(itos[i] for i in ids)


print("Vocabulary size:", vocab_size)

# Convert all text into token IDs
data = torch.tensor(
    encode(text),
    dtype=torch.long,
    device=device
)

# 90% training, 10% validation
n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]

if min(len(train_data), len(val_data)) <= block_size:
    raise ValueError("Dataset is too small for block_size")


# ==========================================
# 4. Batch Generation
# ==========================================

def get_batch(split):

    source = (
        train_data if split == "train"
        else val_data
    )

    # Random starting positions
    ix = torch.randint(
        0,
        len(source) - block_size,
        (batch_size,),
        device=device
    )

    offsets = torch.arange(
        block_size,
        device=device
    )

    positions = ix[:, None] + offsets[None, :]

    # Input tokens
    x = source[positions]

    # Target tokens shifted by one
    y = source[positions + 1]

    # x: [B, T]
    # y: [B, T]

    return x, y


# ==========================================
# 5. Multi-Head Causal Self-Attention
# ==========================================

class MultiHeadAttention(nn.Module):

    def __init__(self):

        super().__init__()

        assert n_embd % n_head == 0

        self.n_head = n_head
        self.head_dim = n_embd // n_head

        # Q, K, V projection
        self.q_proj = nn.Linear(
            n_embd, n_embd, bias=False
        )

        self.k_proj = nn.Linear(
            n_embd, n_embd, bias=False
        )

        self.v_proj = nn.Linear(
            n_embd, n_embd, bias=False
        )

        # Output projection
        self.out_proj = nn.Linear(
            n_embd, n_embd
        )

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

        # Lower triangular causal mask
        mask = torch.tril(
            torch.ones(
                block_size,
                block_size,
                dtype=torch.bool
            )
        )

        self.register_buffer("mask", mask)

    def forward(self, x):

        B, T, C = x.shape

        # ----------------------------------
        # 1. Generate Q, K, V
        # ----------------------------------

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # [B, T, C]

        # ----------------------------------
        # 2. Split into multiple heads
        # ----------------------------------

        q = q.reshape(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            B, T, self.n_head, self.head_dim
        ).transpose(1, 2)

        # [B, n_head, T, head_dim]

        # ----------------------------------
        # 3. Q @ K^T
        # ----------------------------------

        scores = q @ k.transpose(-2, -1)

        scores = scores / math.sqrt(
            self.head_dim
        )

        # [B, n_head, T, T]

        # ----------------------------------
        # 4. Apply causal mask
        # ----------------------------------

        scores = scores.masked_fill(
            ~self.mask[:T, :T],
            float("-inf")
        )

        # ----------------------------------
        # 5. Softmax
        # ----------------------------------

        attn = F.softmax(scores, dim=-1)

        attn = self.attn_dropout(attn)

        # ----------------------------------
        # 6. Attention @ V
        # ----------------------------------

        out = attn @ v

        # [B, n_head, T, head_dim]

        # ----------------------------------
        # 7. Merge heads
        # ----------------------------------

        out = out.transpose(1, 2)

        out = out.contiguous().reshape(
            B, T, C
        )

        # [B, T, C]

        # ----------------------------------
        # 8. Output projection
        # ----------------------------------

        out = self.out_proj(out)

        out = self.out_dropout(out)

        return out


# ==========================================
# 6. Feed Forward Network
# ==========================================

class FeedForward(nn.Module):

    def __init__(self):

        super().__init__()

        self.fc1 = nn.Linear(
            n_embd,
            4 * n_embd
        )

        self.gelu = nn.GELU()

        self.fc2 = nn.Linear(
            4 * n_embd,
            n_embd
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        # [B, T, 128] -> [B, T, 512]
        x = self.fc1(x)

        x = self.gelu(x)

        # [B, T, 512] -> [B, T, 128]
        x = self.fc2(x)

        x = self.dropout(x)

        return x


# ==========================================
# 7. Transformer Block
# ==========================================

class TransformerBlock(nn.Module):

    def __init__(self):

        super().__init__()

        self.ln1 = nn.LayerNorm(n_embd)

        self.attention = MultiHeadAttention()

        self.ln2 = nn.LayerNorm(n_embd)

        self.ffn = FeedForward()

    def forward(self, x):

        # Attention + Residual Connection
        x = x + self.attention(self.ln1(x))

        # FFN + Residual Connection
        x = x + self.ffn(self.ln2(x))

        return x


# ==========================================
# 8. Complete GPT Model
# ==========================================

class GPT(nn.Module):

    def __init__(self):

        super().__init__()

        # Token embedding
        self.token_embedding = nn.Embedding(
            vocab_size,
            n_embd
        )

        # Position embedding
        self.position_embedding = nn.Embedding(
            block_size,
            n_embd
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock()
            for _ in range(n_layer)
        ])

        # Final normalization
        self.ln_f = nn.LayerNorm(n_embd)

        # Language modeling head
        self.lm_head = nn.Linear(
            n_embd,
            vocab_size,
            bias=False
        )

        # Initialize parameters
        self.apply(self.init_weights)

    def init_weights(self, module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, idx, targets=None):

        B, T = idx.shape

        assert T <= block_size

        # ----------------------------------
        # 1. Token embedding
        # ----------------------------------

        tok_emb = self.token_embedding(idx)

        # [B, T, C]

        # ----------------------------------
        # 2. Position embedding
        # ----------------------------------

        positions = torch.arange(
            T,
            device=idx.device
        )

        pos_emb = self.position_embedding(
            positions
        )

        # [T, C]

        # ----------------------------------
        # 3. Combine embeddings
        # ----------------------------------

        x = tok_emb + pos_emb

        # [B, T, C]

        # ----------------------------------
        # 4. Transformer blocks
        # ----------------------------------

        for block in self.blocks:

            x = block(x)

        # ----------------------------------
        # 5. Final LayerNorm
        # ----------------------------------

        x = self.ln_f(x)

        # ----------------------------------
        # 6. Language modeling head
        # ----------------------------------

        logits = self.lm_head(x)

        # [B, T, vocab_size]

        # ----------------------------------
        # 7. CrossEntropyLoss
        # ----------------------------------

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

        return logits, loss

    # ======================================
    # Autoregressive Generation
    # ======================================

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None
    ):

        if temperature <= 0:
            raise ValueError("temperature must be positive")

        for _ in range(max_new_tokens):

            # Keep only the latest context
            idx_cond = idx[:, -block_size:]

            # Forward
            logits, _ = self(idx_cond)

            # Only use last token's prediction
            logits = logits[:, -1, :]

            logits = logits / temperature

            # Optional top-k sampling
            if top_k is not None:

                k = min(top_k, logits.size(-1))

                values, _ = torch.topk(
                    logits, k
                )

                logits = logits.masked_fill(
                    logits < values[:, [-1]],
                    float("-inf")
                )

            # Convert logits into probabilities
            probs = F.softmax(
                logits,
                dim=-1
            )

            # Sample next token
            idx_next = torch.multinomial(
                probs,
                num_samples=1
            )

            # Append next token
            idx = torch.cat(
                [idx, idx_next],
                dim=1
            )

        return idx


# ==========================================
# 9. Model and Optimizer
# ==========================================

model = GPT().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

num_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("\n===== Model Information =====")

print("Device:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Parameters:", f"{num_params:,}")

print("Layers:", n_layer)
print("Heads:", n_head)
print("Hidden size:", n_embd)
print("Context length:", block_size)

print(model)


# ==========================================
# 10. Evaluation
# ==========================================

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(
            eval_iters,
            device=device
        )

        for k in range(eval_iters):

            x, y = get_batch(split)

            _, loss = model(x, y)

            losses[k] = loss

        results[split] = losses.mean().item()

    model.train()

    return results


# ==========================================
# 11. Training Loop
# ==========================================

model.train()

if device == "cuda":

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

start_time = time.perf_counter()

for step in range(max_iters):

    # Evaluate periodically
    if step % eval_interval == 0:

        losses = estimate_loss()

        print(
            f"Step {step:5d}/{max_iters} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Val Loss: {losses['val']:.4f}"
        )

    # Generate a training batch
    x, y = get_batch("train")

    # Clear gradients
    optimizer.zero_grad(set_to_none=True)

    # Forward
    logits, loss = model(x, y)

    # Backward
    loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    # Update parameters
    optimizer.step()

if device == "cuda":
    torch.cuda.synchronize()

elapsed = time.perf_counter() - start_time

losses = estimate_loss()

print(
    f"Step {max_iters:5d}/{max_iters} | "
    f"Train Loss: {losses['train']:.4f} | "
    f"Val Loss: {losses['val']:.4f}"
)

print("\n===== Training Statistics =====")

total_tokens = (
    max_iters * batch_size * block_size
)

print("Training tokens:", f"{total_tokens:,}")
print(f"Elapsed: {elapsed:.2f}s")

print(
    f"End-to-end Throughput: "
    f"{total_tokens / elapsed:.2f} tokens/s"
)

if device == "cuda":

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    print(
        f"Peak GPU Memory: "
        f"{peak_memory:.2f} MiB"
    )


# ==========================================
# 12. Text Generation
# ==========================================

model.eval()

prompt = "First Citizen:\n"

if any(ch not in stoi for ch in prompt):
    prompt = chars[0]

context = torch.tensor(
    [encode(prompt)],
    dtype=torch.long,
    device=device
)

generated = model.generate(
    context,
    max_new_tokens=500,
    temperature=0.8,
    top_k=20
)

output = decode(
    generated[0].tolist()
)

print("\n===== Generated Text =====\n")

print(output)


# ==========================================
# 13. Save Checkpoint
# ==========================================

checkpoint = {

    "model_state_dict": model.state_dict(),

    "optimizer_state_dict": optimizer.state_dict(),

    "step": max_iters,

    "chars": chars,

    "config": {
        "vocab_size": vocab_size,
        "block_size": block_size,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_layer": n_layer,
        "dropout": dropout
    }
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
torch.save(
    checkpoint,
    OUTPUT_DIR / "mini_gpt.pt"
)

(OUTPUT_DIR / "generated.txt").write_text(
    output,
    encoding="utf-8"
)

print("\nTraining finished.")
print("Checkpoint saved to", OUTPUT_DIR / "mini_gpt.pt")
