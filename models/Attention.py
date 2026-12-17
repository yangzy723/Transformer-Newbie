
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# ==========================================
# 1. Hyperparameters
# ==========================================

N_KEYS = 8
N_VALUES = 10
N_PAIRS = 4

D_MODEL = 32

batch_size = 128
steps = 1500
lr = 1e-3

# ==========================================
# 2. Generate Dataset
# ==========================================

def make_batch(B):

    # Select 4 distinct keys
    keys = torch.rand(
        B, N_KEYS, device=device
    ).argsort(dim=1)[:, :N_PAIRS]

    # Random values for each key
    values = torch.randint(
        N_VALUES,
        (B, N_PAIRS),
        device=device
    )

    # Randomly select one key to query
    idx = torch.randint(
        N_PAIRS,
        (B, 1),
        device=device
    )

    query = keys.gather(1, idx)

    # Correct answer
    target = values.gather(1, idx).squeeze(1)

    # Append query
    key_ids = torch.cat(
        [keys, query],
        dim=1
    )

    # Append empty value
    value_ids = torch.cat(
        [values, torch.full_like(query, N_VALUES)],
        dim=1
    )

    return key_ids, value_ids, target


# ==========================================
# 3. Self-Attention
# ==========================================

class SelfAttention(nn.Module):

    def __init__(self, d_model):

        super().__init__()

        self.q_proj = nn.Linear(
            d_model, d_model, bias=False
        )

        self.k_proj = nn.Linear(
            d_model, d_model, bias=False
        )

        self.v_proj = nn.Linear(
            d_model, d_model, bias=False
        )

    def forward(self, x):

        # Input: [B, T, D]

        # Generate Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Q, K, V: [B, T, D]

        # Calculate attention scores
        scores = q @ k.transpose(-2, -1)

        # [B, T, D] @ [B, D, T]
        # -> [B, T, T]

        scores = scores / math.sqrt(q.size(-1))

        # Normalize attention scores
        attn = torch.softmax(scores, dim=-1)

        # Weighted sum of values
        out = attn @ v

        # [B, T, T] @ [B, T, D]
        # -> [B, T, D]

        return out, attn


# ==========================================
# 4. Complete Attention Model
# ==========================================

class RecallModel(nn.Module):

    def __init__(self):

        super().__init__()

        # Key embedding
        self.key_emb = nn.Embedding(
            N_KEYS,
            D_MODEL // 2
        )

        # Value embedding
        self.value_emb = nn.Embedding(
            N_VALUES + 1,
            D_MODEL // 2
        )

        self.attention = SelfAttention(D_MODEL)

        # Classification head
        self.fc = nn.Linear(
            D_MODEL,
            N_VALUES
        )

    def forward(self, key_ids, value_ids):

        # [B, T] -> [B, T, 16]
        key_emb = self.key_emb(key_ids)
        value_emb = self.value_emb(value_ids)

        # Concatenate key and value embeddings
        x = torch.cat(
            [key_emb, value_emb],
            dim=-1
        )

        # x: [B, T, 32]

        # Self-Attention
        x, attn = self.attention(x)

        # Extract the last token (query)
        x = x[:, -1, :]

        # x: [B, 32]

        # Predict the corresponding value
        logits = self.fc(x)

        # logits: [B, 10]

        return logits, attn


# ==========================================
# 5. Model, Loss and Optimizer
# ==========================================

model = RecallModel().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr
)

print("Device:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

num_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Parameters:", num_params)
print(model)


# ==========================================
# 6. Evaluation
# ==========================================

@torch.no_grad()
def evaluate(B=2048):

    model.eval()

    keys, values, target = make_batch(B)

    logits, _ = model(keys, values)

    loss = criterion(logits, target)

    pred = logits.argmax(dim=-1)

    accuracy = (
        pred == target
    ).float().mean().item()

    return loss.item(), accuracy


# ==========================================
# 7. Training Loop
# ==========================================

if device == "cuda":
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

start = time.perf_counter()

for step in range(1, steps + 1):

    model.train()

    keys, values, target = make_batch(
        batch_size
    )

    optimizer.zero_grad(set_to_none=True)

    # Forward
    logits, attn = model(keys, values)

    # Loss
    loss = criterion(logits, target)

    # Backward
    loss.backward()

    # Update parameters
    optimizer.step()

    if step % 100 == 0:

        test_loss, accuracy = evaluate()

        print(
            f"Step {step:4d}/{steps} | "
            f"Train Loss: {loss.item():.6f} | "
            f"Test Loss: {test_loss:.6f} | "
            f"Accuracy: {accuracy:.2%}"
        )

if device == "cuda":
    torch.cuda.synchronize()

elapsed = time.perf_counter() - start

print("\n===== Training Statistics =====")
print(f"Training Time: {elapsed:.4f}s")

print(
    f"End-to-end Throughput: "
    f"{steps * batch_size / elapsed:.2f} samples/s"
)

if device == "cuda":

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**2
    )

    print(
        f"Peak GPU Memory: {peak_memory:.2f} MiB"
    )


# ==========================================
# 8. Inference
# ==========================================

model.eval()

with torch.no_grad():

    # A = 3
    # B = 7
    # C = 2
    # D = 9
    # Query: B

    keys = torch.tensor(
        [[0, 1, 2, 3, 1]],
        device=device
    )

    values = torch.tensor(
        [[3, 7, 2, 9, 10]],
        device=device
    )

    logits, attn = model(keys, values)

    pred = logits.argmax(dim=-1)

    torch.set_printoptions(
        precision=4,
        sci_mode=False
    )

    print("\n===== Inference =====")

    print("Keys:", keys.cpu())
    print("Values:", values.cpu())

    print("Expected:", 7)
    print("Prediction:", pred.item())

    print("\nLogits:")
    print(logits.cpu())

    print("\nAttention Matrix:")
    print(attn[0].cpu())

    print("\nQuery Attention Weights:")
    print(attn[0, -1].cpu())

    print("\nAttention Weight Sum:")
    print(attn[0, -1].sum().item())


# ==========================================
# 9. Save Model
# ==========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
torch.save(
    model.state_dict(),
    OUTPUT_DIR / "attention_model.pt"
)

print("\nTraining finished.")
