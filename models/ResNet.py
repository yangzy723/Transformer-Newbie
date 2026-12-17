import torch
import torch.nn as nn
from pathlib import Path

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

torch.manual_seed(42)

# ==========================================
# 1. Hyperparameters
# ==========================================

batch_size = 128
epochs = 5
lr = 1e-3

# ==========================================
# 2. Dataset and DataLoader
# ==========================================

train_dataset = datasets.MNIST(
    root=str(DATA_DIR),
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

test_dataset = datasets.MNIST(
    root=str(DATA_DIR),
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)

# ==========================================
# 3. Residual Block
# ==========================================

class ResidualBlock(nn.Module):

    def __init__(self, in_channels,
                 out_channels, stride=1):

        super().__init__()

        # First convolution
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        # Second convolution
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU()

        # Shortcut branch
        if stride != 1 or in_channels != out_channels:

            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

        else:
            self.shortcut = nn.Identity()

    def forward(self, x):

        # Shortcut branch
        identity = self.shortcut(x)

        # Residual branch
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # Residual connection
        out = out + identity

        out = self.relu(out)

        return out


# ==========================================
# 4. Mini ResNet
# ==========================================

class MiniResNet(nn.Module):

    def __init__(self):
        super().__init__()

        # Initial feature extraction
        self.conv = nn.Conv2d(
            1, 32,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.bn = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()

        # Residual blocks
        self.block1 = ResidualBlock(32, 32)

        self.block2 = ResidualBlock(
            32, 64, stride=2
        )

        self.block3 = ResidualBlock(
            64, 128, stride=2
        )

        # Global average pooling
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Classification layer
        self.fc = nn.Linear(128, 10)

    def forward(self, x):

        # [B, 1, 28, 28]
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        # [B, 32, 28, 28]
        x = self.block1(x)

        # [B, 64, 14, 14]
        x = self.block2(x)

        # [B, 128, 7, 7]
        x = self.block3(x)

        # [B, 128, 1, 1]
        x = self.pool(x)

        # [B, 128]
        x = x.flatten(1)

        # [B, 10]
        x = self.fc(x)

        return x


# ==========================================
# 5. Model, Loss and Optimizer
# ==========================================

model = MiniResNet().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr
)

num_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Device:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Parameters:", num_params)
print(model)

# ==========================================
# 6. Training Function
# ==========================================

def train_one_epoch():

    model.train()

    total_loss = torch.zeros((), device=device)

    correct = torch.zeros(
        (),
        dtype=torch.long,
        device=device
    )

    for x, y in train_loader:

        x = x.to(device)
        y = y.to(device)

        # Clear previous gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward
        logits = model(x)

        # Calculate loss
        loss = criterion(logits, y)

        # Backward
        loss.backward()

        # Update parameters
        optimizer.step()

        # Statistics
        total_loss += loss.detach() * x.size(0)

        pred = logits.detach().argmax(dim=1)

        correct += (pred == y).sum()

    avg_loss = total_loss.item() / len(train_dataset)

    accuracy = correct.item() / len(train_dataset)

    return avg_loss, accuracy


# ==========================================
# 7. Evaluation Function
# ==========================================

@torch.no_grad()
def evaluate():

    model.eval()

    total_loss = torch.zeros((), device=device)

    correct = torch.zeros(
        (),
        dtype=torch.long,
        device=device
    )

    for x, y in test_loader:

        x = x.to(device)
        y = y.to(device)

        logits = model(x)

        loss = criterion(logits, y)

        total_loss += loss * x.size(0)

        pred = logits.argmax(dim=1)

        correct += (pred == y).sum()

    avg_loss = total_loss.item() / len(test_dataset)

    accuracy = correct.item() / len(test_dataset)

    return avg_loss, accuracy


# ==========================================
# 8. Training Loop
# ==========================================

import time

for epoch in range(epochs):

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    train_loss, train_acc = train_one_epoch()

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    throughput = len(train_dataset) / elapsed

    if device == "cuda":
        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )
    else:
        peak_memory = 0

    test_loss, test_acc = evaluate()

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Train Acc: {train_acc:.2%} | "
        f"Test Loss: {test_loss:.6f} | "
        f"Test Acc: {test_acc:.2%}"
    )

    print(
        f"Time: {elapsed:.2f}s | "
        f"Throughput: {throughput:.2f} samples/s | "
        f"Peak GPU Memory: {peak_memory:.2f} MiB"
    )

# ==========================================
# 9. Save Model
# ==========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
torch.save(
    model.state_dict(),
    OUTPUT_DIR / "mnist_resnet.pt"
)

print("Training finished.")
