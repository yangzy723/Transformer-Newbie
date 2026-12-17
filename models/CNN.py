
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

# ==================================
# 1. Hyperparameters
# ==================================

batch_size = 128
epochs = 5
lr = 1e-3

# ==================================
# 2. Dataset
# ==================================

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

# ==================================
# 3. Model
# ==================================

class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


model = CNN().to(device)

print(model)
print("Device:", device)

num_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Parameters:", num_params)

# ==================================
# 4. Loss and Optimizer
# ==================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr
)

# ==================================
# 5. Training
# ==================================

for epoch in range(epochs):

    model.train()

    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device,
                          dtype=torch.long)

    for x, y in train_loader:

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)

        # Forward
        logits = model(x)

        # Loss
        loss = criterion(logits, y)

        # Backward
        loss.backward()

        # Parameter update
        optimizer.step()

        total_loss += loss.detach() * x.size(0)

        correct += (
            logits.detach().argmax(dim=1) == y
        ).sum()

    avg_loss = total_loss.item() / len(train_dataset)

    accuracy = correct.item() / len(train_dataset)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {avg_loss:.6f} | "
        f"Train Accuracy: {accuracy:.4%}"
    )

# ==================================
# 6. Evaluation
# ==================================

model.eval()

correct = torch.zeros((), device=device,
                      dtype=torch.long)

with torch.no_grad():

    for x, y in test_loader:

        x = x.to(device)
        y = y.to(device)

        logits = model(x)

        pred = logits.argmax(dim=1)

        correct += (pred == y).sum()

test_accuracy = correct.item() / len(test_dataset)

print(f"Test Accuracy: {test_accuracy:.4%}")

# ==================================
# 7. Save
# ==================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
torch.save(
    model.state_dict(),
    OUTPUT_DIR / "mnist_cnn.pt"
)

print("Training finished.")
