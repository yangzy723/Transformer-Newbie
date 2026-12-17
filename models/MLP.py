import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Hyperparameters
batch_size = 128
epochs = 5
lr = 1e-3

# 2. Dataset
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

# 3. DataLoader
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

# 4. Model
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
).to(device)

# 5. Loss and Optimizer
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr
)

# 6. Training
for epoch in range(epochs):

    model.train()
    total_loss = 0.0

    for x, y in train_loader:

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        logits = model(x)

        loss = criterion(logits, y)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * x.size(0)

    avg_loss = total_loss / len(train_dataset)

    # 7. Evaluation
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for x, y in test_loader:

            x = x.to(device)
            y = y.to(device)

            logits = model(x)

            pred = logits.argmax(dim=1)

            correct += (pred == y).sum().item()
            total += y.size(0)

    accuracy = correct / total

    print(
        f"Epoch {epoch + 1}/{epochs}, "
        f"Loss: {avg_loss:.6f}, "
        f"Accuracy: {accuracy:.4%}"
    )

# 8. Save model
torch.save(model.state_dict(), "mnist_mlp.pt")

print("Training finished.")