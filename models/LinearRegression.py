import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. 构造训练数据
x = torch.randn(1024, 1, device=device)
y = 3 * x + 2

# 2. 定义模型
model = nn.Linear(1, 1).to(device)

# 3. 定义损失函数
criterion = nn.MSELoss()

# 4. 定义优化器
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.01
)

# 5. 训练循环
for step in range(1000):
    optimizer.zero_grad()

    pred = model(x)          # Forward
    loss = criterion(pred, y)
    loss.backward()          # Backward
    optimizer.step()         # Update

    if step % 100 == 0:
        print(step, loss.item())

# 6. 查看训练结果
print(model.weight)
print(model.bias)