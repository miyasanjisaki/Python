import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

# =========================
# 1. 定义数据集
# =========================
class MorseDataset(Dataset):
    def __init__(self, csv_file):
        """
        假设 CSV 格式：
        col_1, col_2, ..., col_N, label
        前面 N 列是时间序列数据（点/杠信号），最后一列是字母 (0-25)
        """
        df = pd.read_csv(csv_file)
        self.X = df.iloc[:, :-1].values.astype(np.float32)  # 特征
        self.y = df.iloc[:, -1].values.astype(np.int64)     # 标签 (0=A,1=B,...,25=Z)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx]
        x = torch.tensor(x).unsqueeze(-1)  # shape: [seq_len, 1]
        y = torch.tensor(self.y[idx])
        return x, y


# =========================
# 2. 定义模型
# =========================
class MorseLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, num_classes=26):
        super(MorseLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)   # [batch, seq_len, hidden_size]
        out = out[:, -1, :]     # 取最后时间步
        out = self.fc(out)
        return out


# =========================
# 3. 训练函数
# =========================
def train_model(model, train_loader, num_epochs=20, lr=1e-3, device="cpu"):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.to(device)

    for epoch in range(num_epochs):
        total_loss = 0
        correct = 0
        total = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()

        acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss:.4f}, Acc: {acc:.2f}%")

    return model


# =========================
# 4. 主函数
# =========================
if __name__ == "__main__":
    # 参数
    csv_path = "morse_data.csv"   # 你的数据文件
    batch_size = 32
    num_epochs = 30
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 加载数据
    dataset = MorseDataset(csv_path)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 定义模型
    model = MorseLSTM()

    # 训练
    model = train_model(model, train_loader, num_epochs=num_epochs, device=device)

    # 保存模型
    torch.save(model.state_dict(), "morse_lstm.pth")
    print("✅ 模型已保存到 morse_lstm.pth")

    # =========================
    # 5. 测试推理
    # =========================
    model.load_state_dict(torch.load("morse_lstm.pth"))
    model.eval()

    # 随机拿一个样本测试
    X, y = dataset[0]
    with torch.no_grad():
        X = X.unsqueeze(0).to(device)   # 加 batch 维度
        outputs = model(X)
        _, predicted = torch.max(outputs.data, 1)

    print(f"真实字母: {chr(y + ord('A'))}")
    print(f"预测字母: {chr(predicted.item() + ord('A'))}")
