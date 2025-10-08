import torch
import torch.nn as nn
import torch.optim as optim
import math

seq_length = 50
data_X = []
data_Y = []

for i in range(200):
    start = i / 10.0
    x_seq = [math.sin(start + j * 0.1) for j in range(seq_length)]
    y_seq = math.sin(start + seq_length * 0.1)
    data_X.append(x_seq)
    data_Y.append(y_seq)

X = torch.tensor(data_X, dtype=torch.float32).unsqueeze(-1)
Y = torch.tensor(data_Y, dtype=torch.float32).unsqueeze(-1)

class LSTM(nn.Module):
    def __init__(self, input_size = 1, hidden_size = 128, num_layers = 2, output_size = 1):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(input_size = input_size, hidden_size = hidden_size, num_layers = num_layers, batch_first = True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _= self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out


model = LSTM()
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr = 0.01)


epochs = 300
for epoch in range(epochs):
    optimizer.zero_grad()
    output = model(X)
    loss = criterion(output, Y)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 1 == 0:
        print(f'Epoch {epoch + 1}, Loss: {loss.item():.6f}')

test_seq = torch.tensor([[math.sin(i * 0.1) for i in range(seq_length)]], dtype=torch.float32).unsqueeze(-1)
pred = model(test_seq)
print("预测结果 :", pred.item())

   