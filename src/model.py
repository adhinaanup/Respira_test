import torch
import torch.nn as nn
import torch.nn.functional as F


class RespiratoryCRNN(nn.Module):

    def __init__(self, num_classes=8):
        super(RespiratoryCRNN, self).__init__()

        # CNN
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.pool = nn.MaxPool2d(2, 2)

        # Correct LSTM input
        self.lstm = nn.LSTM(
            input_size=1024,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        # Fully connected
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, num_classes)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x):

        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        b, c, f, t = x.size()

        # reshape for LSTM
        x = x.permute(0, 3, 1, 2)
        x = x.contiguous().view(b, t, -1)

        x, _ = self.lstm(x)

        x = x[:, -1, :]

        x = self.dropout(F.relu(self.fc1(x)))

        x = self.fc2(x)

        return x