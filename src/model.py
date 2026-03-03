import torch
import torch.nn as nn
import torch.nn.functional as F

class RespiratoryCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(RespiratoryCNN, self).__init__()
        
        # Input: (Batch, 1, 128, 157) if 5s audio at 16k with hop 512
        # Mel-spectrogram shape roughly (128, Time)
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.fc1 = nn.Linear(256, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        
        x = self.global_pool(x)
        x = x.view(x.size(0), -1) # Flatten
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

class RespiratoryCRNN(nn.Module):
    def __init__(self, num_classes=8):
        super(RespiratoryCRNN, self).__init__()
        
        # CNN layers to extract spectral features
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        # After 4 pools of (2,2), input (128, 157) becomes (8, 9)
        # We will treat the temporal dimension (9) as the sequence length
        # Feature size at each time step = 256 channels * 8 frequency bins = 2048
        
        self.rnn_hidden_size = 128
        self.lstm = nn.LSTM(input_size=256 * 8, hidden_size=self.rnn_hidden_size, 
                            num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        
        # Bidirectional LSTM output is 2 * hidden_size
        self.fc = nn.Sequential(
            nn.Linear(self.rnn_hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # Convolutional stages
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        
        # Current shape: (Batch, Channels=256, Freq=8, Time=9)
        # Reshape for RNN: (Batch, Time, Channels * Freq)
        batch, channels, freq, time = x.size()
        x = x.permute(0, 3, 1, 2) # (Batch, Time, Channels, Freq)
        x = x.contiguous().view(batch, time, -1) # (Batch, Time, Channels * Freq)
        
        # RNN stage
        r_out, _ = self.lstm(x) # r_out: (Batch, Time, hidden_size * 2)
        
        # We take the output of the last time step
        last_out = r_out[:, -1, :]
        
        # Classification stage
        out = self.fc(last_out)
        return out

