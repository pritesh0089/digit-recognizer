import torch
import torch.nn as nn
import torch.nn.functional as F

class LogisticRegression(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(28*28, 10)
    def forward(self, x):
        return self.fc(x.view(x.size(0), -1))

class MLP2x512(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 10),
        )
    def forward(self, x): return self.net(x)

class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.down  = None
        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.down is not None: identity = self.down(identity)
        return F.relu(out + identity, inplace=True)

class DigitResSmall(nn.Module):
    def __init__(self, num_classes=10, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.b1_1 = BasicBlock(32, 32); self.b1_2 = BasicBlock(32, 32)
        self.ds1  = BasicBlock(32, 64, stride=2)
        self.b2_1 = BasicBlock(64, 64); self.b2_2 = BasicBlock(64, 64)
        self.ds2  = BasicBlock(64, 128, stride=2)
        self.b3_1 = BasicBlock(128, 128); self.b3_2 = BasicBlock(128, 128)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, num_classes))
    def forward(self, x):
        x = F.pad(x, (2,2,2,2))
        x = self.stem(x)
        x = self.b1_1(x); x = self.b1_2(x)
        x = self.ds1(x)
        x = self.b2_1(x); x = self.b2_2(x)
        x = self.ds2(x)
        x = self.b3_1(x); x = self.b3_2(x)
        return self.head(x)
