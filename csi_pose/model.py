import torch
from torch import nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if stride == 1 and cin == cout:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x))


class CSIEncoder(nn.Module):
    def __init__(self, in_ch, dim):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU()
        )
        self.blocks = nn.Sequential(
            ResBlock(32, 32, 1),
            ResBlock(32, 64, 2),
            ResBlock(64, 128, 2),
            ResBlock(128, 128, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 2))
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(128 * 8, dim), nn.ReLU())

    def forward(self, x):
        return self.proj(self.pool(self.blocks(self.stem(x))))


class CSIPoseNet(nn.Module):
    def __init__(self, in_ch, dim=256, hidden=128, joints=17):
        super().__init__()
        self.joints = joints
        self.encoder = CSIEncoder(in_ch, dim)
        self.gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, 256), nn.ReLU(), nn.Linear(256, joints * 2)
        )

    def forward(self, x):
        b, t = x.shape[:2]
        feats = self.encoder(x.flatten(0, 1)).view(b, t, -1)
        h, _ = self.gru(feats)
        pose = self.head(h).view(b, t, self.joints, 2)
        return pose - pose[:, :, :1]
