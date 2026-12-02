import torch
from torch import nn
import torch.nn.functional as F


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=4, base_channels=32):
        super().__init__()
        channels = [base_channels * 2 ** i for i in range(5)]
        self.encoder = nn.ModuleList([
            conv_block(a, b) for a, b in zip([in_channels] + channels[:-1], channels)
        ])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([
            nn.ConvTranspose2d(a, b, 2, stride=2)
            for a, b in zip(channels[:0:-1], channels[-2::-1])
        ])
        self.decoder = nn.ModuleList([conv_block(2 * c, c) for c in channels[-2::-1]])
        self.out = nn.Conv2d(channels[0], num_classes, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.encoder):
            x = block(x)
            if i < len(self.encoder) - 1:
                skips.append(x)
                x = self.pool(x)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = block(torch.cat([skip, x], dim=1))
        return self.out(x)
