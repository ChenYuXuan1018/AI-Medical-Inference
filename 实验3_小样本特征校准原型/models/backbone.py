# -*- coding: utf-8 -*-
"""
backbone.py —— 轻量 ResNet12 主干网络

小样本领域常用的 4 残差块结构（参考 ProtoNet / MetaOptNet 中的 ResNet12）：
每个残差块 = 3x3 卷积组 + 短接，块内做 DropBlock 风格的 dropout，
最后全局平均池化输出固定维度的特征向量。
相比标准 ResNet18，参数量更小、更适合端侧与小样本场景。
"""

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """单个残差块：两层 3x3 卷积 + 短接投影。"""

    def __init__(self, in_ch, out_ch, stride=1, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.LeakyReLU(0.1, inplace=True)
        self.dropout = nn.Dropout2d(dropout)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class ResNet12(nn.Module):
    """轻量 ResNet12，输出维度为 feat_dim 的全局池化特征。

    参数:
        in_channels: 输入通道（彩色 3 / 灰度 1）
        feat_dim: 输出特征维度
        channels: 四个残差块的通道数
    """

    def __init__(self, in_channels=3, feat_dim=512,
                 channels=(64, 128, 256, 512), dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.layer1 = self._make_layer(channels[0], channels[0], dropout)
        self.layer2 = self._make_layer(channels[0], channels[1], dropout, stride=2)
        self.layer3 = self._make_layer(channels[1], channels[2], dropout, stride=2)
        self.layer4 = self._make_layer(channels[2], channels[3], dropout, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.feat_dim = feat_dim
        # 投影到统一特征维度，便于原型距离计算
        self.proj = nn.Linear(channels[3], feat_dim)

    @staticmethod
    def _make_layer(in_ch, out_ch, dropout, stride=1):
        return nn.Sequential(
            BasicBlock(in_ch, out_ch, stride=stride, dropout=dropout),
            BasicBlock(out_ch, out_ch, dropout=dropout),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.proj(x)
        return x
