"""ResNet50 with BatchNorm folded into the convolutions (eval mode only).

mode="fold"   : folded conv (bias inside cuDNN) + stock PyTorch add_/relu_.
mode="kernel" : folded conv without bias + one custom CUDA epilogue per conv.
"""
import copy

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torchvision.models.resnet import Bottleneck

from thunder_fusion.kernels import ops

MODES = ("fold", "kernel")


class ConvBN(nn.Module):
    def __init__(self, conv, bn, mode, relu=True):
        super().__init__()
        assert mode in MODES, mode
        folded = fuse_conv_bn_eval(conv, bn)  # asserts eval mode; returns a copy with a bias
        self.relu = relu
        self.use_kernel = (mode == "kernel") and relu
        if self.use_kernel:
            self.register_buffer("bias", folded.bias.detach().clone())
            folded.bias = None
        self.conv = folded

    def forward(self, x, residual=None):
        y = self.conv(x)
        if self.use_kernel:
            if residual is None:
                return ops.bias_relu_(y, self.bias)
            return ops.bias_add_relu_(y, self.bias, residual)
        if residual is not None:
            y = y.add_(residual)
        if self.relu:
            y = torch.relu_(y)
        return y


class FusedBottleneck(nn.Module):
    def __init__(self, blk: Bottleneck, mode):
        super().__init__()
        self.c1 = ConvBN(blk.conv1, blk.bn1, mode)
        self.c2 = ConvBN(blk.conv2, blk.bn2, mode)
        self.c3 = ConvBN(blk.conv3, blk.bn3, mode)
        self.down = None
        if blk.downsample is not None:
            self.down = ConvBN(blk.downsample[0], blk.downsample[1], mode, relu=False)

    def forward(self, x):
        identity = x if self.down is None else self.down(x)
        out = self.c2(self.c1(x))
        return self.c3(out, residual=identity)


def build_fused_resnet50(baseline, mode="kernel"):
    model = copy.deepcopy(baseline).eval()
    model.conv1 = ConvBN(model.conv1, model.bn1, mode)
    model.bn1 = nn.Identity()
    model.relu = nn.Identity()
    for name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, name)
        for i, blk in enumerate(layer):
            layer[i] = FusedBottleneck(blk, mode)
    return model
