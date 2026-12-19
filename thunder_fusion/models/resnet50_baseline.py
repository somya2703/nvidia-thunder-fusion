import torch
import torch.nn as nn
import torchvision


def get_resnet50_baseline(device="cuda", seed=0):
    """torchvision ResNet50, eval mode, seeded random weights.

    BatchNorm statistics and affine parameters are randomised so that folding BN
    into the convolutions is a non-trivial transformation that the tests can catch.
    """
    torch.manual_seed(seed)
    model = torchvision.models.resnet50(weights=None)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_(0.0, 0.1)
                m.running_var.uniform_(0.5, 1.5)
                m.weight.uniform_(0.5, 1.5)
                m.bias.normal_(0.0, 0.1)
    return model.eval().to(device)
