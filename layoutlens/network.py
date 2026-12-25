"""Full-network fine-tuning for a fused LayoutLens ResNet34 U-Net."""

from copy import deepcopy

import numpy as np
import onnx
import segmentation_models_pytorch as smp
import torch
from onnx import numpy_helper
from torch import nn
from torch.nn import functional as F


def resolve_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this PyTorch environment")
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def convolutions(net, model):
    layers = [layer for layer in net.modules() if isinstance(layer, nn.Conv2d)]
    nodes = [node for node in model.graph.node if node.op_type == "Conv"]
    if len(layers) != len(nodes):
        raise ValueError("Expected a fused ResNet34 U-Net")
    for layer, node in zip(layers, nodes, strict=True):
        if len(node.input) != 3:
            raise ValueError("Expected a bias for each fused convolution")
        yield layer, node.input[1], node.input[2]


def load_network(model):
    net = smp.Unet(encoder_name="resnet34", encoder_weights=None, classes=4)
    # The released graph has folded batch normalization into convolution weights.
    for module in net.modules():
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                setattr(module, name, nn.Identity())
    tensors = {item.name: item for item in model.graph.initializer}
    for layer, weight_name, bias_name in convolutions(net, model):
        weight = numpy_helper.to_array(tensors[weight_name])
        bias = numpy_helper.to_array(tensors[bias_name])
        if weight.shape != tuple(layer.weight.shape) or bias.shape != (
            layer.out_channels,
        ):
            raise ValueError(f"Incompatible convolution: {weight_name}")
        layer.weight = nn.Parameter(torch.from_numpy(weight.copy()))
        layer.bias = nn.Parameter(torch.from_numpy(bias.copy()))
    return net


@torch.no_grad()
def check_logits(net, predictor, probe):
    session = predictor.session
    expected = session.run(None, {session.get_inputs()[0].name: probe})[0]
    actual = deepcopy(net).cpu().eval()(torch.from_numpy(probe)).numpy()
    error = np.abs(actual - expected)
    if not (error.mean() < 1e-4 and error.max() < 0.002):
        raise ValueError(f"ONNX parity check failed (max error {error.max()})")


def write_weights(net, model, path):
    tensors = {item.name: item for item in model.graph.initializer}
    for layer, weight_name, bias_name in convolutions(net, model):
        for name, param in ((weight_name, layer.weight), (bias_name, layer.bias)):
            value = param.detach().cpu().numpy()
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite weights: {name}")
            tensors[name].CopyFrom(numpy_helper.from_array(value, name))
    onnx.checker.check_model(model)
    onnx.save(model, path)


def optimizer_for(net, learning_rate):
    return torch.optim.SGD(
        [
            {"params": net.encoder.parameters(), "lr": learning_rate / 10},
            {"params": net.decoder.parameters()},
            {"params": net.segmentation_head.parameters()},
        ],
        lr=learning_rate,
        momentum=0.9,
        foreach=False,
    )


def train_epoch(net, optimizer, batches, count, epoch, device):
    net.train()
    net.encoder.requires_grad_(epoch > 0)
    weights = torch.tensor([1.0, 2.0, 3.0, 3.0], device=device)
    dice = smp.losses.DiceLoss(mode="multiclass", classes=[1, 2, 3])
    optimizer.zero_grad(set_to_none=True)
    # Align unfreezing with optimizer steps for batches of eight mixed sizes.
    steps = (count + 7) // 8
    for index, batch in enumerate(batches):
        if epoch == 0:
            if index == 8 * (steps // 3):
                net.encoder.layer4.requires_grad_(True)
            if index == 8 * (2 * steps // 3):
                net.encoder.requires_grad_(True)
            if index in (0, 8 * (steps // 3), 8 * (2 * steps // 3)):
                active = sum(p.numel() for p in net.parameters() if p.requires_grad)
                print(
                    f"Sample {index + 1}: {active:,} trainable parameters", flush=True
                )
        image, truth, hard = (torch.from_numpy(a).to(device) for a in batch)
        logits = net(image)
        ce = F.cross_entropy(logits, truth, weight=weights, reduction="none")
        loss = (ce * (1 + 3 * hard)).mean() + dice(logits, truth)
        group_size = min(8, count - index // 8 * 8)
        (loss / group_size).backward()
        if (index + 1) % 8 == 0 or index + 1 == count:
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group["lr"] *= 0.8
