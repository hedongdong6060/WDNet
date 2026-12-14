"""WDNet reconstruction. Equation numbers refer to MICCAI 2025, paper 2468."""
import torch
from torch import nn
import torch.nn.functional as F


class WaveletFusion(nn.Module):
    """Shrink signed LH/HL/HH separately before combining them (Sec. 2.1)."""

    def __init__(self, initial_threshold=0.01):
        super().__init__()
        if initial_threshold <= 0:
            raise ValueError("initial_threshold must be positive")
        value = torch.full((1, 3, 1, 1), float(initial_threshold))
        self.raw_threshold = nn.Parameter(value.expm1().log())

    def forward(self, details):
        if details.ndim != 4 or details.size(1) != 3:
            raise ValueError("Expected signed detail bands [B,3,H,W]")
        threshold = F.softplus(self.raw_threshold)
        shrunk = details.sign() * F.relu(details.abs() - threshold)
        return shrunk.sum(dim=1, keepdim=True)


class BasicBlock(nn.Sequential):
    def __init__(self, channels):
        # Eq. 5 applies BN after the activation.
        super().__init__(
            *[
                layer
                for _ in range(2)
                for layer in (
                    nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                    nn.ReLU(),
                    nn.BatchNorm2d(channels),
                )
            ]
        )


class DoubleBasicBlock(nn.Sequential):
    def __init__(self, channels, transition=False):
        projection = (
            nn.Sequential(
                nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels)
            )
            if transition
            else nn.Identity()
        )
        super().__init__(BasicBlock(channels), BasicBlock(channels), projection)


class Encoder(nn.Module):
    def __init__(self, in_channels, widths):
        super().__init__()
        self.stages = nn.ModuleList()
        for i, width in enumerate(widths):
            stem = (
                nn.Conv2d(in_channels, width, 2, stride=2)
                if i
                else nn.Conv2d(in_channels, width, 3, padding=1)
            )
            self.stages.append(
                nn.Sequential(stem, DoubleBasicBlock(width, transition=i > 0))
            )
            in_channels = width

    def forward(self, x):
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class DiffusionBlock(nn.Module):
    """Discrete DFR (Eq. 3) followed by pooled projection (Eq. 4)."""

    def __init__(
        self,
        in_channels,
        out_channels,
        num_diffusion_steps=4,
        sigma=0.1,
        eval_noise=False,
    ):
        super().__init__()
        if num_diffusion_steps < 1 or sigma < 0:
            raise ValueError("Use at least one step and nonnegative sigma")
        self.sigma = sigma
        self.eval_noise = eval_noise
        self.noise_layers = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(),
            )
            for _ in range(num_diffusion_steps)
        )
        self.global_projection = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_channels, out_channels, 1)
        )
        self.channel_project = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        for layer in self.noise_layers:
            previous = x
            x = layer(previous)
            if self.sigma and (self.training or self.eval_noise):
                x = x + self.sigma * previous.sigmoid() * torch.randn_like(previous)
        # Eq. 4 yields 1x1. Retain a dense path for Fig. 1's pixelwise skips.
        return self.channel_project(x) + self.global_projection(x)


class WaveletDecoder(nn.Module):
    def __init__(
        self, widths, num_classes, branches, steps, sigma, eval_noise, use_diffusion
    ):
        super().__init__()
        self.up = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for i in reversed(range(len(widths))):
            width = widths[i]
            channels = width * branches
            if i < len(widths) - 1:
                self.up.append(nn.ConvTranspose2d(widths[i + 1], width, 2, stride=2))
                channels += width
            if use_diffusion:
                block = DiffusionBlock(channels, width, steps, sigma, eval_noise)
            else:
                block = nn.Sequential(
                    nn.Conv2d(channels, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                )
            self.blocks.append(block)
        self.out_conv = nn.Conv2d(widths[0], num_classes, 1)

    def forward(self, features):
        x = self.blocks[0](features[-1])
        for up, block, skip in zip(self.up, self.blocks[1:], reversed(features[:-1])):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(
                    x, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            x = block(torch.cat((x, skip), dim=1))
        return self.out_conv(x)


class WaveletNet(nn.Module):
    def __init__(
        self,
        in_channels,
        num_classes,
        num_diffusion_steps=4,
        base_channels=64,
        sigma=0.1,
        eval_noise=False,
        initial_threshold=0.01,
        high_branch=True,
        use_diffusion=True,
    ):
        super().__init__()
        widths = [base_channels * 2**i for i in range(5)]
        self.low = Encoder(in_channels, widths)
        self.high = Encoder(1, widths) if high_branch else None
        self.fusion = WaveletFusion(initial_threshold) if high_branch else None
        self.decoder = WaveletDecoder(
            widths,
            num_classes,
            2 if high_branch else 1,
            num_diffusion_steps,
            sigma,
            eval_noise,
            use_diffusion,
        )

    def forward(self, low, details):
        features = self.low(low)
        if self.high is not None:
            high = self.high(self.fusion(details))
            features = [torch.cat((a, b), dim=1) for a, b in zip(features, high)]
        return self.decoder(features)
