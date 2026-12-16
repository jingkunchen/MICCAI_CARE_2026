from __future__ import annotations

from typing import Sequence
from pydoc import locate

import torch
from torch import nn
import torch.nn.functional as F

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


def _as_tuple(value: int | Sequence[int], ndim: int) -> tuple[int, ...]:
    if isinstance(value, int):
        return (value,) * ndim
    return tuple(int(v) for v in value)


def _locate_class(value: object, default: type[nn.Module]) -> type[nn.Module]:
    if isinstance(value, str):
        found = locate(value)
        if found is None:
            found = getattr(nn, value, None)
        if found is None:
            raise ValueError(f"Could not import network class from string: {value}")
        return found
    return value if value is not None else default


class STUNetResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Sequence[int],
        stride: Sequence[int],
        conv_op: type[nn.Module],
        norm_op: type[nn.Module],
        nonlin: type[nn.Module],
    ) -> None:
        super().__init__()
        ndim = len(kernel_size)
        kernel_size = _as_tuple(kernel_size, ndim)
        stride = _as_tuple(stride, ndim)
        padding = tuple(k // 2 for k in kernel_size)

        self.conv1 = conv_op(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)
        self.norm1 = norm_op(out_channels, eps=1e-5, affine=True)
        self.conv2 = conv_op(out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=True)
        self.norm2 = norm_op(out_channels, eps=1e-5, affine=True)
        self.conv3 = conv_op(in_channels, out_channels, 1, stride=stride, padding=0, bias=True)
        self.nonlin = nonlin(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv3(x)
        out = self.nonlin(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.nonlin(out + residual)


class STUNetUpsampleLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale_factor: Sequence[int],
        conv_op: type[nn.Module],
    ) -> None:
        super().__init__()
        self.scale_factor = tuple(int(v) for v in scale_factor)
        self.conv = conv_op(in_channels, out_channels, 1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=self.scale_factor, mode="nearest")
        return self.conv(x)


class STUNetInferenceUNet(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        features_per_stage: Sequence[int],
        kernel_sizes: Sequence[Sequence[int]],
        strides: Sequence[Sequence[int]],
        conv_op: type[nn.Module],
        norm_op: type[nn.Module],
        nonlin: type[nn.Module],
        deep_supervision: bool,
    ) -> None:
        super().__init__()
        self.deep_supervision = deep_supervision

        features = [int(v) for v in features_per_stage]
        self.conv_blocks_context = nn.ModuleList()
        in_features = [input_channels] + features[:-1]
        for in_ch, out_ch, kernel, stride in zip(in_features, features, kernel_sizes, strides):
            self.conv_blocks_context.append(
                nn.Sequential(STUNetResidualBlock(in_ch, out_ch, kernel, stride, conv_op, norm_op, nonlin))
            )

        decoder_in = list(reversed(features[1:]))
        decoder_out = list(reversed(features[:-1]))
        decoder_scales = list(reversed(strides[1:]))
        decoder_kernels = list(reversed(kernel_sizes[:-1]))

        self.upsample_layers = nn.ModuleList()
        self.conv_blocks_localization = nn.ModuleList()
        self.seg_outputs = nn.ModuleList()
        for in_ch, skip_ch, scale, kernel in zip(decoder_in, decoder_out, decoder_scales, decoder_kernels):
            self.upsample_layers.append(STUNetUpsampleLayer(in_ch, skip_ch, scale, conv_op))
            self.conv_blocks_localization.append(
                nn.Sequential(STUNetResidualBlock(skip_ch * 2, skip_ch, kernel, (1,) * len(kernel), conv_op, norm_op, nonlin))
            )
            self.seg_outputs.append(conv_op(skip_ch, output_channels, 1, stride=1, padding=0, bias=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        skips = []
        for block in self.conv_blocks_context:
            x = block(x)
            skips.append(x)

        outputs = []
        for idx, (upsample, block, seg_head) in enumerate(
            zip(self.upsample_layers, self.conv_blocks_localization, self.seg_outputs)
        ):
            x = upsample(x)
            skip = skips[-(idx + 2)]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="nearest")
            x = torch.cat((x, skip), dim=1)
            x = block(x)
            outputs.append(seg_head(x))

        return outputs if self.deep_supervision else outputs[-1]


class STUNetTrainer_base_ft_1000epochs(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(
        architecture_class_name: str,
        arch_init_kwargs: dict,
        arch_init_kwargs_req_import: Sequence[str],
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        del architecture_class_name, arch_init_kwargs_req_import

        conv_op = _locate_class(arch_init_kwargs.get("conv_op"), nn.Conv3d)
        norm_op = _locate_class(arch_init_kwargs.get("norm_op"), nn.InstanceNorm3d)
        nonlin = _locate_class(arch_init_kwargs.get("nonlin"), nn.LeakyReLU)
        features = list(arch_init_kwargs["features_per_stage"])
        if len(features) >= 5:
            # The released STU-Net1000 base checkpoint keeps the high-resolution
            # old-plans layout but uses 512 channels in the deepest stages.
            # nnU-Net's old-plan compatibility path caps these stages at 320,
            # which prevents loading the checkpoint during recovered inference.
            features = [min(int(features[0]) * (2 ** i), 512) for i in range(len(features))]

        return STUNetInferenceUNet(
            input_channels=num_input_channels,
            output_channels=num_output_channels,
            features_per_stage=features,
            kernel_sizes=arch_init_kwargs["kernel_sizes"],
            strides=arch_init_kwargs["strides"],
            conv_op=conv_op,
            norm_op=norm_op,
            nonlin=nonlin,
            deep_supervision=enable_deep_supervision,
        )
