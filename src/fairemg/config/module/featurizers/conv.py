# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from omegaconf import MISSING

from fairemg.config.module.base import ModuleConfig
from fairemg.hf.module.wav2vec2.configuration_wav2vec2 import (
    Wav2Vec2Config as HFWav2Vec2Config,
)


@dataclass
class ConvFeaturizerConfig(ModuleConfig):
    name: str = "conv"

    input_channels: int = field(
        default=MISSING,
        metadata={
            "help": "Number of device input channels in the convolutional feature extractor"
        },
    )
    dims: list[int] = field(
        default=MISSING,
        metadata={
            "help": "List of dimensions for each layer in the convolutional feature extractor"
        },
    )
    kernels: list[int] = field(
        default=MISSING,
        metadata={
            "help": "List of kernel sizes for each layer in the convolutional feature extractor"
        },
    )
    strides: list[int] = field(
        default=MISSING,
        metadata={
            "help": "List of strides for each layer in the convolutional feature extractor"
        },
    )
    freeze: bool = field(
        default=False,
        metadata={
            "help": "Whether or not to freeze the convolutional feature extractor. "
            "Doing so may help avoid early gradient explosions (when conducting exact reproducibility tests)"
        },
    )
    norm: str = field(
        default="group",
        metadata={
            "help": "Whether or not to apply GroupNorm after the first convolutional layer or "
            "LayerNorm after all convolutional layers"
        },
    )
    gradient_scale: float = field(
        default=1.0,
        metadata={"help": "How much to scale the gradients for the feature extractor."},
    )

    def validate(self) -> None:
        super().validate()
        assert (
            len(self.dims) == len(self.kernels) == len(self.strides)
        ), "dims, kernels, strides all must be of the same length"
        assert self.norm in ["group", "layer"], "norm must be either 'group' or 'layer'"

    def to_hf_config(self) -> HFWav2Vec2Config:
        return HFWav2Vec2Config(
            feat_extract_gradient_scale=self.gradient_scale,
            feat_extract_norm=self.norm,
            conv_input_dim=self.input_channels,
            conv_dim=self.dims,
            conv_kernel=self.kernels,
            conv_stride=self.strides,
        )
