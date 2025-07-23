# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from omegaconf import MISSING

from fairemg.config.module.base import ModuleConfig


@dataclass
class CNNEncoderConfig(ModuleConfig):
    name: str = "cnn"

    conv_feat_extractor_dim: list[int] = field(
        default=MISSING,
        metadata={
            "help": "List of dimensions for each layer in the convolutional feature extractor"
        },
    )
    conv_feat_extractor_kernel: list[int] = field(
        default=MISSING,
        metadata={
            "help": "List of kernel sizes for each layer in the convolutional feature extractor"
        },
    )
    conv_feat_extractor_stride: list[int] = field(
        default=MISSING,
        metadata={
            "help": "List of strides for each layer in the convolutional feature extractor"
        },
    )

    def validate(self) -> None:
        assert (
            len(self.conv_feat_extractor_dim)
            == len(self.conv_feat_extractor_kernel)
            == len(self.conv_feat_extractor_stride)
        ), "conv_feat_extractor_dim, conv_feat_extractor_kernel, conv_feat_extractor_stride all must be of the same length"
