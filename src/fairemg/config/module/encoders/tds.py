# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from fairemg.config.module.base import ModuleConfig


@dataclass
class TDSEncoderConfig(ModuleConfig):
    name: str = "tds"

    num_features: int = field(default=768, metadata={"help": "Input features"})
    block_channels: list[int] = field(
        default_factory=lambda: [24, 24, 24, 24],
        metadata={"help": "number of channels per TDS blocks"},
    )
    kernel_width: int = field(
        default=32, metadata={"help": "Convolutional kernel width"}
    )

    def validate(self) -> None:
        pass
