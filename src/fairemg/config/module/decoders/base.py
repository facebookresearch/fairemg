# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from omegaconf import MISSING, SI

from fairemg.config.module.base import ModuleConfig


@dataclass
class BaseDecoderConfig(ModuleConfig):
    name: str = "base_decoder"

    input_dim: int = field(
        default=MISSING,
        metadata={"help": "Input dimension of decoder"},
    )
    num_classes: int = field(
        default=SI("${model.num_classes}"),
        metadata={"help": "Output number of classes"},
    )
