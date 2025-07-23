# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from fairemg.config.module.decoders.base import BaseDecoderConfig


@dataclass
class LinearDecoderConfig(BaseDecoderConfig):
    name: str = "linear"

    bias: bool = field(
        default=True,
        metadata={"help": "Whether to include bias term"},
    )
    freeze: bool = field(
        default=False,
        metadata={"help": "Whether or not to freeze the linear decoder"},
    )
