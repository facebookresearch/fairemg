# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from omegaconf import MISSING

from fairemg.config.base import BaseConfig


@dataclass
class ModuleConfig(BaseConfig):
    name: str = field(default=MISSING, metadata={"help": "Model's name"})

    path_to_initialize_weights: str = field(
        default="",
        metadata={
            "help": "Path to weights file to initialize weights from. If left blank, will initialize from random"
        },
    )
    key_to_select_weights: str = field(
        default="",
        metadata={
            "help": "Base key in weights file state dict where the weights are located. "
            "For example, our models will store weights with state dict keys like "
            "encoder.wav2vec2.feature_extractor.conv_layers.0.conv.weight so "
            "we will need to use the `encoder.` key base to get the encoder weights. Other models may store "
            "weights different key bases or no key bases (in which case this should be an empty string)"
        },
    )
