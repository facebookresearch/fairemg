# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from omegaconf import MISSING, SI

from fairemg.config.base import BaseConfig
from fairemg.config.compiler import CompilerConfig
from fairemg.config.module.base import ModuleConfig


@dataclass
class TrainableConfig(BaseConfig):
    """
    This is a base class for all trainable configs. Mainly this is used by Models configs and distiller configs.
    """

    name: str = field(
        default=MISSING,
        metadata={"help": "Trainable name (Classification, CTC, Distillation, etc.)"},
    )


@dataclass
class ModelConfig(TrainableConfig):

    seed: int = field(
        default=SI("${seed.model}"),
        metadata={"help": "Model seed"},
    )
    featurizers: dict[str, ModuleConfig] = field(
        default_factory=lambda: {},
        metadata={"help": "Mapping of device to featurizer config"},
    )
    encoder: ModuleConfig = MISSING
    adapter: ModuleConfig = MISSING
    decoder: ModuleConfig = MISSING

    compiler_config: CompilerConfig = field(
        default=SI("${compiler}"),
    )

    def validate(self) -> None:
        super().validate()
