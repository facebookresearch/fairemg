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
class MLPAdapterConfig(ModuleConfig):
    name: str = "mlp"

    input_dim: int = field(
        default=MISSING,
        metadata={"help": "Input dimension of adapter"},
    )
    hidden_dims: list[int] = field(
        default=MISSING,
        metadata={"help": "List of output dimensions for each MLP layer"},
    )
    activation: str = field(
        default="relu",
        metadata={"help": "Activation function after each MLP layer"},
    )
    activation_after_last_layer: bool = field(
        default=True,
        metadata={
            "help": "Whether or not to include an activation function after the last MLP layer"
        },
    )

    def validate(self) -> None:
        assert self.activation in ("relu")
