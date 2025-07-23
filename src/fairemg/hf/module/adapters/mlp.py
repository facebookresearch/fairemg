# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torch.nn as nn

from fairemg.config.module.adapters.mlp import MLPAdapterConfig

ACTIVATION_MAP = {"relu": nn.ReLU}


class MLPAdapter(nn.Module):
    def __init__(self, config: MLPAdapterConfig):
        super().__init__()
        self.config = config

        mlp_components: list[torch.nn.Module] = []
        for i, dim in enumerate(self.config.hidden_dims):
            prev_dim = (
                self.config.input_dim if i == 0 else self.config.hidden_dims[i - 1]
            )
            mlp_components.append(nn.Linear(prev_dim, dim))
            if (
                i == len(self.config.hidden_dims) - 1
                and not self.config.activation_after_last_layer
            ):
                continue
            mlp_components.append(ACTIVATION_MAP[self.config.activation]())

        self.mlp = nn.Sequential(*mlp_components)

    def forward(
        self,
        emg_hidden_states: torch.Tensor,  # (B, T_hidden, hidden_dim)
        emg_hidden_states_attention_mask: torch.Tensor,  # (B, T_hidden)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mlp(emg_hidden_states), emg_hidden_states_attention_mask
