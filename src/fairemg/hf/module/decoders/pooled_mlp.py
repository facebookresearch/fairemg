# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torch.nn as nn

from fairemg.config.module.decoders.pooled_mlp import PooledMLPDecoderConfig

ACTIVATION_MAP = {"relu": nn.ReLU}


class PooledMLPDecoder(nn.Module):
    def __init__(self, config: PooledMLPDecoderConfig):
        super().__init__()
        self.config = config

        mlp_components: list[torch.nn.Module] = []
        hidden_dims = self.config.hidden_dims + [self.config.num_classes]
        for i, dim in enumerate(hidden_dims):
            prev_dim = self.config.input_dim if i == 0 else hidden_dims[i - 1]
            mlp_components.append(nn.Linear(prev_dim, dim))
            if (
                i == len(hidden_dims) - 1
                and not self.config.activation_after_last_layer
            ):
                continue
            mlp_components.append(ACTIVATION_MAP[self.config.activation]())

        self.mlp = nn.Sequential(*mlp_components)

    def forward(
        self,
        emg_hidden_states: torch.Tensor,  # (B, T_hidden, hidden_dim)
        emg_hidden_states_attention_mask: torch.Tensor,  # (B, T_hidden)
    ) -> torch.Tensor:  # (B, 1, hidden_dim)
        return self.mlp(emg_hidden_states.mean(dim=1)).unsqueeze(1)
