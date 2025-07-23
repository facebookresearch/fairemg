# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torch.nn as nn

from fairemg.config.module.decoders.identity import IdentityDecoderConfig


class IdentityDecoder(nn.Module):
    def __init__(self, config: IdentityDecoderConfig):
        super().__init__()
        self.config = config

        self.identity = nn.Identity()

    def forward(
        self,
        emg_hidden_states: torch.Tensor,  # (B, T_hidden, hidden_dim)
        emg_hidden_states_attention_mask: torch.Tensor,  # (B, T_hidden)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.identity(emg_hidden_states), emg_hidden_states_attention_mask
