# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torch.nn as nn

from fairemg.config.module.decoders.linear import LinearDecoderConfig


class LinearDecoder(nn.Module):
    def __init__(self, config: LinearDecoderConfig):
        super().__init__()
        self.config = config

        self.linear = nn.Linear(
            self.config.input_dim, self.config.num_classes, bias=self.config.bias
        )
        self._init_weights()
        if config.freeze:
            self.freeze()

    def _init_weights(self) -> None:
        self.linear.weight.data.normal_(mean=0.0, std=0.02)
        if self.linear.bias is not None:
            self.linear.bias.data.zero_()

    def freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad = False

    def forward(
        self,
        emg_hidden_states: torch.Tensor,  # (B, T_hidden, hidden_dim)
        emg_hidden_states_attention_mask: torch.Tensor,  # (B, T_hidden)
    ) -> torch.Tensor:
        logits = self.linear(emg_hidden_states)

        return logits
