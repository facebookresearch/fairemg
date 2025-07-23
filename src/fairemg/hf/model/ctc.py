# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torch.nn as nn

from fairemg.config.model.ctc import CTCModelConfig
from fairemg.hf.model.base import Model
from fairemg.hf.model.utils import ModelOutput


class CTCModel(Model):
    def __init__(self, config: CTCModelConfig):
        super().__init__(config=config)

        assert isinstance(self.fairemg_config, CTCModelConfig)
        self.blank_token_id = self.fairemg_config.blank_token_id
        self.loss_reduction = self.fairemg_config.loss_reduction
        self.zero_infinity = self.fairemg_config.zero_infinity
        self.num_tokens_to_emit = self.fairemg_config.num_tokens_to_emit

    def forward(
        self,
        emg: torch.Tensor,  # (B, T_input, C)
        emg_attention_mask: torch.Tensor,  # (B, T_input)
        tokens: torch.Tensor,  # (B, T_tokens)
        tokens_attention_mask: torch.Tensor,  # (B, T_tokens)
        emg_device: str,
    ) -> ModelOutput:
        features, features_attention_mask = self.featurizers[emg_device](
            emg=emg, emg_attention_mask=emg_attention_mask
        )  # (B, T_hidden, hidden_dim), (B, T_hidden)
        hidden_states, attention_mask, _ = self.encoder(
            features=features, features_attention_mask=features_attention_mask
        )  # (B, T_hidden, hidden_dim), (B, T_hidden)
        hidden_states, attention_mask = self.adapter(
            emg_hidden_states=hidden_states,
            emg_hidden_states_attention_mask=attention_mask,
        )  # (B, T_hidden, hidden_dim_new), (B, T_hidden)

        if self.num_tokens_to_emit == -1:
            input_for_lm_head = hidden_states
        else:
            input_for_lm_head = hidden_states[:, : self.num_tokens_to_emit, :]

        logits = self.decoder(
            emg_hidden_states=input_for_lm_head,
            emg_hidden_states_attention_mask=attention_mask,
        )  # (B, T_hidden, vocab_size)

        loss: dict[str, torch.Tensor] = {}
        if tokens is not None:
            input_lengths = attention_mask.sum(dim=-1)  # (B,)
            target_lengths = tokens_attention_mask.sum(dim=-1)  # (B,)

            flattened_targets = tokens.masked_select(tokens_attention_mask.bool())

            if self.num_tokens_to_emit != -1:
                input_lengths = input_lengths.clamp(max=self.num_tokens_to_emit)

            log_probs = nn.functional.log_softmax(
                logits, dim=-1, dtype=torch.float32
            ).transpose(
                0, 1
            )  # (T_hidden, B, vocab_size)
            with torch.backends.cudnn.flags(enabled=False):
                loss["ctc"] = nn.functional.ctc_loss(
                    log_probs,  # (T_hidden, B, vocab_size)
                    flattened_targets,
                    input_lengths,  # (B,)
                    target_lengths,  # (B,)
                    blank=self.blank_token_id,
                    reduction=self.loss_reduction,
                    zero_infinity=self.zero_infinity,
                )

        return ModelOutput(
            loss=loss,
            logits=logits,
        )
