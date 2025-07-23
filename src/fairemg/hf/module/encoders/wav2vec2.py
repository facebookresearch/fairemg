# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torch.nn as nn

from fairemg.config.module.encoders.wav2vec2 import Wav2Vec2EncoderConfig
from fairemg.hf.module.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model as Wav2Vec2Model


class Wav2Vec2EncoderHF(nn.Module):
    def __init__(self, config: Wav2Vec2EncoderConfig):
        super().__init__()
        self.hf_config = config.to_hf_config()

        self.wav2vec2 = Wav2Vec2Model(self.hf_config)
        self.dropout = nn.Dropout(self.hf_config.final_dropout)
        if config.freeze_feat_projection:
            self.freeze_feature_projection()
        if config.freeze_transformer_layers:
            self.freeze_transformer_layers()
        if config.num_transformer_layers_to_unfreeze_from_last > 0:
            self.set_num_transformer_layers_to_unfreeze_from_last(
                num_transformer_layers=config.num_transformer_layers_to_unfreeze_from_last
            )

    def set_num_transformer_layers_to_unfreeze_from_last(
        self, num_transformer_layers: int
    ) -> None:
        """
        If num_transformer_layers > 0, the last num_transformer_layers layer blocks will be fine-tuned.
        """
        # Get the total number of transformer layers via the 'layers' submodule
        num_layers = len(self.wav2vec2.encoder.layers)
        # Make sure num_transformer_layers does not exceed the total number of layers
        assert num_transformer_layers <= num_layers

        for i in range(-num_transformer_layers, 0, 1):
            for param in self.wav2vec2.encoder.layers[i].parameters():
                param.requires_grad = True

    def freeze_feature_projection(self) -> None:
        """
        This function disables the gradient computation for the feature projection submodule.
        """
        for param in self.wav2vec2.feature_projection.parameters():
            param.requires_grad = False

    def freeze_transformer_layers(self) -> None:
        """
        This function disables the gradient computation for all transformer submodules of wav2vec2.
        """
        for param in self.wav2vec2.encoder.parameters():
            param.requires_grad = False

    def forward(
        self,
        features: torch.Tensor,  # (B, T_hidden, hidden_dim)
        features_attention_mask: torch.Tensor,  # (B, T_hidden)
        mask_time_indices: torch.BoolTensor | None = None,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor
    ]:  # (B, T_hidden, hidden_dim), (B, T_hidden), (B, T_hidden, feature_dim)
        outputs = self.wav2vec2(
            features=features,
            attention_mask=features_attention_mask,
            mask_time_indices=mask_time_indices,
            output_attentions=False,
            return_dict=True,
        )

        hidden_states = outputs["last_hidden_state"]  # (B, T_hidden, hidden_dim)
        hidden_states = self.dropout(hidden_states)  # (B, T_hidden, hidden_dim)
        normalized_features = outputs["extract_features"]  # (B, T_hidden, feature_dim)

        return hidden_states, features_attention_mask, normalized_features
