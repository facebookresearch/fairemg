# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torch.nn as nn

from fairemg.config.module.featurizers.conv import ConvFeaturizerConfig
from fairemg.hf.module.wav2vec2.modeling_wav2vec2 import Wav2Vec2FeatureEncoder


class ConvFeaturizerHF(nn.Module):
    def __init__(self, config: ConvFeaturizerConfig):
        super().__init__()
        self.hf_config = config.to_hf_config()

        self.feat_extractor = Wav2Vec2FeatureEncoder(self.hf_config)
        if config.freeze:
            self.freeze()

    def freeze(self) -> None:
        self.feat_extractor._freeze_parameters()

    def forward(
        self,
        emg: torch.Tensor,  # (B, T_input, C)
        emg_attention_mask: torch.Tensor,  # (B, T_input)
    ) -> tuple[torch.Tensor, torch.Tensor]:  # (B, T_hidden, hidden_dim), (B, T_hidden)
        features = self.feat_extractor(input_values=emg)  # (B, hidden_dim, T_hidden)
        features = features.transpose(1, 2)  # (B, T_hidden, hidden_dim)

        if emg_attention_mask is not None:
            features_attention_mask = (
                self.feat_extractor._get_feature_vector_attention_mask(
                    features.shape[1], emg_attention_mask, add_adapter=False
                )
            )
        else:
            features_attention_mask = None

        return features, features_attention_mask
