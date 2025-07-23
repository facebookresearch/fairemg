# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from omegaconf import MISSING

from fairemg.config.module.base import ModuleConfig
from fairemg.hf.module.wav2vec2.configuration_wav2vec2 import (
    Wav2Vec2Config as HFWav2Vec2Config,
)


@dataclass
class Wav2Vec2EncoderConfig(ModuleConfig):
    name: str = "wav2vec2"

    input_feat_dim: int = field(
        default=MISSING,
        metadata={"help": "Feature input dimension to the wav2vec2 encoder"},
    )
    feat_projection_dim: int = field(
        default=MISSING,
        metadata={"help": "Dimension to project the input to the wav2vec2 encoder"},
    )
    freeze_feat_projection: bool = field(
        default=False,
        metadata={
            "help": "Whether or not to freeze the feature projection submodule. "
        },
    )

    mask_time_prob: float = field(
        default=0.0,
        metadata={
            "help": "Percentage (between 0 and 1) of all feature vectors (output of the convolutional feature extractor) "
            "along the time axis which will be masked. Note: actual percentage may be less due to overlapping spans."
        },
    )
    mask_time_length: int = field(
        default=0, metadata={"help": "Length of each time mask span."}
    )
    mask_time_min_masks: int = field(default=0, metadata={"help": ""})
    mask_feature_prob: float = field(
        default=0.0,
        metadata={
            "help": "Percentage (between 0 and 1) of all feature vectors (output of the convolutional feature extractor) "
            "along the feature axis which will be masked. Note: actual percentage may be less due to overlapping spans."
        },
    )
    mask_feature_length: int = field(
        default=0, metadata={"help": "Length of each feature mask span."}
    )
    mask_feature_min_masks: int = field(default=0, metadata={"help": ""})

    transformer_num_layers: int = field(
        default=MISSING,
        metadata={"help": "Number of transformer blocks"},
    )
    transformer_num_attention_heads: int = field(
        default=MISSING,
        metadata={"help": "Number of attention heads in each transformer block"},
    )
    transformer_feed_forward_dim: int = field(
        default=MISSING,
        metadata={"help": "Dimension of feed forward layer in each transformer block"},
    )
    freeze_transformer_layers: bool = field(
        default=False,
        metadata={"help": "Whether or not to freeze the transformer layers. "},
    )
    num_transformer_layers_to_unfreeze_from_last: int = field(
        default=0,
        metadata={
            "help": "If `freeze_transformer_layers=True`, then unfreeze the last `num_transformer_layers_to_unfreeze_from_last` transformer layers from the top."
        },
    )

    feat_projection_dropout: float = field(
        default=0.0,
        metadata={
            "help": "Dropout probability for feat projection module of wav2vec2 encoder model."
        },
    )
    transformers_dropout: float = field(
        default=0.0,
        metadata={
            "help": "Dropout probability for various places in the transformer layers. "
            "For the HF version, see hidden_dropout, activation_dropout, attention_dropout fields in "
            "HF's Wav2Vec2Config for more details."
        },
    )
    final_dropout: float = field(
        default=0.0,
        metadata={
            "help": "Dropout probability for output of the whole wav2vec2 encoder model."
        },
    )
    should_use_causal_attention: bool = field(
        default=False,
        metadata={"help": "should use causal attention"},
    )

    def to_hf_config(self) -> HFWav2Vec2Config:
        return HFWav2Vec2Config(
            # HF's Wav2Vec2Model looks conv_dim[-1] to find the
            # dimension of the features. Since we have now separated
            # the conv feature extractor from the rest of the model,
            # we need to pass this information through via a
            # dummy conv_dim, conv_kernel, conv_stride with this information
            conv_dim=[self.input_feat_dim],
            conv_kernel=[-1],
            conv_stride=[-1],
            hidden_size=self.feat_projection_dim,
            num_hidden_layers=self.transformer_num_layers,
            num_attention_heads=self.transformer_num_attention_heads,
            intermediate_size=self.transformer_feed_forward_dim,
            feat_proj_dropout=self.feat_projection_dropout,
            attention_dropout=self.transformers_dropout,
            hidden_dropout=self.transformers_dropout,
            activation_dropout=self.transformers_dropout,
            final_dropout=self.final_dropout,
            layerdrop=0.0,
            is_causal=self.should_use_causal_attention,
            # SSL params
            apply_spec_augment=(self.mask_time_prob > 0 or self.mask_feature_prob > 0),
            mask_time_prob=self.mask_time_prob,
            mask_time_length=self.mask_time_length,
            mask_time_min_masks=self.mask_time_min_masks,
            mask_feature_prob=self.mask_feature_prob,
            mask_feature_length=self.mask_feature_length,
            mask_feature_min_mask=self.mask_feature_min_masks,
            num_negatives=0,
            diversity_loss_weight=0.0,
        )
