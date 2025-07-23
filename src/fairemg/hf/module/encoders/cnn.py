# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import math

import torch
import torch.nn as nn

from fairemg.config.module.encoders.cnn import CNNEncoderConfig


class Conv1DLayer(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size, stride):
        super().__init__()

        self.conv = nn.Conv1d(
            in_dim,
            out_dim,
            kernel_size=kernel_size,
            stride=stride,
        )
        self.layer_norm = nn.LayerNorm(
            normalized_shape=out_dim, elementwise_affine=True
        )
        self.activation = nn.ReLU()

    def forward(self, x_bct):
        # Using similar CNN1D as used in feature_extractor in wav2vec2
        x_bct = self.conv(x_bct)

        x_btc = x_bct.transpose(-2, -1)
        x_btc = self.layer_norm(x_btc)
        x_bct = x_btc.transpose(-2, -1)

        x_bct = self.activation(x_bct)

        return x_bct


class CNNEncoder(nn.Module):
    def __init__(self, config: CNNEncoderConfig):
        super(CNNEncoder, self).__init__()

        self.num_conv_layers = len(config.conv_feat_extractor_kernel)
        self._requires_grad = True
        in_dims = (16, *config.conv_feat_extractor_dim[:-1])

        # build conv blocks
        self.conv_layers = nn.ModuleList()
        for i in range(self.num_conv_layers):
            self.conv_layers.append(
                Conv1DLayer(
                    in_dim=in_dims[i],
                    out_dim=config.conv_feat_extractor_dim[i],
                    kernel_size=config.conv_feat_extractor_kernel[i],
                    stride=config.conv_feat_extractor_stride[i],
                )
            )

        for module in self.modules():
            self._init_weights(module)

    def _init_weights(self, module):
        if isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        elif isinstance(module, nn.Conv1d):
            nn.init.kaiming_normal_(module.weight)

            if module.bias is not None:
                k = math.sqrt(
                    module.groups / (module.in_channels * module.kernel_size[0])
                )
                nn.init.uniform_(module.bias, a=-k, b=k)

    def forward(
        self, emg: torch.Tensor, emg_attention_mask: torch.Tensor  # (B, T_input, C)
    ):
        x_bct = emg.transpose(2, 1)  # (B, C, T_input)

        for layer in self.conv_layers:
            x_bct = layer(x_bct)

        x_btc = x_bct.transpose(2, 1)  # (B, T_hidd, C_hidd)

        return x_btc, emg_attention_mask
