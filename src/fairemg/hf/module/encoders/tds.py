# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
from torch import nn

from fairemg.config.module.encoders.tds import TDSEncoderConfig


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (N, T, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (N, T, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
            padding="same",
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        N, T_in, C = inputs.shape  # NTC

        # NTC -> NCT -> NcwT
        x = inputs.movedim(1, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 1)  # NcwT -> NCT -> NTC

        # Skip connection after downsampling
        # T_out = x.shape[1]
        x = (
            x + inputs
        )  # [:,-T_out:] # No need to subsample because of the conv 'same' padding

        # Layer norm over C
        return self.layer_norm(x)  # NTC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (N, T, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # NTC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # NTC


class TDSEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    This implementation is taken from the `emg2qwerty` repository and adapted to
    the pipeline. Main changes are:
    * Changed dimension ordering from TNC to NTC
    * Changes the convolutional layers in the arch to be 'same' padding to
    better fit with the CTC pipeline adapted to transformer encoders

    Args:
        num_features (int): ``num_features`` for an input of shape
            (N, T, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(self, config: TDSEncoderConfig) -> None:
        super().__init__()

        assert len(config.block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in config.block_channels:
            assert (
                config.num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(
                        channels, config.num_features // channels, config.kernel_width
                    ),
                    TDSFullyConnectedBlock(config.num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(
        self,
        features,
        features_attention_mask,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        out = self.tds_conv_blocks(features)
        return out, features_attention_mask, None  # (N, T, num_features)
