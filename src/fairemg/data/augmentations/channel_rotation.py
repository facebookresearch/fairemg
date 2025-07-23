# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import random
from typing import Any

import torch

from fairemg.config.augmentation import ChannelRotationConfig


class ChannelRotation:
    def __init__(self, config: ChannelRotationConfig, seed: int):
        self.min_num_channels = config.min_num_channels
        self.max_num_channels = config.max_num_channels

        self.left_rng = random.Random(seed)
        self.right_rng = random.Random(seed + 1)

    def __call__(self, batch: dict[str, Any]) -> None:
        # batch["emg"] shape is (B, T, C)
        if batch["emg_device"] == "semgrd_two_hands":
            if batch["emg"].shape[2] != 32:
                raise ValueError(
                    f"Expected 32 EMG channels but got {batch['emg'].shape[2]=}"
                )

            left_num_channels_to_rotate = self.left_rng.randint(
                self.min_num_channels,
                self.max_num_channels,
            )  # randint is inclusive
            right_num_channels_to_rotate = self.right_rng.randint(
                self.min_num_channels,
                self.max_num_channels,
            )  # randint is inclusive

            left_hand_emg_rotated = torch.roll(
                batch["emg"][:, :, :16], shifts=left_num_channels_to_rotate, dims=2
            )
            right_hand_emg_rotated = torch.roll(
                batch["emg"][:, :, 16:], shifts=right_num_channels_to_rotate, dims=2
            )
            batch["emg"] = torch.cat(
                [left_hand_emg_rotated, right_hand_emg_rotated], dim=2
            ).contiguous()
        else:
            num_channels_to_rotate = self.left_rng.randint(
                self.min_num_channels,
                self.max_num_channels,
            )  # randint is inclusive
            batch["emg"] = torch.roll(
                batch["emg"], shifts=num_channels_to_rotate, dims=2
            ).contiguous()
