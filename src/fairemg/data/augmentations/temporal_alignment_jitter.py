# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import random
from typing import Any

import torch

from fairemg.config.augmentation import TemporalAlignmentJitterConfig


class TemporalAlignmentJitter:
    def __init__(self, config: TemporalAlignmentJitterConfig, seed: int):
        self.max_offset = config.max_offset

        self.rng = random.Random(seed)

    def __call__(self, batch: dict[str, Any]) -> None:
        if batch["emg_device"] != "semgrd_two_hands":
            raise ValueError("This augmentation can only be applied to two-handed data")
        if not torch.equal(
            batch["emg_attention_mask"], torch.ones_like(batch["emg_attention_mask"])
        ):
            raise ValueError("Attention mask is not a dummy one")

        left_hand_emg = batch["emg"][:, :, :16]
        right_hand_emg = batch["emg"][:, :, 16:]

        offset = self.rng.randint(
            -self.max_offset,
            self.max_offset,
        )  # randint is inclusive

        if offset > 0:
            left_hand_emg = left_hand_emg[:, offset:]
            right_hand_emg = right_hand_emg[:, :-offset]
        if offset < 0:
            left_hand_emg = left_hand_emg[:, :offset]
            right_hand_emg = right_hand_emg[:, -offset:]

        batch["emg"] = torch.cat([left_hand_emg, right_hand_emg], dim=2).contiguous()
        new_emg_shape = batch["emg"].shape
        batch["emg_attention_mask"] = torch.ones(
            new_emg_shape[0], new_emg_shape[1], dtype=torch.long
        )
