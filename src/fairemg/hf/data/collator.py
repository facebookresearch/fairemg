# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass

import torch

from fairemg.utils.collate import pad_and_collate


@dataclass
class PaddingCollator:
    """
    Data collator that pads and collates EMG batches
    """

    def __call__(
        self, features: list[dict[str, torch.Tensor]]
    ) -> dict[str, torch.Tensor]:
        emg, emg_attention_mask = pad_and_collate(
            [feature["emg"] for feature in features], pad_value=0
        )
        batch = {
            "emg": emg,
            "emg_attention_mask": emg_attention_mask,
        }

        return batch
