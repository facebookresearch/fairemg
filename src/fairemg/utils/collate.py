# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torch.nn.functional as F


def pad_and_collate(
    batch: list[torch.Tensor],
    pad_value: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Receives an input EMG or labels batch in the form of a list of tensors. Then
    (1) Pads each tensor to the length of the longest tensor in the batch
    (2) Creates a relevant attention mask for each tensor
    (3) Stacks the padded tensors and attention masks to return
    """
    max_length = max(sample.shape[0] for sample in batch)
    padded_batch: list[torch.Tensor] = []
    attention_mask_batch: list[torch.Tensor] = []
    for sample in batch:  # sample: (length, channels or 1)
        difference = max_length - sample.shape[0]
        padded_sample = F.pad(
            sample, pad=(0, 0, 0, difference), mode="constant", value=pad_value
        )
        sample_attention_mask = F.pad(
            torch.ones(sample.shape[0]), pad=(0, difference), mode="constant", value=0
        ).to(torch.long)
        padded_batch.append(padded_sample)
        attention_mask_batch.append(sample_attention_mask)
    return torch.stack(padded_batch, dim=0), torch.stack(attention_mask_batch, dim=0)
