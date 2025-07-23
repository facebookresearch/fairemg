# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch


def compute_eos_attention_mask(token_attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Given an attention mask for the padded tokens, return a new mask
    where only the (actual) EOS tokens are set to 1.

    Example:

    * text = [
        ["a", "b"],
        ["a", "b", "c", "d"],
    ]
    * tokens = [
        [<BOS>, 1, 2, <EOS>],
        [<BOS>, 1, 2, 3, 4, <EOS>],
    ]
    * padded batch of tokens = [
        [<BOS>, 1, 2, <EOS>, <EOS>, <EOS>],
        [<BOS>, 1, 2, 3, 4, <EOS>],
    ]
    * token_attention_mask = [
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1,],
    ]
    * eos_attention_mask = [
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 1,],
    ]

    Why do we care about this: We want to scale down the loss corresponding
    to the (prediction of) EOS tokens. The reason is that the EOS tokens are
    present in every prompt and if the prompt length is too short, the model
    overfits and produces <EOS> tokens all the time. We can not get rid of the
    <EOS> token entirely because we want the model to predict when it should
    stop producing tokens.

    """
    # Find indices of last 1 in each row
    last_indices = torch.argmax(token_attention_mask.flip(1), dim=1)

    # Create an array to hold the one-hot encoded values
    one_hot = torch.zeros_like(token_attention_mask)

    # Set 1 at the last index for each row
    one_hot[torch.arange(token_attention_mask.size(0)), last_indices] = 1

    return one_hot.flip(1)
