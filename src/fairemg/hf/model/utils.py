# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

import torch


@dataclass
class ModelOutput:
    logits: torch.Tensor
    loss: dict[str, torch.Tensor] = field(default_factory=lambda: {})

    @property
    def total_loss(self) -> torch.Tensor:
        return torch.stack([loss for loss in self.loss.values()]).sum()
