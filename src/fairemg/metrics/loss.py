# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch

from fairemg.metrics.base import Metric


class Loss(Metric):
    def _init_tensors_to_track(self) -> dict[str, torch.Tensor]:
        return {
            "loss": torch.tensor(0, dtype=torch.float),
            "num_samples": torch.tensor(0, dtype=torch.int),
        }

    def compute(self) -> float:
        return (
            self.tensors_to_track["loss"] / self.tensors_to_track["num_samples"]
        ).item()

    def update(self, avg_loss: float, num_samples: int):
        self.tensors_to_track["loss"] += avg_loss * num_samples
        self.tensors_to_track["num_samples"] += num_samples
