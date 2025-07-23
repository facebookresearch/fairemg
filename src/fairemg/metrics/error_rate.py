# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
import torch

from fairemg.metrics.base import Metric


class ErrorRateMetric(Metric):
    def _init_tensors_to_track(self) -> dict[str, torch.Tensor]:
        return {
            "hits": torch.tensor(0, dtype=torch.int),
            "substitutions": torch.tensor(0, dtype=torch.int),
            "deletions": torch.tensor(0, dtype=torch.int),
            "insertions": torch.tensor(0, dtype=torch.int),
            "num_samples": torch.tensor(0, dtype=torch.int),
        }

    def compute_error_rate(self, measures: dict[str, int | float]) -> float:
        incorrect = (
            measures["substitutions"] + measures["deletions"] + measures["insertions"]
        )
        total = measures["substitutions"] + measures["deletions"] + measures["hits"]
        return incorrect / total

    def compute(self) -> float:
        return self.compute_error_rate(
            {key: value.item() for key, value in self.tensors_to_track.items()}
        )

    def update(self, predictions: list[str], references: list[str]):
        for prediction, reference in zip(predictions, references):
            measures = self.compute_metrics_for_one_example_pair(
                prediction=prediction, reference=reference
            )
            for key in self.tensors_to_track.keys():
                if key in measures:
                    self.tensors_to_track[key] += measures[key]
            self.tensors_to_track["num_samples"] += 1

    def compute_metrics_for_one_example_pair(
        self, prediction: str, reference: str
    ) -> dict[str, int | float]:
        raise NotImplementedError()
