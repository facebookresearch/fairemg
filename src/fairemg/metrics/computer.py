# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
from abc import ABC, abstractmethod
from pathlib import Path

import torch
from torch import distributed as dist

from fairemg.data.qwerty.tokenizer import CharacterSet, CTCGreedyDecoder
from fairemg.metrics.base import Metric
from fairemg.metrics.cer import CER
from fairemg.metrics.error_rate import ErrorRateMetric
from fairemg.metrics.loss import Loss
from fairemg.utils.dist import get_rank


class BaseMetricComputer(ABC):
    def __init__(self, torch_device: torch.device, metrics: dict[str, Metric]):
        self.torch_device = torch_device
        self.metrics = metrics

    @abstractmethod
    def update(self, *args, **kwargs):
        pass

    def sync_across_processes(self):
        if dist.is_initialized():
            tensors = self.map_values_to_tensor()
            tensor_to_aggregate = torch.cat(list(tensors.values())).to(
                self.torch_device
            )
            dist.all_reduce(tensor_to_aggregate, op=dist.ReduceOp.SUM)
            self.set_values_from_tensor(tensors, tensor_to_aggregate)

    def __repr__(self) -> str:
        data = data = {
            name: metric.tensors_to_track for name, metric in self.metrics.items()
        }
        return json.dumps(data, indent=4)

    def reset(self):
        for metric in list(self.metrics.values()):
            metric.reset()

    def compute(self) -> dict[str, float]:
        metric_results = {}
        for name, metric in self.metrics.items():
            result = metric.compute()
            if isinstance(result, dict):
                for sub_name, sub_result in result.items():
                    metric_results[f"{name}_{sub_name}"] = sub_result
            elif isinstance(result, float):
                metric_results[name] = result
            else:
                raise ValueError(
                    f"Metric {name} returned an unsupported type {type(result)}"
                )
        return metric_results

    def map_values_to_tensor(self) -> dict[str, torch.Tensor]:
        return {
            name: metric.map_values_to_tensor() for name, metric in self.metrics.items()
        }

    def set_values_from_tensor(self, tensors, tensor_to_aggregate):
        start_index = 0
        for tensor_name in tensors:
            end_index = start_index + tensors[tensor_name].shape[0]
            self.metrics[tensor_name].set_values_from_tensor(
                tensor_to_aggregate[start_index:end_index]
            )
            start_index = end_index


class QwertyEvalMetricComputer(BaseMetricComputer):
    def __init__(
        self,
        tokenizer: CharacterSet,
        torch_device: torch.device,
        output_dir: Path,
        dump_eval_pred_batches: int,
    ):
        metrics = {
            "cer": CER(),
            "loss": Loss(),
        }
        super().__init__(torch_device, metrics)

        self.output_dir = output_dir
        self.dump_eval_pred_batches = dump_eval_pred_batches

        # Load decoder
        self.decoder = CTCGreedyDecoder(_charset=tokenizer)

    @classmethod
    def build(
        cls,
        tokenizer: CharacterSet,
        torch_device: torch.device,
        output_dir: Path,
        dump_eval_pred_batches: int,
    ) -> "QwertyEvalMetricComputer":
        return cls(
            tokenizer=tokenizer,
            torch_device=torch_device,
            output_dir=output_dir,
            dump_eval_pred_batches=dump_eval_pred_batches,
        )

    def update(
        self,
        prediction_logits: torch.Tensor,  # (batch_size, T, vocab_size)
        label_ids: torch.Tensor,  # (batch_size, T)
        avg_loss: float,
        loss_components: dict[str, torch.Tensor],
        metric_key_prefix: str,
        global_step: int,
        eval_step: int,
    ):

        # Compute lengths (for now just equal to number of time steps)
        B, T_pred, _ = prediction_logits.shape
        _, T_label = label_ids.shape
        prediction_lengths = T_pred * torch.ones((B,), dtype=torch.int64)

        # Decode prediction logits to string
        prediction_str = self.decoder.decode_batch(
            emissions=prediction_logits.to(torch.float32).cpu().numpy(),
            emission_lengths=prediction_lengths.cpu().numpy(),
        )

        # Covert labels to string
        label_str = [
            self.decoder._charset.labels_to_str(
                _label_ids[_label_ids != self.decoder._charset.null_class]
                .cpu()
                .numpy()  # Remove padding
            )
            for _label_ids in label_ids  # For each sample in batch
        ]

        # Filter out blank labels to avoid CER computation error
        label_str_filtered, prediction_str_filtered = [], []
        for l_str, p_str in zip(label_str, prediction_str):
            if l_str.strip():
                label_str_filtered.append(l_str)
                prediction_str_filtered.append(p_str)

        if not label_str_filtered:  # All labels empty
            return

        if eval_step < self.dump_eval_pred_batches:
            with open(
                f"{self.output_dir}/{metric_key_prefix}_{get_rank()}_preds.txt", "a"
            ) as f:
                for prediction, label in zip(
                    prediction_str_filtered, label_str_filtered
                ):

                    assert isinstance(self.metrics["cer"], ErrorRateMetric)

                    cer_measures = self.metrics[
                        "cer"
                    ].compute_metrics_for_one_example_pair(
                        prediction=prediction, reference=label
                    )

                    f.write(
                        json.dumps(
                            {
                                "global_step": global_step,
                                "eval_step": eval_step,
                                "prediction": prediction,
                                "target": label,
                                "cer": self.metrics["cer"].compute_error_rate(
                                    cer_measures
                                ),
                            }
                        )
                    )
                    f.write("\n")

        self.metrics["cer"].update(
            predictions=prediction_str_filtered, references=label_str_filtered
        )
        self.metrics["loss"].update(
            avg_loss=avg_loss, num_samples=prediction_logits.shape[0]
        )
