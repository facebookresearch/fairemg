# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import random
from typing import Any

import torch

from fairemg.config.dataset.qwerty import QwertyDatasetConfig
from fairemg.data.sharded_dataset.sharded_dataset import ShardedMappedDataset

QWERTY_DUMMY_DATA = "qwerty_dummy_data"
QWERTY_DUMMY_DATA_CONFIG = {
    QWERTY_DUMMY_DATA: {
        "emg_window_duration": 2.0,
        "emg_stride_duration": 2.0,
        "num_shards": 2,
        "shard_batch_size": 32,
    }
}


class QwertyMappedDataset(ShardedMappedDataset):
    def __init__(
        self,
        dataset_cfg: QwertyDatasetConfig,
        batch_size: int,
        cache: bool = False,
    ):
        is_dummy = dataset_cfg.corpus_ids == [QWERTY_DUMMY_DATA]
        super().__init__(
            dataset_cfg=dataset_cfg,
            batch_size=batch_size,
            cache=cache,
            is_dummy=is_dummy,
        )
        self.emg_window_duration = self.filter_components()["emg_window_duration"]
        self.emg_stride_duration = self.filter_components()["emg_stride_duration"]
        if is_dummy:
            self.num_shards = QWERTY_DUMMY_DATA_CONFIG[QWERTY_DUMMY_DATA]["num_shards"]
            self.batches_per_shard = (
                QWERTY_DUMMY_DATA_CONFIG[QWERTY_DUMMY_DATA]["shard_batch_size"]  # type: ignore [operator]
                // self.batch_size
            )

    def filter_components(self) -> dict[str, Any]:
        assert isinstance(self.dataset_cfg, QwertyDatasetConfig)
        return {
            "emg_window_duration": self.dataset_cfg.filter_config.emg_window_duration,
            "emg_stride_duration": self.dataset_cfg.filter_config.emg_stride_duration,
        }

    def _get_dummy_shard(self, shard_index: tuple[int, int]) -> dict[str, Any]:
        global_batch_idx = self.batches_per_shard * shard_index[0] + shard_index[1]
        rng = random.Random(global_batch_idx)
        torch_rng = torch.random.manual_seed(global_batch_idx)
        device = rng.choice(self.devices)
        max_token_length = 10
        return {
            "emg": torch.randn(
                self.batch_size,
                int(self.emg_window_duration * device.frequency_hz),
                device.channels,
                generator=torch_rng,
            ),
            "emg_attention_mask": torch.ones(
                (self.batch_size, int(self.emg_window_duration * device.frequency_hz)),
                dtype=torch.int64,
            ),
            "tokens": torch.randint(
                0,
                99,  # num_classes
                (
                    self.batch_size,
                    max_token_length,
                ),
                generator=torch_rng,
            ),
            "tokens_attention_mask": (
                torch.arange(max_token_length).repeat(self.batch_size, 1)
                <= torch.randint(
                    low=0,
                    high=max_token_length,
                    size=(self.batch_size, 1),
                    generator=torch_rng,
                ).repeat(1, max_token_length)
            ),
            "emg_device": device.name,
        }
