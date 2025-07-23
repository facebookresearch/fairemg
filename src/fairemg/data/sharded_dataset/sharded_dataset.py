# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from typing import Any, Callable

from fairemg.config.dataset.base import DatasetConfig
from fairemg.config.emg_device import DEVICE_NAME_TO_DEVICE_MAP
from fairemg.config.partition import CorpusWithEmulationTag, PartitionConfig
from fairemg.data.augmentations.channel_rotation import ChannelRotation
from fairemg.data.augmentations.temporal_alignment_jitter import TemporalAlignmentJitter
from fairemg.data.sharded_dataset.shard_utils import ShardReader


class ShardedMappedDataset:
    def __init__(
        self,
        dataset_cfg: DatasetConfig,
        batch_size: int,
        cache: bool = False,
        is_dummy: bool = False,
    ):
        self.dataset_cfg = dataset_cfg
        self.devices = [
            DEVICE_NAME_TO_DEVICE_MAP[device] for device in self.dataset_cfg.devices
        ]
        self.corpus_ids = self.dataset_cfg.corpus_ids
        self.batch_size = batch_size
        self.seed = self.dataset_cfg.seed

        if is_dummy:
            self.partition_config = PartitionConfig.build(
                full_path_str_override="dummy_path"
            )
        else:
            assert hasattr(self.dataset_cfg.filter_config, "emg_window_duration")
            assert hasattr(self.dataset_cfg.filter_config, "emg_stride_duration")
            self.partition_config = PartitionConfig.build(
                samples_per_shard=self.dataset_cfg.samples_per_shard,
                corpora=[
                    CorpusWithEmulationTag.build(
                        corpus_id=corpus_id,
                        emulation=device.emulation,
                    )
                    for corpus_id, device in zip(
                        self.dataset_cfg.corpus_ids, self.devices
                    )
                ],
                emg_window_duration=self.dataset_cfg.filter_config.emg_window_duration,
                emg_stride_duration=self.dataset_cfg.filter_config.emg_stride_duration,
            )

        self.partition = self.partition_config.name

        self.augmentations: dict[str, Callable] = {}
        if self.dataset_cfg.augmentation.channel_rotation.should_use:
            self.augmentations["channel_rotation"] = ChannelRotation(
                config=self.dataset_cfg.augmentation.channel_rotation,
                seed=self.seed,
            )
        if self.dataset_cfg.augmentation.temporal_alignment_jitter.should_use:
            self.augmentations["temporal_alignment_jitter"] = TemporalAlignmentJitter(
                config=self.dataset_cfg.augmentation.temporal_alignment_jitter,
                seed=self.seed,
            )
        self.augmentations_skip_devices = self.dataset_cfg.augmentation.skip_devices

        self.cache = cache
        self.dummy = is_dummy
        if not self.dummy:
            self.shard_reader = ShardReader(
                partition=self.partition, batch_size=self.batch_size, cache=self.cache
            )
            self.num_shards = self.shard_reader.num_shards
            self.batches_per_shard = self.shard_reader.batches_per_shard

    def __len__(self) -> int:
        return self.num_shards * self.batches_per_shard

    def _get_dummy_shard(self, shard_index: tuple[int, int]) -> dict[str, Any]:
        raise NotImplementedError()

    def _apply_augmentations(self, batch: dict[str, Any]) -> dict[str, Any]:
        emg_device = batch["emg_device"]
        if emg_device in self.augmentations_skip_devices:
            return batch

        # Augmentations modify batch in-place
        if self.dataset_cfg.augmentation.channel_rotation.should_use:
            assert callable(self.augmentations["channel_rotation"])
            self.augmentations["channel_rotation"](batch)
        if self.dataset_cfg.augmentation.temporal_alignment_jitter.should_use:
            assert callable(self.augmentations["temporal_alignment_jitter"])
            self.augmentations["temporal_alignment_jitter"](batch)
        # Augmentations may modify emg_device so we need
        # to update it here to the original emg_device
        batch["emg_device"] = emg_device
        return batch

    def __getitem__(self, batch_index: tuple[int, int]):

        if not self.dummy:
            batch = self.shard_reader.get_batch(batch_id=batch_index)
        else:
            batch = self._get_dummy_shard(batch_index)

        batch_augmented = self._apply_augmentations(batch)

        return batch_augmented

    def filter_components(self) -> dict[str, Any]:
        raise NotImplementedError()
