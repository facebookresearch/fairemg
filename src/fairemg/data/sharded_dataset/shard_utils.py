# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import io
from pathlib import Path
from typing import Any

import torch

from fairemg.io_handler.builder import build_io_client
from fairemg.utils.asset_manager import get_asset_manager
from fairemg.utils.slurm_utils import get_scratch_dir

asset_manager = get_asset_manager()


class ShardReader:
    """
    Class for reading partitions of macro-batches (and their metadata).

    Instantiate this class on a per-worker level.

    NOTE: ShardReader references "partitions" which are subfolders
    under the base sharded_data_dir folder. Each
    partition holds the following:
        - the shards (zero-indexed) for that partition
        - a metadata file containing the name, number of shards and samples per shard
    """

    BASE_PATH: Path = Path(asset_manager.sharded_data_dir.path)

    def __init__(self, partition, batch_size: int, cache: bool = True) -> None:
        self.partition: str = partition
        self.batch_size: int = batch_size
        self.should_cache: bool = cache
        if self.should_cache:
            self.cache_base_path = get_scratch_dir()

        self.io_client = build_io_client()
        self.io_client.start()

        self.verify_partition_exists()

        self.metadata = self._load_metadata()
        self.batches_per_shard = self.metadata["samples_per_shard"] // self.batch_size
        self.num_shards = self.metadata["num_shards"]

        self._shard: dict[str, torch.Tensor] | None = None
        self._shard_idx: int | None = None
        self._batch_idx: int | None = None

    def verify_partition_exists(self) -> bool:
        available_shards = self.io_client.list_objects(str(self.BASE_PATH)).directories
        assert (
            str(self.BASE_PATH / self.partition) in available_shards
        ), f"Partition {self.partition} does not exist!"
        return True

    @staticmethod
    def get_shard_path(partition: str, shard_id: int | str) -> Path:
        """Get the data path for a given session id"""
        return ShardReader.BASE_PATH / partition / str(shard_id)

    def read_shard(
        self,
        shard_id: str,
    ) -> dict[str, Any]:
        """Read a shard from IO"""
        if self.should_cache:
            cache_path = self.cache_base_path / f"{shard_id}.pt"
            if cache_path.exists():
                return torch.load(cache_path, mmap=True, weights_only=True)

        shard_path = self.get_shard_path(self.partition, shard_id)

        raw_shard = self.io_client.get(key=str(shard_path))
        shard = torch.load(io.BytesIO(raw_shard), weights_only=False)

        if self.should_cache:
            torch.save(shard, cache_path)

        return shard

    @staticmethod
    def get_batch_from_shard(shard: dict[str, Any], batch_idx: int, batch_size: int):
        """Get a specific batch from a specific shard"""
        return {
            key: shard[key][batch_idx * batch_size : (batch_idx + 1) * batch_size]
            for key in shard
            if key
            in [
                "emg",
                "emg_attention_mask",
                "tokens",
                "tokens_attention_mask",
                "gestures",
                "angles",
                "angles_attention_mask",
            ]
        } | {
            "emg_device": shard["emg_device"],
        }

    def get_batch(self, batch_id: tuple[int, int]):
        """Get a specific batch from a specific shard"""
        shard_index, batch_idx = batch_id

        # read shard if needed
        if self._shard is None or self._shard_idx != shard_index:
            self._shard = self.read_shard(shard_id=str(shard_index))
            self._shard_index = shard_index

        assert self._shard is not None

        # validate and update batch index
        assert (
            0 <= batch_idx < self.batches_per_shard
        ), "batch_idx out of range for shard"
        self._batch_idx = batch_idx

        return ShardReader.get_batch_from_shard(
            self._shard, self._batch_idx, self.batch_size
        )

    def _load_metadata(self):
        """Load the metadata for this partition"""
        return self.read_shard(shard_id="metadata")
