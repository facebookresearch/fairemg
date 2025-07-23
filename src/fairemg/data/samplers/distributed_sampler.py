# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import itertools
import math
from typing import Iterator

import torch
from torch.utils.data import Sampler

from fairemg.data.sharded_dataset.sharded_dataset import ShardedMappedDataset
from fairemg.utils.dist import get_rank, get_world_size


class DistributedSampler(Sampler[tuple[int, int]]):
    """
    Adapted from PyTorch's DistributedSampler: https://github.com/pytorch/pytorch/blob/v2.3.1/torch/utils/data/distributed.py#L13
    """

    def __init__(
        self,
        dataset: ShardedMappedDataset,
        num_workers: int,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        batches_to_skip: int = 0,
    ) -> None:
        self.dataset = dataset
        self.num_workers = num_workers
        self.world_size = get_world_size()
        self.rank = get_rank()
        self.epoch = 0
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.batches_to_skip = batches_to_skip

        if self.drop_last:
            self.local_num_shards = self.dataset.num_shards // self.world_size
        else:
            self.local_num_shards = math.ceil(self.dataset.num_shards / self.world_size)
        self.global_num_shards = self.local_num_shards * self.world_size

    def _get_batch_indices_to_iterate_over(self) -> list[tuple[int, int]]:
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            shard_indices = torch.randperm(
                self.dataset.num_shards, generator=g
            ).tolist()
        else:
            shard_indices = list(range(self.dataset.num_shards))

        if not self.drop_last:
            padding_size = self.global_num_shards - len(shard_indices)
            shard_indices += shard_indices[:padding_size]
        else:
            shard_indices = shard_indices[: self.global_num_shards]
        assert len(shard_indices) == self.global_num_shards

        shard_indices = shard_indices[
            self.rank : self.global_num_shards : self.world_size
        ]

        assert len(shard_indices) == self.local_num_shards

        num_workers = self.num_workers if self.num_workers > 0 else 1

        if self.batches_to_skip:
            batches_to_skip_per_worker = self.batches_to_skip // num_workers
            shards_to_skip_per_worker = (
                batches_to_skip_per_worker // self.dataset.batches_per_shard
            )
            shard_indices = shard_indices[shards_to_skip_per_worker * num_workers :]

        # Distribute shards among workers
        worker_indices: list[list[int]] = [[] for _ in range(num_workers)]
        for i, idx in enumerate(shard_indices):
            worker_indices[i % num_workers].append(idx)
        # Generate (shard_index, batch_index) pairs for each worker
        worker_batch_indices = [
            list(
                itertools.product(
                    worker_indices[i], range(self.dataset.batches_per_shard)
                )
            )
            for i in range(num_workers)
        ]

        max_worker_batch_indices = max(len(indices) for indices in worker_batch_indices)
        # Pad each entry in worker_batch_indices to have the same number of entries
        for current_worker_batch_indices in worker_batch_indices:
            padding_needed = max_worker_batch_indices - len(
                current_worker_batch_indices
            )
            if padding_needed > 0:
                current_worker_batch_indices.extend(
                    current_worker_batch_indices[:padding_needed]
                )

        # Interleave worker batch indices
        batch_indices = list(
            itertools.chain(*itertools.zip_longest(*worker_batch_indices))
        )
        batch_indices = [idx for idx in batch_indices if idx is not None]
        return batch_indices

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return iter(self._get_batch_indices_to_iterate_over())

    def __len__(self) -> int:
        return len(self._get_batch_indices_to_iterate_over())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
