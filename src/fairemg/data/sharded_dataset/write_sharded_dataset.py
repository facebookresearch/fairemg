# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
from typing import Callable

import tqdm
from torch.utils.data import default_collate

from fairemg.config.partition import CorpusWithEmulationTag, PartitionConfig
from fairemg.io_handler.builder import build_io_client
from fairemg.io_handler.client.base import obj_to_bytes
from fairemg.utils.asset_manager import get_asset_manager

asset_manager = get_asset_manager()

logger = logging.getLogger(__name__)


def create_sharded_dataset(
    dataset,
    corpus_ids: list[str],
    samples_per_shard: int,
    emg_window_duration: float,
    emg_stride_duration: float,
    collate_fn: Callable = default_collate,
    emg_frequency: int = 2000,
    emg_device: str = "semgrd",  # Assumes all the datasets are on the same device
):
    # Build IO client
    io_client = build_io_client()
    io_client.start()

    partition_config = PartitionConfig.build(
        samples_per_shard=samples_per_shard,
        corpora=[
            CorpusWithEmulationTag.build(
                corpus_id=corpus_id,
            )
            for corpus_id in corpus_ids
        ],
        emg_window_duration=emg_window_duration,
        emg_stride_duration=emg_stride_duration,
    )
    partition = partition_config.name
    print(f"Partition: {partition=}")

    batch = []
    shard_counter = 0
    for instance in tqdm.tqdm(dataset):
        batch.append(instance)

        if len(batch) == samples_per_shard:
            collated_batch = collate_fn(batch)
            collated_batch["emg_device"] = emg_device

            io_client.put(
                key=str(partition_config.full_path / str(shard_counter)),
                data=obj_to_bytes(collated_batch),
            )
            batch = []
            shard_counter += 1

    metadata = {
        "partition": partition_config.name,
        "samples_per_shard": samples_per_shard,
        "num_shards": shard_counter,
    }
    io_client.put(
        key=str(partition_config.full_path / "metadata"),
        data=obj_to_bytes(metadata),
    )

    io_client.cleanup()
