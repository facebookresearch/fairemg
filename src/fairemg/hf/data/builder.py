# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
from typing import Any

from transformers.tokenization_utils import PreTrainedTokenizer

from fairemg.data.constants import DATASET_MAP
from fairemg.data.sharded_dataset.sharded_dataset import ShardedMappedDataset
from fairemg.hf.config.main import HFConfig

logger = logging.getLogger(__name__)


def build_dataset(
    config: HFConfig,
    tokenizer: PreTrainedTokenizer | None,
) -> dict[str, ShardedMappedDataset | dict[str, ShardedMappedDataset]]:
    base_dataset_args: dict[str, Any] = {}
    if tokenizer:
        base_dataset_args["tokenizer"] = tokenizer

    dataset: dict[str, ShardedMappedDataset | dict[str, ShardedMappedDataset]] = {}
    if config.training.do_train:
        dataset["train"] = DATASET_MAP[type(config.train_dataset)](
            **base_dataset_args,
            dataset_cfg=config.train_dataset,
            batch_size=config.dataloader.per_device_train_batch_size,
        )
    if config.training.do_eval:
        dataset["eval"] = {
            eval_mode: DATASET_MAP[type(eval_dataset_config)](
                **base_dataset_args,
                dataset_cfg=eval_dataset_config,
                batch_size=config.dataloader.per_device_eval_batch_size,
            )
            for eval_mode, eval_dataset_config in config.eval_datasets.items()
        }
    else:
        dataset["eval"] = {}

    return dataset
