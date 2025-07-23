# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from fairemg.config.dataset.base import DatasetConfig
from fairemg.config.dataset.qwerty import QwertyDatasetConfig
from fairemg.data.qwerty.sharded_dataset import QwertyMappedDataset
from fairemg.data.sharded_dataset.sharded_dataset import ShardedMappedDataset

DATASET_MAP: dict[type[DatasetConfig], type[ShardedMappedDataset]] = {
    QwertyDatasetConfig: QwertyMappedDataset,
}
