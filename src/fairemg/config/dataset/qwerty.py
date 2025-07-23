# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from fairemg.config.dataset.base import DatasetConfig
from fairemg.config.dataset.filters import QwertyFilterConfig


@dataclass
class QwertyDatasetConfig(DatasetConfig):
    name: str = "qwerty"
    filter_config: QwertyFilterConfig = field(
        default_factory=QwertyFilterConfig,
        metadata={"help": "Filters to apply on the dataset"},
    )
