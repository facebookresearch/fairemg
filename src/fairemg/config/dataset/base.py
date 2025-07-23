# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
from dataclasses import dataclass, field

from omegaconf import MISSING, SI

from fairemg.config.augmentation import AugmentationConfig
from fairemg.config.base import BaseConfig
from fairemg.config.dataset.filters import BaseFilterConfig
from fairemg.config.emg_device import DEVICE_NAME_TO_DEVICE_MAP

logger = logging.getLogger(__name__)


@dataclass
class DatasetConfig(BaseConfig):
    name: str = field(default=MISSING, metadata={"help": "Dataset's name"})
    corpus_ids: list[str] = field(default=MISSING)
    devices: list[str] = field(
        default_factory=lambda: [],
        metadata={"help": "List of devices for each corpus ID"},
    )
    samples_per_shard: int = field(
        default=0,
        metadata={
            "help": "Blob size (i.e. how many samples are in each ShardReader macrobatch)"
        },
    )
    seed: int = field(
        default=SI("${seed.dataset}"),
        metadata={"help": "Dataset seed"},
    )
    filter_config: BaseFilterConfig = field(
        default_factory=BaseFilterConfig,
        metadata={"help": "Filters to apply on the dataset"},
    )
    augmentation: AugmentationConfig = field(
        default_factory=AugmentationConfig,
        metadata={"help": "Augmentations to apply"},
    )

    def validate(self):
        super().validate()
        if set(self.devices).difference(set(DEVICE_NAME_TO_DEVICE_MAP.keys())):
            raise ValueError(
                f"Device must be one of {DEVICE_NAME_TO_DEVICE_MAP.keys()}"
            )
        if len(self.corpus_ids) != len(self.devices):
            raise ValueError(
                f"Must specify a device for each corpus ID: {self.corpus_ids=}, {self.devices=}"
            )
