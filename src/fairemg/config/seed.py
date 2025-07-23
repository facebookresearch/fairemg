# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass

from fairemg.config.base import BaseConfig


@dataclass
class SeedConfig(BaseConfig):
    common: int = 42
    dataset: int = 1
    sampler: int = 0
    model: int = 0
