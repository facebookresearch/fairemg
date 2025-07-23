# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field
from typing import Any

from omegaconf import MISSING

from fairemg.utils.asset_manager import get_asset_manager
from fairemg.utils.cluster import is_running_on_fair


@dataclass
class SubmititConfig:
    cpus_per_task: int = MISSING
    mem_gb: int = MISSING
    name: str = "fairemg"
    output_dir: str = (
        get_asset_manager().slurm_log_dir.path + "/%j"
    )  # create a new folder for each job
    tasks_per_node: int = 1
    timeout_min: int = 4320
    array_parallelism: int = 1
    sweep_hps_path: str | None = None
    max_num_timeout: int = 30
    monitor_jobs: bool = field(
        default=True,
        metadata={"help": "Whether or not to monitor jobs with torchrun"},
    )


@dataclass
class FAIRSubmititConfig(SubmititConfig):
    cpus_per_task: int = 10
    constraint: str = "volta32gb"
    mem_gb: int = 480
    partition: str = "default"


DEFAULT_CLASS_FOR_SUBMITIT_CONFIG: Any = SubmititConfig
if is_running_on_fair():
    DEFAULT_CLASS_FOR_SUBMITIT_CONFIG = FAIRSubmititConfig


@dataclass
class TorchrunSubmititConfig:
    task: str
    training_script: str
    training_script_args: Any
    submitit: SubmititConfig = field(default_factory=DEFAULT_CLASS_FOR_SUBMITIT_CONFIG)
