# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

import safetensors
from omegaconf import II

from fairemg.config.base import BaseConfig
from fairemg.utils.cluster import infer_cluster


@dataclass
class SetupConfig(BaseConfig):
    cluster: str = field(
        default=infer_cluster().value,
        metadata={
            "help": """Cluster that the code is running on. This is
            auto-populated and is useful for updating some defaults, esp.
            when running on devvm.
            """,
            "exclude_from_hash": True,
        },
    )

    script_id: str = field(
        default="",
        metadata={"help": "Id of the script used to launching the experiment."},
    )

    date: str = field(
        default=II("date:"),
        metadata={
            "help": "Date/Time when the experiment was launched. For Arrival experiments, this is generated using omegaconf interpolations.",
            "exclude_from_hash": True,
        },
    )

    parent_script_id: str = field(
        default="",
        metadata={"help": "Id of the parent script for this script"},
    )

    tags: list[str] = field(
        default_factory=lambda: [],
        metadata={
            "help": "List of tags (keywords) that can be used to group this experiment."
        },
    )

    git_commit_id: str = field(
        default=II("git_commit_id:"),
        metadata={
            "help": "(Last) Commit id for this run. For Arrival experiments, this is generated using omegaconf interpolations.",
            "exclude_from_hash": True,
        },
    )

    git_has_uncommitted_changes: bool = field(
        default=II("git_has_uncommitted_changes:"),
        metadata={
            "help": "Check if there are uncommitted changes in the github repo. For Arrival experiments, this is generated using omegaconf interpolations.",
            "exclude_from_hash": True,
        },
    )

    job_name: str = field(
        default="",
        metadata={"help": "Job id for the experiment."},
    )

    description: str = field(
        default="",
        metadata={
            "help": "Description of the experiment. It is used to generate the unique id for the experiment."
        },
    )

    slurm_id: str = field(
        default=II("slurm_id:"),
        metadata={
            "help": "Slurm id for the experiment. For Arrival experiments, this is generated using omegaconf interpolations.",
            "exclude_from_hash": True,
        },
    )

    base_path: str = field(
        default=II("oc.env:PWD"),
        metadata={"help": "Base path for the experiments.", "exclude_from_hash": True},
    )

    user: str = field(
        default=II("oc.env:USER"),
        metadata={
            "help": "user who launched the experiment. For Arrival experiments, this is generated using omegaconf interpolations.",
            "exclude_from_hash": True,
        },
    )

    torch_version: str = field(
        default=II("get_torch_version:"),
        metadata={
            "help": "Version of PyTorch that the experiment was run with. For Arrival experiments, this is generated using omegaconf interpolations."
        },
    )

    transformers_version: str = field(
        default=II("get_transformers_version:"),
        metadata={
            "help": "Version of Transformers that the experiment was run with. For Arrival experiments, this is generated using omegaconf interpolations."
        },
    )

    safetensors_version: str = field(
        default=str(safetensors.__version__),  # type: ignore[attr-defined]
        metadata={"help": "Version of safetensors that the experiment was run with."},
    )
