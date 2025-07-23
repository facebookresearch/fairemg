# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os
import warnings
from enum import Enum


class Cluster(Enum):
    FAIR = "fair"
    GITHUB = "github"
    LOCAL = "local"


cluster_upstream_location: dict[Cluster, str | None] = {
    Cluster.FAIR: None,
    Cluster.GITHUB: None,
    Cluster.LOCAL: None,
}


def infer_cluster() -> Cluster:
    key = "FAIR_ENV_CLUSTER"
    if key in os.environ:
        return Cluster.FAIR
    key = "GITHUB_ACTIONS"
    if key in os.environ:
        return Cluster.GITHUB
    # when in doubt, assume we're just in local execution and nothing fancy is available
    warnings.warn(
        "One of the known cluster types not found, defaulting to Cluster.LOCAL!",
        stacklevel=2,
    )
    return Cluster.LOCAL


def is_running_on_fair() -> bool:
    return infer_cluster() == Cluster.FAIR


def is_running_on_github() -> bool:
    return infer_cluster() == Cluster.GITHUB


def is_running_on_local() -> bool:
    return infer_cluster() == Cluster.LOCAL


def is_running_on_slurm() -> bool:
    return "SLURM_JOB_ID" in os.environ
