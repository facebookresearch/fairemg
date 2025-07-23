# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os
import subprocess

from attrs import frozen

USER = os.environ["USER"]


@frozen
class Asset:
    path: str
    notes: str


@frozen
class AssetManager:
    log_dir: Asset
    src_dir: Asset
    slurm_log_dir: Asset
    data_dir: Asset
    sharded_data_dir: Asset


# Get absolute path of this git repository
base_src_path: str = (
    subprocess.check_output(["git", "rev-parse", "--show-toplevel"])
    .decode("utf-8")
    .strip()
)

# You can change this to put the heavy artifacts somewhere else than the source code directory
base_artifact_path: str = base_src_path


def get_asset_manager() -> AssetManager:
    return AssetManager(
        data_dir=Asset(
            path=f"{base_artifact_path}/data",
            notes="data path",
        ),
        sharded_data_dir=Asset(
            path=f"{base_artifact_path}/data/sharded",
            notes="Sharded data path",
        ),
        log_dir=Asset(
            path=f"{base_artifact_path}/logs",
            notes="path for logging results for fairemg models",
        ),
        src_dir=Asset(
            path=f"{base_src_path}",
            notes="path for the source code for fairemg models",
        ),
        slurm_log_dir=Asset(
            path=f"{base_artifact_path}/logs/slurm_logs",
            notes="path for logging the slurm logs for all the models",
        ),
    )
