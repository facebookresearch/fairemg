# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

"""
Run `python ./fairemg/utils/make_experiment_index.py` to generate the experiment index.
This script will create an index of all experiments in the logs directory.
"""

from pathlib import Path

from fairemg.experiment_utils.experiment_index import make_experiment_index
from fairemg.utils.asset_manager import get_asset_manager

asset_manager = get_asset_manager()


def run() -> None:
    experiment_index_dir: Path = Path(asset_manager.src_dir.path).expanduser()
    # This is needed the first time we run this script on the clusters
    experiment_index_dir.mkdir(parents=True, exist_ok=True)
    make_experiment_index(
        logs_dir=Path(get_asset_manager().log_dir.path),
        experiment_index_dir=experiment_index_dir,
    )


if __name__ == "__main__":
    run()
