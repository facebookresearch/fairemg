# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fairemg.experiment_utils.experiment import Experiment
from fairemg.utils.asset_manager import AssetManager, get_asset_manager

asset_manager: AssetManager = get_asset_manager()


def make_experiment_index(logs_dir: Path, experiment_index_dir: Path) -> None:

    # Find path
    experiment_index_path: Path = experiment_index_dir / "experiment_index.jsonl"
    experiment_index_path.parent.mkdir(parents=True, exist_ok=True)

    # key is the config id and the value is the config
    with open(experiment_index_path, "w") as f:
        for exp_dir in logs_dir.iterdir():
            val: dict[str, Any] | None = Experiment.load_config_from_dir(
                log_dir=exp_dir
            )
            if val:
                f.write(json.dumps({exp_dir.stem: val}))
                f.write("\n")
    print(f"Saved experiment index to {experiment_index_path}")


def read_experiment_index(experiment_index_dir: Path) -> dict[str, dict[str, Any]]:

    exp_index: dict[str, Any] = {}
    experiment_ids_to_skip = set(  # noqa: C405
        ["cc_wav2vec_local", "wav2vec_distributed"]
    )
    path_to_load = Path(experiment_index_dir) / "experiment_index.jsonl"
    if not path_to_load.exists():
        print(f"{path_to_load} does not exist.")
        raise FileNotFoundError(f"Experiment index file not found at {path_to_load}.")
    print(f"Loading index from {path_to_load}")
    with open(path_to_load, "r") as f:
        for line in f:
            config_dict: dict[str, Any] = json.loads(line)
            assert len(config_dict) == 1
            exp_id = list(config_dict.keys())[0]
            # skip the experiment if it is a duplicate
            if exp_id not in experiment_ids_to_skip and exp_id in exp_index:
                raise ValueError(f"Duplicate experiment id: {exp_id}.")
            config = config_dict[exp_id]
            exp_index[exp_id] = config
    return exp_index
