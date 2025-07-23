# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

"""
PYTHONPATH=. python fairemg/hf/scri/generate_scripts.py \
    --job-name 207 --sweep-parallelism -1
"""

import argparse
import itertools
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from fairemg.config.utils import value_to_hydra_cli_value

SCRIPT_BASE = [
    "unset KINETO_USE_DAEMON",
    "PYTHONPATH=. python fairemg/hf/app/torchrun_slurm.py",
    "training_script=fairemg/hf/app/annotated_emg/train.py",
    "+training_script_args=annotated_emg",
]
# Special keys
GROUPED_HPS_KEY = "grouped_hps"


def get_interactive_base(nnodes: int, nproc_per_node: int) -> list[str]:
    return [
        "unset KINETO_USE_DAEMON \nPYTHONPATH=. torchrun",
        f"--nnodes {nnodes}",
        f"--nproc_per_node {nproc_per_node}",
        "fairemg/hf/app/annotated_emg/train.py",
    ]


def get_default_hps(task: str) -> dict[str, Any]:
    """
    This assumes that the latest hps are stored in the same directory as this script.
    ```
    def get_path_to_default_hps(task: str) -> Path:
        return Path(f"fairemg/hf/scri/default_hps/{task}.json")
    ```
    """
    hp_path = Path(__file__).parent.resolve() / "default_hps" / f"{task}.json"
    return json.load(open(hp_path, "r"))


def get_prefix_arg(hp_name: str, interactive: bool) -> str:
    override_with_no_default = hp_name.startswith("+")
    prefix_arg = hp_name.removeprefix("+")
    if not interactive:
        prefix_arg = "training_script_args." + prefix_arg
    if override_with_no_default:
        prefix_arg = "+" + prefix_arg

    return prefix_arg


def make_hydra_override(hp_name: str, hp_value: Any, interactive: bool) -> str:
    """
    To make individual scripts and sweeps jointly compatible
    with more complex arguments (e.g. list values that contain Hydra
    reserved words like 'null'), we need to be careful about the formatting.
    """
    override = (
        f"{get_prefix_arg(hp_name, interactive)}={value_to_hydra_cli_value(hp_value)}"
    )
    if isinstance(hp_value, list):
        override = f'"{override}"'
    return override


def generate_hp_combinations(hps: dict[str, list]) -> list[dict[str, Any]]:
    hp_combinations: list[dict[str, Any]] = []
    if GROUPED_HPS_KEY in hps:
        grouped_hps: list[dict[str, list]] = hps.pop(GROUPED_HPS_KEY)
        for group in grouped_hps:
            hps_copy = deepcopy(hps)
            for hp_name in group:
                if hp_name in hps_copy:
                    del hps_copy[hp_name]
            group_combinations = itertools.product(
                *list(hps_copy.values()), *list(group.values())
            )
            hp_combinations.extend(
                [
                    {
                        hp_name: hp_value
                        for hp_name, hp_value in zip(
                            list(hps_copy.keys()) + list(group.keys()), hp_combination
                        )
                    }
                    for hp_combination in group_combinations
                ]
            )
    else:
        all_combinations = itertools.product(*list(hps.values()))
        hp_combinations.extend(
            [
                {
                    hp_name: hp_value
                    for hp_name, hp_value in zip(hps.keys(), hp_combination)
                }
                for hp_combination in all_combinations
            ]
        )

    return hp_combinations


def generate_individual_script(
    script_hps: dict[str, Any],
    script_idx: int,
    job_name: int,
    partition: str,
    time: int,
    interactive: bool,
    monitor_jobs: bool = True,
) -> None:
    script = (
        get_interactive_base(
            nnodes=1,  # Cannot run on more than 1 node in interactive mode
            nproc_per_node=1,  # If you want to run DDP training locally use script_hps["torchrun.nproc_per_node"],
        )
        if interactive
        else deepcopy(SCRIPT_BASE)
    )
    script.extend(
        make_hydra_override(hp_name, hp_value, interactive)
        for hp_name, hp_value in script_hps.items()
    )
    script.extend(
        [
            make_hydra_override("setup.job_name", job_name, interactive),
            make_hydra_override(
                "setup.script_id", f"{job_name}-{script_idx+1}", interactive
            ),
        ]
    )
    if not interactive:
        script.extend(
            [
                f"submitit.partition={partition}",
                f"submitit.timeout_min={time}",
                f"submitit.monitor_jobs={value_to_hydra_cli_value(monitor_jobs)}",
            ]
        )

    interactive_affix = "-interactive" if interactive else ""
    script_file = (
        f"fairemg/scripts/{job_name}/{job_name}{interactive_affix}-{script_idx+1}.sh"
    )
    if interactive:
        with open(script_file, "w") as f:
            f.write(" \\\n\t".join(script))

        # Make the script executable
        Path(script_file).chmod(0o755)


def generate_sweep_script(
    hps: dict[str, list],
    job_name: int,
    sweep_parallelism: int,
    partition: str,
    time: int,
    task: str,
    monitor_jobs: bool = True,
) -> None:
    file_name = f"fairemg/scripts/{job_name}/{job_name}-sweep.sh"

    with open(file_name, "w") as f:
        script = deepcopy(SCRIPT_BASE)
        for hp_name in [
            "torchrun.nnodes",
            "torchrun.nproc_per_node",
        ]:
            if len(hps[hp_name]) > 1:
                raise ValueError(f"Sweeps over {hp_name} not supported")
        script.extend(
            [
                make_hydra_override(hp_name, hps[hp_name][0], False)
                for hp_name in [
                    "torchrun.nnodes",
                    "torchrun.nproc_per_node",
                ]
            ]
        )
        script.extend(
            [
                f"training_script_args.setup.job_name={job_name}",
                f"training_script_args.setup.script_id={job_name}-sweep",
                f"submitit.sweep_hps_path=fairemg/scripts/{job_name}/hps.json",
                f"submitit.array_parallelism={sweep_parallelism}",
                f"submitit.partition={partition}",
                f"submitit.timeout_min={time}",
                f"submitit.monitor_jobs={value_to_hydra_cli_value(monitor_jobs)}",
                f"task={task}",
            ]
        )
        f.write(" \\n".join(script[:1]) + "\n" + " \\\n".join(script[1:]))

    # Make the script executable
    Path(file_name).chmod(0o755)


def main(
    job_name: int,
    sweep_parallelism: int,
    partition: str,
    time: int,
    task: str,
    interactive: bool,
    monitor_jobs: bool = True,
) -> None:
    hp_overrides_path = Path(f"fairemg/scripts/{job_name}/hps.json")
    if not hp_overrides_path.exists():
        raise FileNotFoundError(
            f"Hyperparams for job_name {job_name} not found. Please create them in {hp_overrides_path}"
        )

    # Merge latest HPs with job_name specific overrides
    hps: dict[str, list] = get_default_hps(task=task)
    hp_overrides = json.load(open(hp_overrides_path, "r"))
    hps.update(hp_overrides)

    hp_combinations = generate_hp_combinations(hps=hps)
    for i, script_hps in enumerate(hp_combinations):
        generate_individual_script(
            script_hps=script_hps,
            script_idx=i,
            job_name=job_name,
            partition=partition,
            time=time,
            interactive=interactive,
            monitor_jobs=monitor_jobs,
        )

    if sweep_parallelism == -1:
        sweep_parallelism = len(hp_combinations)
        print(
            f"Setting sweep parallelism to the number of configs generated ({sweep_parallelism})"
        )

    # Generate script to launch sweep
    if not interactive:
        generate_sweep_script(
            hps=hps,
            job_name=job_name,
            sweep_parallelism=sweep_parallelism,
            partition=partition,
            time=time,
            task=task,
            monitor_jobs=monitor_jobs,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate scripts for a job_name")
    parser.add_argument("--job-name", type=str, help="Job unique identifier")
    parser.add_argument(
        "--sweep-parallelism",
        type=int,
        default=-1,
        help="How many maximum concurrent runs to have during sweep execution. If -1, set it to the number of configs generated",
    )
    parser.add_argument(
        "--time",
        type=int,
        default=4320,
        help="For how many minutes should the job be reserved. Maximum time allowed is 4320 minutes.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="qwerty-supervised",
        help="The set of default hyperparameters to use. Currently supported: `qwerty-supervised`, `qwerty-distill`, `qwerty-personalization`, `qwerty-tds`",
    )
    parser.add_argument(
        "--partition",
        type=str,
        default="high",
        help="What priority queue on RSC to use (either `high` or `low`)",
    )
    parser.add_argument(
        "--monitor-jobs",
        action="store_true",
        help="Whether to monitor the jobs after they are submitted",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Whether to create scripts in interactive mode",
    )
    args = parser.parse_args()

    assert args.task in [
        "qwerty",
        "qwerty-distill",
        "qwerty-personalization",
    ]

    main(
        job_name=args.job_name,
        sweep_parallelism=args.sweep_parallelism,
        partition=args.partition,
        time=args.time,
        task=args.task,
        interactive=args.interactive,
        monitor_jobs=args.monitor_jobs,
    )
