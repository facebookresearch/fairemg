# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
import logging
import os
from argparse import Namespace
from copy import deepcopy
from typing import Any

import hydra
import submitit
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from torch.distributed.argparse_util import check_env, env
from torch.distributed.elastic.multiprocessing import SignalException
from torch.distributed.run import get_args_parser, run

from fairemg.config.slurm import SubmititConfig, TorchrunSubmititConfig
from fairemg.config.torchrun import TorchrunConfig
from fairemg.config.utils import value_to_hydra_cli_value
from fairemg.hf.app.annotated_emg.config import register_components_to_config
from fairemg.hf.app.utils import setup_env_vars
from fairemg.scripts.generate_scripts import generate_hp_combinations, get_default_hps

setup_env_vars()
register_components_to_config(slurm=True)

logger = logging.getLogger(__name__)


class TorchrunSlurm(submitit.helpers.Checkpointable):
    def __call__(self, args: Namespace):
        # Multi-node training
        if int(args.nnodes) > 1:
            args.rdzv_id = os.environ["SLURM_JOBID"]
            args.rdzv_backend = "c10d"
            # Hacky way to parse format learnfair[1566-1567,1569]
            # Note: will not work if host has "-" in the name
            if "-" in os.environ["SLURMD_NODENAME"]:
                raise OSError(
                    f"""Host has '-' in name: {os.environ["SLURMD_NODENAME"]}. Reimplement SLURM_NODELIST parsing logic"""
                )
            args.rdzv_endpoint = (
                os.environ["SLURM_NODELIST"]
                .split(",")[0]
                .split("-")[0]
                .replace("[", "")
            )
        try:
            run(args)
        except SignalException:
            # Exit quietly without propagating the exception. submitit's handler needs to complete
            pass


def get_executor_params(
    submitit_config: SubmititConfig, torchrun_config: TorchrunConfig
) -> dict[str, Any]:
    executor_params: dict[str, Any] = OmegaConf.to_container(submitit_config)  # type: ignore[assignment]
    keys_to_update = [
        "partition",
        "constraint",
        "array_parallelism",
        "qos",
        "account",
    ]
    for key in keys_to_update:
        if key in executor_params:
            executor_params[f"slurm_{key}"] = executor_params.pop(key)
    keys_to_pop = ["output_dir", "sweep_hps_path", "max_num_timeout", "monitor_jobs"]
    for key in keys_to_pop:
        executor_params.pop(key)
    executor_params["nodes"] = int(torchrun_config.nnodes)
    executor_params["gpus_per_node"] = int(torchrun_config.nproc_per_node)
    return executor_params


def launch_sweep(
    sweep_hps_path: str,
    executor: submitit.AutoExecutor,
    default_args: dict[str, Any],
    training_script: str,
    flattened_training_script_args: dict[str, Any],
    task: str,
) -> list[submitit.Job]:
    # Merge latest HPs with overrides in sweep_hps_path
    hps: dict[str, list] = get_default_hps(task=task)
    hp_overrides = json.load(open(sweep_hps_path, "r"))
    hps.update(hp_overrides)

    job_name = flattened_training_script_args["setup.job_name"]
    jobs: list[submitit.Job] = []
    hp_combinations = generate_hp_combinations(hps=hps)
    with executor.batch():
        for i, hp_combination in enumerate(hp_combinations):
            hp_flattened_training_script_args = deepcopy(flattened_training_script_args)
            hp_flattened_training_script_args.update(
                {
                    key: value_to_hydra_cli_value(value)
                    for key, value in hp_combination.items()
                }
            )
            hp_flattened_training_script_args.update(
                {
                    "setup.script_id": f'{os.environ["USER"]}-{job_name}-{i+1}',
                }
            )

            args = Namespace(
                **default_args,
                training_script=training_script,
                training_script_args=[
                    f"{key}={value}"
                    for key, value in hp_flattened_training_script_args.items()
                ],
                logs_specs=None,
            )
            jobs.append(executor.submit(TorchrunSlurm(), args))

    return jobs


@hydra.main(version_base=None, config_name="config")
def main(
    # Actually a DictConfig, but duck typing here
    config: TorchrunSubmititConfig,
):
    # Get arguments and defaults for torchrun
    torchrun_args_parser = get_args_parser()
    default_args = {
        action.dest: action.default
        for action in torchrun_args_parser._actions
        if isinstance(action, (env, check_env))
    }
    torchrun_config: TorchrunConfig = OmegaConf.to_object(config.training_script_args.torchrun)  # type: ignore[assignment]
    if config.training_script_args.debug:
        torchrun_config.configure_for_debug()
    default_args.update(
        {
            "nnodes": torchrun_config.nnodes,
            "nproc_per_node": torchrun_config.nproc_per_node,
        }
    )

    flattened_training_script_args: dict[str, Any] = {}
    for override in HydraConfig.get().overrides.task:
        # Overrides without default
        if override.startswith("+training_script_args."):
            override_components = override.removeprefix("+training_script_args.").split(
                "="
            )
            assert len(override_components) == 2
            override_key, override_value = override_components
            flattened_training_script_args[f"+{override_key}"] = override_value
        if override.startswith("training_script_args."):
            override_components = override.removeprefix("training_script_args.").split(
                "="
            )
            assert len(override_components) == 2
            override_key, override_value = override_components
            flattened_training_script_args[override_key] = override_value

    executor = submitit.AutoExecutor(
        folder=config.submitit.output_dir,
        slurm_max_num_timeout=config.submitit.max_num_timeout,
    )
    executor_params = get_executor_params(config.submitit, torchrun_config)
    executor.update_parameters(**executor_params)

    if config.submitit.sweep_hps_path:
        jobs = launch_sweep(
            sweep_hps_path=config.submitit.sweep_hps_path,
            executor=executor,
            default_args=default_args,
            training_script=config.training_script,
            flattened_training_script_args=flattened_training_script_args,
            task=config.task,
        )
    else:
        args = Namespace(
            **default_args,
            training_script=config.training_script,
            training_script_args=[
                f"{key}={value}"
                for key, value in flattened_training_script_args.items()
            ],
            logs_specs=None,
        )
        jobs = [executor.submit(TorchrunSlurm(), args)]

    if config.submitit.monitor_jobs:
        submitit.helpers.monitor_jobs(jobs)
    else:
        n_jobs = len(jobs)
        if n_jobs == 0:
            logger.info("No jobs launched")
        job_array = str(jobs[0].job_id).split("_", 1)[0]
        logger.info(f"Launched {n_jobs} jobs in job array {job_array} \n")


if __name__ == "__main__":
    main()
