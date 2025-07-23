# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import copy
import datetime
import os
import subprocess  # noqa: S404
import warnings
from typing import TypeVar

import torch
import transformers
from omegaconf import DictConfig, OmegaConf

from fairemg.config.compiler import CompilerConfig
from fairemg.config.device import ComputeDevice
from fairemg.config.emg_device import DEVICE_NAME_TO_DEVICE_MAP
from fairemg.hf.app.annotated_emg.config import SUPPORTED_EVAL_MODES
from fairemg.hf.config.main import Config
from fairemg.utils.asset_manager import get_asset_manager


def generate_id(*, _parent_: DictConfig) -> str:
    # Some OmegaConf magic: _parent_ gives access to the parent
    # of the field being interpolated. In our case, the interpolation
    # is in the Config.id field so this gives us the original Config.
    unresolved_config = copy.deepcopy(_parent_)
    fields_to_exclude = Config.fields_to_exclude_from_hash()
    # Accessing fields of unresolved_config will resolve them
    user, name, seed, cluster = (
        unresolved_config.setup.user,
        unresolved_config.setup.job_name,
        unresolved_config.seed.common,
        unresolved_config.setup.cluster,
    )
    for field, field_type in fields_to_exclude:
        if field_type in (int, float):
            exec(f"unresolved_config.{field} = 0")
        elif field_type == bool:
            exec(f"unresolved_config.{field} = False")
        else:
            exec(f'unresolved_config.{field} = ""')
    config: Config = OmegaConf.to_object(unresolved_config)  # type: ignore[assignment]
    assert isinstance(config, Config)

    return f"user_{user}_name_{name}_seed_{seed}_id_{config.hash()}_cluster_{cluster}"


def get_current_commit_id() -> str:
    """Get current commit id.

    Returns:
        str: current commit id.
    """
    command = "git rev-parse HEAD"
    commit_id = (
        subprocess.check_output(command.split()).strip().decode("utf-8")  # noqa: S603
    )
    return commit_id


def has_uncommitted_changes() -> bool:
    """Check if there are uncommited changes.

    Returns:
        bool: wether there are uncommiteed changes.
    """
    command = "git status --porcelain"
    output = subprocess.check_output(command.split()).strip().decode("utf-8")
    return len(output) > 0


def get_current_time() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_slurm_id() -> str:
    slurm_id = []
    env_var_names = ["SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID"]
    for var_name in env_var_names:
        if var_name in os.environ:
            slurm_id.append(str(os.environ[var_name]))
    if slurm_id:
        return "-".join(slurm_id)
    return "-1"


def get_torch_version() -> str:
    return str(torch.__version__)


def get_transformers_version() -> str:
    return str(transformers.__version__)


def compute_max_int(*args) -> int:
    return max(int(x) for x in args)


def should_use_bf16() -> bool:
    compute_device: ComputeDevice = ComputeDevice.build()
    return compute_device.supports_bf16()


def should_use_tf32() -> bool:
    compute_device: ComputeDevice = ComputeDevice.build()
    return compute_device.supports_tf32()


def build_compiler_config(dataset_name: str) -> CompilerConfig:
    warnings.warn(f"{dataset_name=} does not support torch compile.", stacklevel=2)
    return CompilerConfig.build_disabled_config()


def get_output_dir(job_id: str) -> str:
    return get_asset_manager().log_dir.path + "/" + job_id


T = TypeVar("T", str, int, float)


def get_last_element(list_of_elements: list[T]) -> T:
    return list_of_elements[-1]


def inference_min_past_context(eval_datasets: DictConfig) -> int:
    if "user_different" in eval_datasets:
        eval_ds = eval_datasets.user_different
    else:
        # If user_different is not in eval_datasets, then just take one of the eval and check if it is in the supported dataset and use this.
        eval_mode = list(eval_datasets.keys())[0]
        eval_ds = eval_datasets[eval_mode]
        assert eval_mode in SUPPORTED_EVAL_MODES, f"{eval_mode=} is not supported."

    devices = eval_ds.devices
    if len(devices) != 1:
        raise ValueError(
            "Only one device is supported for each dataset in eval_datasets"
        )
    device = devices[0]
    device_frequency_hz = DEVICE_NAME_TO_DEVICE_MAP[device].frequency_hz

    window_length = eval_ds.filter_config.emg_window_duration
    window_stride = eval_ds.filter_config.emg_stride_duration
    if window_stride > window_length:
        raise ValueError(
            f"{eval_ds.filter_config.emg_stride_duration=} must be less than or equal "
            f"to {eval_ds.filter_config.emg_window_duration=}."
        )

    min_past_context_frames = (window_length - window_stride) * device_frequency_hz
    if min_past_context_frames != int(min_past_context_frames):
        raise ValueError(
            "Inferred min_past_context_frames is not an integer. Choose different values of "
            f"{eval_ds.filter_config.emg_window_duration=} and "
            f"{eval_ds.filter_config.emg_stride_duration=}."
        )

    return int(min_past_context_frames)
