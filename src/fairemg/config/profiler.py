# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from omegaconf import SI

from fairemg.config.base import BaseConfig
from fairemg.utils.asset_manager import get_asset_manager
from fairemg.utils.warning import raise_warning_about_overriding_config


@dataclass
class ProfilerConfig(BaseConfig):
    should_use: bool = field(
        default=False,
        metadata={
            "help": """Wether to use the profiler config. Setting this to
            `True` will switch the trainer to `ProfilerTrainer`."""
        },
    )

    num_warmup_steps: int = field(
        default=20,
        metadata={
            "help": """Number of steps to run to warmup the model before profiling."""
        },
    )

    num_steps_to_track_memory: int = field(
        default=3,
        metadata={"help": """Number of steps to run for where we track the memory."""},
    )

    num_steps_to_time_model: int = field(
        default=100,
        metadata={"help": """Number of steps to run for when we time the model."""},
    )

    num_steps_to_profile_model: int = field(
        default=5,
        metadata={"help": """Number of steps to run for when we profile the model."""},
    )

    output_dir: str = field(
        default=get_asset_manager().log_dir.path + SI("/${id}" + "/profiler"),
        metadata={
            "help": """The output directory where the model's profiler
            trace will be written.""",
            "exclude_from_hash": True,
        },
    )

    log_file: str = field(
        default=SI("${profiler.output_dir}/profile.jsonl"),
        metadata={
            "help": """The name of the file where the logs will be written
            in the jsonl format.""",
            "exclude_from_hash": True,
        },
    )

    def configure_for_debug(self) -> None:
        def _get_dict_of_affected_params():
            return {"should_use": self.should_use}

        previous_values = _get_dict_of_affected_params()

        self.should_use = False

        new_values = _get_dict_of_affected_params()
        raise_warning_about_overriding_config(
            class_name=self.__class__.__name__,
            previous_values=previous_values,
            new_values=new_values,
        )

    @classmethod
    def build_disabled_config(cls) -> "ProfilerConfig":
        return cls(should_use=False)
