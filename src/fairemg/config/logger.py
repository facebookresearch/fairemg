# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from omegaconf import II, SI

from fairemg.config.base import BaseConfig


@dataclass
class LoggerConfig(BaseConfig):
    output_dir: str = field(
        default=II("get_output_dir:${id}"),
        metadata={
            "help": """The output directory where the model predictions
            and checkpoints will be written.""",
            "exclude_from_hash": True,
        },
    )

    log_file: str = field(
        default=SI("${logger.output_dir}/log.jsonl"),
        metadata={
            "help": """The name of the file where the logs will be written
            in the jsonl format.""",
            "exclude_from_hash": True,
        },
    )

    logging_steps: float = field(
        default=500,
        metadata={
            "help": """Number of update steps between two logs. Should
            be an integer or a float in range `[0,1)`. If smaller than 1,
            will be interpreted as ratio of total training steps.

            For more details, refer the training_args.py in `transformers`
            package. Note that we default `logging_strategy`
            (in training_args.py) to `steps`."""
        },
    )
