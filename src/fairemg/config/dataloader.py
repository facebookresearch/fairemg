# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from fairemg.config.base import BaseConfig
from fairemg.utils.warning import raise_warning_about_overriding_config


@dataclass
class DataloaderConfig(BaseConfig):
    per_device_train_batch_size: int = field(
        default=8,
        metadata={
            "help": """
                  Batch size per GPU/TPU/MPS/NPU core/CPU for training.
                  For more details, refer to training_args.py in the
                  `transformers` package."""
        },
    )

    per_device_eval_batch_size: int = field(
        default=8,
        metadata={
            "help": """
                  Batch size per GPU/TPU/MPS/NPU core/CPU for evaluation.
                  For more details, refer to training_args.py in the
                  `transformers` package."""
        },
    )

    num_workers: int = field(
        default=8,
        metadata={
            "help": """
                  Number of workers to use for data loading during training.

                For more details, refer to `dataloader_num_workers` in
                the training_args.py in `transformers` package. These two
                params should have the same behavior."""
        },
    )

    eval_num_workers: int = field(
        default=1,
        metadata={
            "help": """
                  Number of workers to use for data loading during eval."""
        },
    )

    prefetch_factor: int = field(
        default=10,
        metadata={
            "help": """
                  Prefetch factor for each dataloading worker during training.
                """
        },
    )

    drop_last: bool = field(
        default=False,
        metadata={
            "help": """
                  Whether to drop last batch if number of samples are not completely divisible by number of batches.

                For more details, refer to `dataloader_drop_last` in
                the training_args.py in `transformers` package. These two
                params should have the same behavior."""
        },
    )

    def configure_for_debug(self) -> None:
        def _get_dict_of_affected_params():
            return {"num_workers": self.num_workers}

        previous_values = _get_dict_of_affected_params()

        self.num_workers = 0

        new_values = _get_dict_of_affected_params()
        raise_warning_about_overriding_config(
            class_name=self.__class__.__name__,
            previous_values=previous_values,
            new_values=new_values,
        )
