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
class TorchrunConfig(BaseConfig):
    """
    Relevant torchrun command line arguments (https://github.com/pytorch/pytorch/blob/main/torch/distributed/run.py#L401)
    in the form of a dataclass.
    """

    nnodes: str = field(
        default="1",
    )
    nproc_per_node: str = field(
        default="1",
    )

    def configure_for_debug(self) -> None:
        def _get_dict_of_affected_params():
            return {"num_workers": self.nnodes}

        previous_values = _get_dict_of_affected_params()

        self.nnodes = "1"

        new_values = _get_dict_of_affected_params()
        raise_warning_about_overriding_config(
            class_name=self.__class__.__name__,
            previous_values=previous_values,
            new_values=new_values,
        )
