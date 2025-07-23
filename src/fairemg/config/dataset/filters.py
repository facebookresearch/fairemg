# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field


@dataclass
class BaseFilterConfig:
    min_duration: float = field(
        default=0.35,
        metadata={
            "help": "Samples shorter than this duration (in seconds) are dropped."
        },
    )
    max_duration: float = field(
        default=10.0,
        metadata={
            "help": "Samples longer than this duration (in seconds) are dropped."
        },
    )


@dataclass
class QwertyFilterConfig(BaseFilterConfig):
    emg_window_duration: float = field(
        default=5.0,
        metadata={"help": "Length (in secs) to use when forming EMG samples."},
    )
    emg_stride_duration: float = field(
        default=5.0,
        metadata={"help": "Stride (in secs) to use when forming EMG samples."},
    )
