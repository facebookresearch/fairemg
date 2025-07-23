# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from fairemg.config.base import BaseConfig


@dataclass
class ChannelRotationConfig(BaseConfig):
    should_use: bool = False

    min_num_channels: int = field(
        default=0,
        metadata={
            "help": "The amount of rotation is determined by sampling uniformly from integer values between `min_num_channels` and `max_num_channels`. "
            "Note that both the values are included during sampling."
        },
    )
    max_num_channels: int = field(
        default=0,
        metadata={
            "help": "The amount of rotation is determined by sampling uniformly from integer values between `min_num_channels` and `max_num_channels`. "
            "Note that both the values are included during sampling."
        },
    )


@dataclass
class TemporalAlignmentJitterConfig(BaseConfig):
    should_use: bool = False

    max_offset: int = field(
        default=0,
        metadata={
            "help": "The amount and direction of jitter is determined by sampling uniformly from integer values between `-max_offset` and `max_offset`. "
            "Note this is only available for two-handed data."
        },
    )


@dataclass
class AugmentationConfig(BaseConfig):
    skip_devices: list[str] = field(
        default_factory=lambda: [],
        metadata={"help": "Skip augmentation for the given devices"},
    )

    channel_rotation: ChannelRotationConfig = field(
        default_factory=ChannelRotationConfig,
        metadata={
            "help": "This augmentation rotates the channels. The amount of rotation is determined by sampling uniformly "
            "from integer values between `min_num_channels` and `max_num_channels`. Note that both the values are included during sampling."
        },
    )
    temporal_alignment_jitter: TemporalAlignmentJitterConfig = field(
        default_factory=TemporalAlignmentJitterConfig,
        metadata={
            "help": "This augmentation jitters the temporal alignment of each hand for two-handed data. "
            "the amount of jitter is sampled between `-max_offset` and `max_offset`. Note this is only available for two-handed data."
        },
    )
