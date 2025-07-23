# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from omegaconf import MISSING

from fairemg.config.module.base import ModuleConfig


@dataclass
class SpectrogramFeaturizerConfig(ModuleConfig):
    name: str = "spectrogram"

    input_channels: int = field(
        default=MISSING,
        metadata={
            "help": "Number of device input channels in the convolutional feature extractor"
        },
    )
    mlp_dims: list[int] = field(
        default=MISSING,
        metadata={
            "help": "List of dimensions for each layer in the convolutional feature extractor"
        },
    )

    nfft: int = field(
        default=64,
        metadata={"help": "Size of FFT, creates n_fft // 2 + 1 frequency bins."},
    )

    hop_length: int = field(
        default=16,
        metadata={
            "help": "This is the number of samples to skip between successive STFT windows."
        },
    )

    freeze: bool = field(
        default=False,
        metadata={
            "help": "Whether or not to freeze the convolutional feature extractor. "
            "Doing so may help avoid early gradient explosions (when conducting exact reproducibility tests)"
        },
    )

    def validate(self) -> None:
        super().validate()
