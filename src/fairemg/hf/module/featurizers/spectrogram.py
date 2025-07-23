# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torch.nn as nn
import torchaudio

from fairemg.config.module.featurizers.spectrogram import SpectrogramFeaturizerConfig


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        N, T, C, freq = inputs.shape  # (N, T, C, freq)

        x = inputs.movedim(1, -1)  # (N, C, freq, T)
        x = self.batch_norm(x)
        return x.movedim(-1, 1)  # (N, T, C, freq)


class LogSpectrogram(nn.Module):
    """Creates log10-scaled spectrogram from an EMG signal. In the case of
    multi-channeled signal, the channels are treated independently.
    The input must be of shape (T, ...) and the returned spectrogram
    is of shape (T, ..., freq).

    Args:
        n_fft (int): Size of FFT, creates n_fft // 2 + 1 frequency bins.
            (default: 64)
        hop_length (int): Number of samples to stride between consecutive
            STFT windows. (default: 16)
    """

    n_fft: int = 64
    hop_length: int = 16

    def __init__(self, nfft: int = 64, hop_length: int = 16):
        super().__init__()

        self.nfft = nfft
        self.hop_length = hop_length

        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            normalized=True,
            # Disable centering of FFT windows to avoid padding inconsistencies
            # between train and test (due to differing window lengths), as well
            # as to be more faithful to real-time/streaming execution.
            center=False,
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.movedim(1, -1)  # (N, T, C) -> (N, C, T)
        spec = self.spectrogram(x)  # (N, C, freq, T)
        logspec = torch.log10(spec + 1e-6)  # (N, C, freq, T)
        return logspec.movedim(-1, 1)  # (N, T, C, freq)


class SpectrogramFeaturizer(nn.Module):
    def __init__(self, config: SpectrogramFeaturizerConfig):
        super().__init__()

        self.config = config

        self.hand_feat = LogSpectrogram(config.nfft, config.hop_length)
        self.hand_feat_norm = SpectrogramNorm(channels=config.input_channels)

        assert len(config.mlp_dims) > 0
        mlp: list[nn.Module] = []
        in_features = config.input_channels * (
            config.nfft // 2 + 1
        )  # Each channel will have this many freq bins
        for out_features in config.mlp_dims:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        if config.freeze:
            self.freeze()

    def freeze(self) -> None:
        self.feat_extractor._freeze_parameters()

    def _get_feat_extract_output_lengths(
        self,
        input_lengths: torch.Tensor | int,
    ):
        """
        Computes the output length of spectrogram featurizer
        """

        return 1 + (input_lengths - self.config.nfft) // self.config.hop_length

    def _get_feature_vector_attention_mask(
        self,
        feature_vector_length: int,
        attention_mask: torch.Tensor,
    ):
        # Effectively attention_mask.sum(-1), but not inplace to be able to run
        # on inference mode.
        non_padded_lengths = attention_mask.cumsum(dim=-1)[:, -1]

        output_lengths = self._get_feat_extract_output_lengths(non_padded_lengths)
        output_lengths = output_lengths.to(torch.long)

        batch_size = attention_mask.shape[0]

        attention_mask = torch.zeros(
            (batch_size, feature_vector_length),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        # these two operations makes sure that all values before the output lengths idxs are attended to
        attention_mask[
            (
                torch.arange(attention_mask.shape[0], device=attention_mask.device),
                output_lengths - 1,
            )
        ] = 1
        attention_mask = attention_mask.flip([-1]).cumsum(-1).flip([-1]).bool()
        return attention_mask

    def forward(
        self,
        emg: torch.Tensor,  # (B, T_input, C)
        emg_attention_mask: torch.Tensor,  # (B, T_input)
    ) -> tuple[torch.Tensor, torch.Tensor]:  # (B, T_hidden, hidden_dim), (B, T_hidden)

        spec = self.hand_feat(emg)
        spec = self.hand_feat_norm(spec)
        flat_spec = spec.flatten(start_dim=2)

        features = self.mlp(flat_spec)

        if emg_attention_mask is not None:
            features_attention_mask = self._get_feature_vector_attention_mask(
                features.shape[1], emg_attention_mask
            )
        else:
            features_attention_mask = None

        return features, features_attention_mask
