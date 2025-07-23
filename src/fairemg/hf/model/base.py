# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import random

import torch
import torch.nn as nn
from safetensors import safe_open

from fairemg.config.compiler import CompilerConfig
from fairemg.config.model.base import ModelConfig, TrainableConfig
from fairemg.config.module.adapters.identity import IdentityAdapterConfig
from fairemg.config.module.adapters.mlp import MLPAdapterConfig
from fairemg.config.module.base import ModuleConfig
from fairemg.config.module.decoders.identity import IdentityDecoderConfig
from fairemg.config.module.decoders.linear import LinearDecoderConfig
from fairemg.config.module.decoders.pooled_mlp import PooledMLPDecoderConfig
from fairemg.config.module.encoders.cnn import CNNEncoderConfig
from fairemg.config.module.encoders.tds import TDSEncoderConfig
from fairemg.config.module.encoders.wav2vec2 import Wav2Vec2EncoderConfig
from fairemg.config.module.featurizers.conv import ConvFeaturizerConfig
from fairemg.config.module.featurizers.spectrogram import SpectrogramFeaturizerConfig
from fairemg.hf.module.adapters.identity import IdentityAdapter
from fairemg.hf.module.adapters.mlp import MLPAdapter
from fairemg.hf.module.decoders.identity import IdentityDecoder
from fairemg.hf.module.decoders.linear import LinearDecoder
from fairemg.hf.module.decoders.pooled_mlp import PooledMLPDecoder
from fairemg.hf.module.encoders.cnn import CNNEncoder
from fairemg.hf.module.encoders.tds import TDSEncoder
from fairemg.hf.module.encoders.wav2vec2 import Wav2Vec2EncoderHF
from fairemg.hf.module.featurizers.conv import ConvFeaturizerHF
from fairemg.hf.module.featurizers.spectrogram import SpectrogramFeaturizer
from fairemg.hf.module.wav2vec2.configuration_wav2vec2 import (
    Wav2Vec2Config as HFWav2Vec2Config,
)
from fairemg.hf.module.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2PreTrainedModel as HFWav2Vec2PreTrainedModel,
)

FEATURIZER_MAP: dict[str, tuple[type[nn.Module], type[ModuleConfig]]] = {
    "conv_hf": (ConvFeaturizerHF, ConvFeaturizerConfig),
    "spectrogram": (SpectrogramFeaturizer, SpectrogramFeaturizerConfig),
}
ENCODER_MAP: dict[str, tuple[type[nn.Module], type[ModuleConfig]]] = {
    "wav2vec2_hf": (Wav2Vec2EncoderHF, Wav2Vec2EncoderConfig),
    "cnn": (CNNEncoder, CNNEncoderConfig),
    "tds": (TDSEncoder, TDSEncoderConfig),
}
ADAPTER_MAP: dict[str, tuple[type[nn.Module], type[ModuleConfig]]] = {
    "identity": (IdentityAdapter, IdentityAdapterConfig),
    "mlp": (MLPAdapter, MLPAdapterConfig),
}
DECODER_MAP: dict[str, tuple[type[nn.Module], type[ModuleConfig]]] = {
    "identity": (IdentityDecoder, IdentityDecoderConfig),
    "pooled_mlp": (PooledMLPDecoder, PooledMLPDecoderConfig),
    "linear": (LinearDecoder, LinearDecoderConfig),
}


# Inheriting from HF's Wav2Vec2PreTrainedModel instead of
# nn.Module for now since we are still using the HF trainer,
# which expects certain HF components
class Trainable(HFWav2Vec2PreTrainedModel):
    def __init__(self, config: TrainableConfig):
        # Dummy HF Wav2Vec2Config to make HF happy
        super().__init__(HFWav2Vec2Config())

        self.fairemg_config = config


class Model(Trainable):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        assert isinstance(self.fairemg_config, ModelConfig)
        self.fairemg_config: ModelConfig
        self.compiler_config: CompilerConfig = self.fairemg_config.compiler_config

        self.rng = random.Random(self.fairemg_config.seed)

        featurizers = {}
        for device, featurizer_config in self.fairemg_config.featurizers.items():
            featurizer_class, featurizer_config_class = FEATURIZER_MAP[
                featurizer_config.name
            ]
            assert isinstance(featurizer_config, featurizer_config_class)
            featurizers[device] = featurizer_class(featurizer_config)
        encoder_class, encoder_config_class = ENCODER_MAP[
            self.fairemg_config.encoder.name
        ]
        assert isinstance(self.fairemg_config.encoder, encoder_config_class)
        adapter_class, adapter_config_class = ADAPTER_MAP[
            self.fairemg_config.adapter.name
        ]
        assert isinstance(self.fairemg_config.adapter, adapter_config_class)
        decoder_class, decoder_config_class = DECODER_MAP[
            self.fairemg_config.decoder.name
        ]
        assert isinstance(self.fairemg_config.decoder, decoder_config_class)

        self.featurizers = nn.ModuleDict(featurizers)
        self.encoder = encoder_class(self.fairemg_config.encoder)
        self.adapter = adapter_class(self.fairemg_config.adapter)
        self.decoder = decoder_class(self.fairemg_config.decoder)

        # Initialize components from pretrained weights, if applicable
        for device, featurizer_config in self.fairemg_config.featurizers.items():
            if featurizer_config.path_to_initialize_weights:
                # mypy doesn't think safe_open can be used as a context manager
                # (maybe because it's written in Rust and doesn't have the right typing?)
                # but this is the usage in the documentation:
                # https://github.com/huggingface/safetensors/tree/v0.4.1
                with safe_open(
                    featurizer_config.path_to_initialize_weights,
                    framework="pt",
                ) as f:  # type: ignore[attr-defined]
                    featurizer_key_prefix = featurizer_config.key_to_select_weights
                    featurizer_state_dict = {
                        key[len(featurizer_key_prefix) :]: f.get_tensor(key)
                        for key in f.keys()
                        if key.startswith(featurizer_key_prefix)
                    }

                    new_featurizer_state_dict = {}
                    for key, value in featurizer_state_dict.items():
                        # Rename the keys here
                        new_key = key.replace("_orig_mod.", "")
                        new_featurizer_state_dict[new_key] = value

                    self.featurizers[device].load_state_dict(new_featurizer_state_dict)
            if self.fairemg_config.encoder.path_to_initialize_weights:
                with safe_open(
                    self.fairemg_config.encoder.path_to_initialize_weights,
                    framework="pt",
                ) as f:  # type: ignore[attr-defined]
                    encoder_key_prefix = (
                        self.fairemg_config.encoder.key_to_select_weights
                    )
                    encoder_state_dict = {
                        key[len(encoder_key_prefix) :]: f.get_tensor(key)
                        for key in f.keys()
                        if key.startswith(encoder_key_prefix)
                    }

                    new_encoder_state_dict = {}
                    for key, value in encoder_state_dict.items():
                        # Rename the keys here
                        new_key = key.replace("_orig_mod.", "")
                        new_encoder_state_dict[new_key] = value

                    self.encoder.load_state_dict(new_encoder_state_dict)
            if self.fairemg_config.adapter.path_to_initialize_weights:
                with safe_open(
                    self.fairemg_config.adapter.path_to_initialize_weights,
                    framework="pt",
                ) as f:  # type: ignore[attr-defined]
                    adapter_key_prefix = (
                        self.fairemg_config.adapter.key_to_select_weights
                    )
                    adapter_state_dict = {
                        key[len(adapter_key_prefix) :]: f.get_tensor(key)
                        for key in f.keys()
                        if key.startswith(adapter_key_prefix)
                    }

                    new_adapter_state_dict = {}
                    for key, value in adapter_state_dict.items():
                        # Rename the keys here
                        new_key = key.replace("_orig_mod.", "")
                        new_adapter_state_dict[new_key] = value

                    self.adapter.load_state_dict(new_adapter_state_dict)
            if self.fairemg_config.decoder.path_to_initialize_weights:
                with safe_open(
                    self.fairemg_config.decoder.path_to_initialize_weights,
                    framework="pt",
                ) as f:  # type: ignore[attr-defined]
                    decoder_key_prefix = (
                        self.fairemg_config.decoder.key_to_select_weights
                    )
                    decoder_state_dict = {
                        key[len(decoder_key_prefix) :]: f.get_tensor(key)
                        for key in f.keys()
                        if key.startswith(decoder_key_prefix)
                    }

                    new_decoder_state_dict = {}
                    for key, value in decoder_state_dict.items():
                        # Rename the keys here
                        new_key = key.replace("_orig_mod.", "")
                        new_decoder_state_dict[new_key] = value

                    self.decoder.load_state_dict(new_decoder_state_dict)

        if (
            self.compiler_config.should_use
            and not self.compiler_config.should_do_end_to_end_compile
        ):
            self.encoder = self.compile_module(self.encoder)  # type: ignore[assignment]
            self.adapter = self.compile_module(self.adapter)  # type: ignore[assignment]
            self.decoder = self.compile_module(self.decoder)  # type: ignore[assignment]

    @classmethod
    def build(cls, config: ModelConfig) -> "Model":
        model = cls(config=config)
        return model

    def compile_module(self, module: nn.Module) -> nn.Module:
        # Silencing the ```error: Incompatible return value type (got "Callable[..., Any]", expected Module)  [return-value]```
        # In general, `torch.compile` returns a callable but we are returning a module (which is a specialized callable).
        return torch.compile(  # type: ignore
            model=module,
            **self.compiler_config.get_kwargs(),  # type: ignore[arg-type]
        )
