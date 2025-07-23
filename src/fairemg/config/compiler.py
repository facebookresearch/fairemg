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
class CompilerConfig(BaseConfig):
    should_use: bool = field(
        default=True,
        metadata={"help": """Wether to use torch.compile."""},
    )

    should_do_end_to_end_compile: bool = field(
        default=False,
        metadata={
            "help": """Wether we should compile the model end-to-end or
            layerwise. Layerwise compilation is used for multidevice
            pretraining since the `featurizer` is specific for each
            device and hence is not compiled. Note that for now, we have
            switched to layer-wise compile for all the models."""
        },
    )

    full_graph: bool = field(
        default=True,
        metadata={"help": """Wether the full graph is compilable."""},
    )

    triton_cudagraphs: bool = field(
        default=False,
        metadata={"help": """Wether to use triton cudagraphs."""},
    )

    max_autotune: bool = field(
        default=True,
        metadata={"help": """Wether to enable max autotune."""},
    )

    epilogue_fusion: bool = field(
        default=True,
        metadata={"help": """Wether to enable epilogue fusion."""},
    )

    shape_padding: bool = field(
        default=True,
        metadata={"help": """Wether to enable shape padding."""},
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
    def build_disabled_config(cls) -> "CompilerConfig":
        return cls(should_use=False)

    @classmethod
    def build_config_for_cc(cls) -> "CompilerConfig":
        return cls(
            should_use=True,
            should_do_end_to_end_compile=False,
            full_graph=True,
            triton_cudagraphs=False,
            max_autotune=False,
            epilogue_fusion=True,
            shape_padding=True,
        )

    def get_kwargs(self) -> dict[str, bool | dict[str, bool]]:
        return {
            "fullgraph": self.full_graph,
            "options": {
                "triton.cudagraphs": self.triton_cudagraphs,
                "max_autotune": self.max_autotune,
                "epilogue_fusion": self.epilogue_fusion,
                "shape_padding": self.shape_padding,
            },
        }
