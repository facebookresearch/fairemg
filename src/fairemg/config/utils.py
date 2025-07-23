# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import field
from enum import Enum
from typing import Any


def list_field(default=None, metadata=None, init=True):
    return field(default_factory=lambda: default, metadata=metadata, init=init)


def value_to_hydra_cli_value(value: Any) -> str:
    """
    Converts values to values that can be parsed by the
    Hydra CLI overrides based on the type of value.
    """
    if value is None:
        return "null"
    elif isinstance(value, Enum):
        return value.name
    elif isinstance(value, str):
        return f'"{value}"'
    elif isinstance(value, bool):
        return f"{value}".lower()
    elif isinstance(value, list):
        return f"{value}".replace(" ", "")
    elif isinstance(value, (int, float)):
        return f"{value}"
    else:
        raise ValueError(f"Unsupported type: {type(value)}")
