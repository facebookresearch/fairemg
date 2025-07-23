# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import warnings
from typing import Any


def raise_warning_for_functions_not_supported_on_rsc():
    warnings.warn(
        "The function is a stopgap solution and will be removed once we migrate to RSC.",
        DeprecationWarning,
        stacklevel=2,
    )


def raise_warning_for_deprecated_logic(message: str) -> None:
    warnings.warn(
        message,
        DeprecationWarning,
        stacklevel=2,
    )


def raise_warning_about_overriding_config(
    class_name: str, previous_values: dict[str, Any], new_values: dict[str, Any]
) -> None:
    message = f"Overriding the following config fields in {class_name}: \n"
    for key, prev_val in previous_values.items():
        message += f"\t {key}: from {prev_val} to {new_values[key]} \n"

    warnings.warn(
        message,
        RuntimeWarning,
        stacklevel=2,
    )
