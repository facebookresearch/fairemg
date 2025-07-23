# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
from typing import Any

from omegaconf import DictConfig


def prettyprint_dict(d: dict):
    print(json.dumps(d, indent=4, sort_keys=True))


def flatten_dict(
    d: dict[str, Any], parent_key: str = "", sep: str = "."
) -> dict[str, Any]:
    """Flatten a given dict using a given seperator.
    Taken from https://stackoverflow.com/a/6027615/1353861

    Args:
        dictionary (Dict[str, Any]): dictionary to flatten.
        parent_key (str, optional): key for the parent node.
            This value is needed during the recursive function call and
            not when the user calls it. Defaults to "".
        sep (str, optional): seperator to use. Defaults to "#".

    Returns:
        Dict[str, Any]: Flattened dictionary.
    """

    items: list[tuple[str, Any]] = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def diff_of_list_of_configs(
    list_of_configs: list[dict[str, Any]], fields_to_ignore: list[str] | None = None
) -> dict[str, Any]:
    """Returns a dictionary of differences between a list of configs.

    Args:
        list_of_configs (List[dict[str, Any]]): List of configs to compare.

    Returns:
        dict[str, Any]: Dictionary of differences between the two configs.
    """

    diff = {}

    # dont compare the following keys as they are different across all
    # the experiment runs.
    keys_to_ignore = {
        "id",
        "logger.output_dir",
        "logger.log_file",
        "setup.script_id",
        "setup.date",
        "setup.slurm_id",
        "profiler.log_file",
        "profiler.output_dir",
    }
    if fields_to_ignore:
        keys_to_ignore.update(fields_to_ignore)

    list_of_dicts = [
        flatten_dict(config, sep=".")  # type: ignore[arg-type]
        # error: Argument 1 to "flatten_dict" has incompatible type "dict[str | bytes | int | Enum | float | bool, Any] | list[Any] | str | Any | None"; expected "dict[str, Any]"  [arg-type]
        for config in list_of_configs
    ]

    for d in list_of_dicts:
        for key, value in d.items():
            if key in keys_to_ignore:
                continue
            if isinstance(value, (list, dict)):
                value = str(value)
            if key not in diff:
                diff[key] = {value}
            else:
                diff[key].add(value)

    for key in list(diff.keys()):
        # pop off keys where the value does not vary
        if len(diff[key]) == 1:
            diff.pop(key)
        else:
            diff[key] = list(diff[key])  # type: ignore[assignment]
            # error: Incompatible types in assignment (expression has type "list[Any]", target has type "set[Any]")  [assignment]
            # for pretty print in a notebook

    return diff


def get_val_from_nested_dict(d: dict[str, Any] | DictConfig, nested_key: str) -> Any:
    val = d
    for key in nested_key.split("."):
        val = val.get(key, None)
    return val
