# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
from dataclasses import asdict, dataclass

import pandas as pd
import psutil
import torch

from fairemg.utils.dist import get_rank, is_main_process


@dataclass
class ModelStepMetric:
    time_to_do_model_steps_in_ms: int
    num_steps_to_time_model: int


@dataclass
class ProfilerMetrics:
    time_to_load_first_batch_in_ms: int
    model_step_metric: ModelStepMetric

    def log_to_file(self, file_to_write_to: str):
        if is_main_process():
            log = asdict(self)
            log["rank"] = get_rank()
            with open(file_to_write_to, "a") as f:
                f.write(json.dumps(log))
                f.write("\n")


def get_memory_usage(prefix: str = "") -> dict[str, str | int | float]:
    memory = {
        "stage": prefix,
        "rank": get_rank(),
        "log_key": "memory",  # will be using this for filtering through the logs
        "cuda_memory_allocated_GB": torch.cuda.memory_allocated(),
        "cuda_max_memory_allocated_GB": torch.cuda.max_memory_allocated(),
        "cuda_memory_reserved_GB": torch.cuda.memory_reserved(),
        "cuda_max_memory_reserved_GB": torch.cuda.max_memory_reserved(),
        "cpu_memory_rss_GB": psutil.Process().memory_info().rss,
    }
    for key in memory:
        if key.endswith("_GB"):
            memory[key] = memory[key] / (1024**3)
    return memory


def log_memory_usage(prefix: str = ""):
    if is_main_process():
        print(get_memory_usage(prefix=prefix))


def log_memory_usage_to_file(file_to_write_to: str, prefix: str = ""):
    if is_main_process():
        with open(file_to_write_to, "a") as f:
            log = get_memory_usage(prefix=prefix)
            print(log)
            f.write(json.dumps(log))
            f.write("\n")


def get_time_and_peak_memory(profile_path: str) -> dict[str, float]:
    data = []
    with open(profile_path) as f:
        for line in f:
            data.append(json.loads(line))
    df = pd.DataFrame.from_records(data[:-1])
    cuda_max_memory_allocated_GB = df["cuda_max_memory_allocated_GB"].max()
    model_step_metric = data[-1]["model_step_metric"]
    time_per_step_in_ms = (
        model_step_metric["time_to_do_model_steps_in_ms"]
        / model_step_metric["num_steps_to_time_model"]
    )
    return {
        "time_per_step_in_ms": time_per_step_in_ms,
        "cuda_max_memory_allocated_GB": cuda_max_memory_allocated_GB,
    }
