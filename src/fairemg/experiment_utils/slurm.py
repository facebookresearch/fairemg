# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import subprocess

from attrs import define


def run_command(command: str) -> str:
    return subprocess.check_output(command, shell=True).decode("utf-8").rstrip()


@define
class SlurmJob:
    job_id: str
    job_name: str
    state: str

    @classmethod
    def build(cls, job_id: str) -> "SlurmJob":
        command = f"sacct --format='JobID,JobName%300,State' -j {job_id}"
        result = run_command(command)
        keys = ["job_id", "job_name", "state"]
        info = {  # noqa: C416
            key: value for (key, value) in zip(keys, result.split("\n")[2].split())
        }
        return cls(**info)

    def kill_job(self) -> str:
        command = f"scancel {self.job_id}"
        return run_command(command)
