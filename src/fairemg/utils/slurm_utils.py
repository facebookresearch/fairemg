# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from tabulate import tabulate


def is_running_in_slurm_job():
    return "SLURM_JOBID" in os.environ


def get_slurm_job_id():
    return int(os.environ.get("SLURM_JOBID"))


def get_node_rank():
    return int(os.environ.get("SLURM_NODEID"))


def get_slurm_num_nodes():
    return int(os.environ.get("SLURM_JOB_NUM_NODES"))


def get_local_task_rank():
    return int(os.environ.get("SLURM_LOCALID"))


def get_global_task_rank():
    return get_node_rank() * get_tasks_per_node() + get_local_task_rank()


def get_tasks_per_node():
    tasks_per_node = os.environ.get("SLURM_TASKS_PER_NODE")
    if "(" in tasks_per_node:
        tasks_per_node = tasks_per_node.split("(")[0]
    return int(tasks_per_node)


def get_world_size():
    return get_slurm_num_nodes() * get_tasks_per_node()


def get_cpus_per_task():
    return int(os.environ.get("SLURM_CPUS_PER_TASK"))


def get_total_cpus_per_node():
    return int(os.environ.get("SLURM_JOB_CPUS_PER_NODE"))


def is_master_node():
    return get_node_rank() == 0


def is_last_node():
    return get_node_rank() == (get_slurm_num_nodes() - 1)


def is_master_task():
    return is_master_node() and get_local_task_rank() == 0


def get_global_rank_info(job_rank, total_jobs) -> tuple[int, int]:
    """Get global rank and world size given job rank and total jobs."""
    global_rank = job_rank * get_tasks_per_node() + get_local_task_rank()
    global_world_size = get_tasks_per_node() * total_jobs
    return global_rank, global_world_size


def get_scratch_dir():
    try:
        job_id = os.environ["SLURM_JOB_ID"]
        return Path("/scratch/slurm_tmpdir") / job_id
    except KeyError:
        # not in slurm
        return Path(mkdtemp())


def query_slurm(array_job_id: str, cluster_cmd: str) -> dict[str, Any]:
    result = subprocess.run(
        [cluster_cmd, "sacct", "-j", str(array_job_id), "--json"],
        capture_output=True,
        text=True,
    )
    data = json.loads(result.stdout)
    return data


def print_single_job_info(job_info: list[dict[str, Any]]):
    status_counter: Counter = Counter()
    failed_jobs = []

    for job in job_info:
        status = job["state"]
        assert len(status) == 1
        status = status[0]
        status_counter[status] += 1

        if status == "FAILED":
            failed_jobs.append(job)

    # Print status counts
    print("Job Status Counts:")
    for key, count in status_counter.items():
        print(f"{key}: {count}")
    print(f"Total jobs: {len(job_info)}")

    # Print details of failed jobs
    print(f"Number of failed jobs: {len(failed_jobs)}")
    for job in failed_jobs:
        print(
            f"Job ID: {job['job_id']}, Array Job ID: {job['array_job_id']}, Task ID: {job['task_id']}"
        )
        print(f"State: {job['state']}, Exit Code Status: {job['exit_code_status']}")
        print(f"Submit Line: {job['submit_line']}")
        print(f"QoS: {job['qos']}")
        print(f"Stdout: {job['stdout']}")
        print(f"Stderr: {job['stderr']}")
        print("---")


def get_jobs_summary_by_qos_and_users(qos_list, user_list, cluster_cmd):
    qos_string = ",".join(qos_list)
    user_string = ",".join(user_list)

    result = subprocess.run(
        [
            cluster_cmd,
            "sacct",
            "-a",
            "-o",
            "ALL",
            "--state=PENDING,RUNNING,SUSPENDED",
            "--qos",
            qos_string,
            "--user",
            user_string,
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    # return result
    data = json.loads(result.stdout)

    job_stats = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: {"count": 0, "gpus": 0}))
    )

    for job in data["jobs"]:
        user = job["user"]
        qos = job["qos"]
        state = job["state"]["current"]
        assert len(state) == 1
        state = state[0]
        gpus = next(
            (
                item["count"]
                for item in job["tres"]["allocated"]
                if item["type"] == "gres" and item["name"] == "gpu"
            ),
            0,
        )

        job_stats[user][qos][state]["count"] += 1
        job_stats[user][qos][state]["gpus"] += gpus

    return dict(job_stats)


def print_job_stats_table(job_stats, qos_list, user_list):
    table_data = []
    headers = [
        "User",
        "QoS",
        "PENDING Jobs",
        "PENDING GPUs",
        "RUNNING Jobs",
        "RUNNING GPUs",
        "SUSPENDED Jobs",
        "SUSPENDED GPUs",
        "Total Jobs",
        "Total GPUs",
    ]

    qos_totals = defaultdict(lambda: defaultdict(int))
    grand_total = defaultdict(int)

    for user in user_list:
        for qos in qos_list:
            row = [user, qos]
            user_qos_total_jobs = 0
            user_qos_total_gpus = 0

            for state in ["PENDING", "RUNNING", "SUSPENDED"]:
                jobs = (
                    job_stats.get(user, {}).get(qos, {}).get(state, {}).get("count", 0)
                )
                gpus = (
                    job_stats.get(user, {}).get(qos, {}).get(state, {}).get("gpus", 0)
                )
                row.extend([jobs, gpus])
                user_qos_total_jobs += jobs
                user_qos_total_gpus += gpus
                qos_totals[qos][f"{state}_jobs"] += jobs
                qos_totals[qos][f"{state}_gpus"] += gpus
                qos_totals[qos]["total_jobs"] += jobs
                qos_totals[qos]["total_gpus"] += gpus
                grand_total[f"{state}_jobs"] += jobs
                grand_total[f"{state}_gpus"] += gpus

            row.extend([user_qos_total_jobs, user_qos_total_gpus])
            grand_total["total_jobs"] += user_qos_total_jobs
            grand_total["total_gpus"] += user_qos_total_gpus
            table_data.append(row)

    # Add QoS total rows
    for qos in qos_list:
        row = ["Total", qos]
        for state in ["PENDING", "RUNNING", "SUSPENDED"]:
            row.extend(
                [qos_totals[qos][f"{state}_jobs"], qos_totals[qos][f"{state}_gpus"]]
            )
        row.extend([qos_totals[qos]["total_jobs"], qos_totals[qos]["total_gpus"]])
        table_data.append(row)

    # Add Grand Total row
    grand_total_row = ["Grand Total", "All QoS"]
    for state in ["PENDING", "RUNNING", "SUSPENDED"]:
        grand_total_row.extend(
            [grand_total[f"{state}_jobs"], grand_total[f"{state}_gpus"]]
        )
    grand_total_row.extend([grand_total["total_jobs"], grand_total["total_gpus"]])
    table_data.append(grand_total_row)

    table_data.append(headers)

    print(tabulate(table_data, headers=headers, tablefmt="grid"))
