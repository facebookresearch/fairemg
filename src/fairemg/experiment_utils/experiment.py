# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
import logging
import multiprocessing
import pickle
import shutil
import time
from collections import UserDict, defaultdict
from functools import cached_property
from pathlib import Path
from typing import Any, Iterator, Optional

import pandas as pd
from attrs import asdict, define

from fairemg.experiment_utils.metadata import ExperimentState, Metadata
from fairemg.experiment_utils.slurm import SlurmJob
from fairemg.utils.asset_manager import AssetManager, get_asset_manager
from fairemg.utils.cluster import Cluster, infer_cluster

asset_manager: AssetManager = get_asset_manager()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

LogType = dict[str, Any]

cluster: Cluster = infer_cluster()


def parse_line_as_json(line: str) -> LogType | None:
    """Parse a line as JSON string. Return None if the line is not valid JSON."""
    log: LogType | None
    try:
        log = json.loads(line.strip())
    except json.JSONDecodeError:
        log = None
    return log


def parse_log_file(file_path: Path) -> Iterator[LogType]:
    """Open a log file, parse its contents and return `logs`.

    Args:
        file_path (Path): file to read from

    Returns:
        Iterator[LogType]: Iterator over the logs
    """
    with open(file_path) as f:
        for line in f:
            log = parse_line_as_json(line)
            if log is not None:
                yield log


@define
class Experiment:
    cfg: dict[str, Any]
    metrics: dict[str, pd.DataFrame]
    log_dir: Path
    metadata: Metadata

    @classmethod
    def load_metadata(cls, log_dir: Path) -> Metadata:
        metadata_file = log_dir / "metadata.json"
        if metadata_file.exists():
            with open(metadata_file, "r") as f:
                metadata_dict = json.load(f)
            return Metadata.from_dict(metadata_dict)
        return Metadata.build()

    def save_metadata(self) -> None:
        metadata_file = self.log_dir / "metadata.json"
        metadata_dict = self.metadata.to_dict()
        with open(metadata_file, "w") as f:
            json.dump(metadata_dict, f)

    @classmethod
    def get_name_of_config_file(cls) -> str:
        return "fairemg_config.json"

    @classmethod
    def get_log_file_from_cfg(cls, cfg: dict[str, Any]) -> str:
        return cfg["logger"]["log_file"]

    @classmethod
    def get_path_to_log_dir(cls, cfg: dict[str, Any]) -> Path:
        return cfg["logger"]["output_dir"]

    @classmethod
    def from_log_dir(cls, log_dir: Path) -> Optional["Experiment"]:
        cfg = cls.load_config_from_dir(log_dir=log_dir)
        if not cfg:
            return None
        return cls.from_cfg(cfg=cfg, log_dir=log_dir)

    @classmethod
    def from_cfg(
        cls, cfg: dict[str, Any], log_dir: Path | None = None
    ) -> Optional["Experiment"]:

        log_file = (
            log_dir / "log.jsonl"
            if log_dir
            else Path(Experiment.get_log_file_from_cfg(cfg=cfg))
        )

        # If the job did not run, the log file might not exist
        if not log_file.exists():
            logger.warning(
                f"cluster={cluster.value} | log_file={log_file} does not exist. "
                "Returning an empty Experiment object."
            )
            return None

        assert isinstance(log_file, Path)
        log_dir = log_file.parent

        # Check if parquet files exist and are newer than the log file
        parquet_files = list(log_dir.glob("*_metric.parquet"))
        log_file_mtime = log_file.stat().st_mtime

        if parquet_files and all(
            file.stat().st_mtime > log_file_mtime for file in parquet_files
        ):
            # All parquet files are newer than the log file, so we use them
            metrics = Experiment.load_metrics_from_parquet(log_dir)
        else:
            # Either no parquet files or some are older than the log file
            metrics = Experiment.compute_metrics_from_log_file(log_file=log_file)

        metadata = Experiment.load_metadata(log_dir)

        return Experiment(
            cfg=cfg,
            metrics=metrics,
            log_dir=log_dir,
            metadata=metadata,
        )

    @classmethod
    def load_metrics_from_parquet(cls, log_dir: Path) -> dict[str, pd.DataFrame]:
        metrics = {}
        for file in log_dir.glob("*_metric.parquet"):
            mode = file.stem.replace("_metric", "")
            metrics[mode] = pd.read_parquet(file)
        return metrics

    @classmethod
    def load_config_from_dir(cls, log_dir: Path) -> dict[str, Any] | None:
        config: dict[str, Any] | None = cls._load_config_from_file(
            path_to_config_file=cls.get_path_to_config_file(log_dir=log_dir),
        )
        return config

    @classmethod
    def get_path_to_config_file(cls, log_dir: Path) -> Path:
        return log_dir / cls.get_name_of_config_file()

    @classmethod
    def _load_config_from_file(cls, path_to_config_file: Path) -> dict[str, Any] | None:
        if Path(path_to_config_file).exists():
            with open(path_to_config_file) as f:
                for line in f:
                    config = parse_line_as_json(line)
                    if config:
                        break
                else:
                    logger.info(
                        f"cluster={cluster.value} | path_to_config_file={str(path_to_config_file)} does not contain the config."
                    )
                    return None
            return config
        else:
            logger.info(
                f"cluster={cluster.value} | path_to_config_file={str(path_to_config_file)} is missing."
            )
            return None

    @classmethod
    def compute_metrics(cls, list_of_logs: list[LogType]) -> dict[str, pd.DataFrame]:
        records = defaultdict(list)
        metric_to_search_for = "loss"
        for log in list_of_logs:
            # we have two kind of logs in the log file
            # 1. standard train / eval logs - these have a key called "loss" or "{mode}_loss"
            # 2. timing logs - these have a key called "train_runtime". Not]
            # that while the eval logs also track f"{mode}_runtime", the
            # are part of the standard eval logs (from point 1) so we don't
            # handle them separetly here.
            # we start by handling the second kind of logs here and reuse
            # the existing logic to handle the first kind of logs

            if "train_runtime" in log:
                # this is a timing log - we don't need to do anything here.
                mode = "train_"
                log = {
                    metric_name.removeprefix(mode): metric_val
                    for metric_name, metric_val in log.items()
                }
                mode = f"{mode}profile"
            else:
                candidate_modes = [
                    metric_name.removesuffix(metric_to_search_for)
                    for metric_name in log
                    if metric_name.endswith(metric_to_search_for)
                ]
                assert len(candidate_modes) == 1
                mode = candidate_modes[0]
                if not mode:
                    # train mode
                    mode = "train"
                else:
                    # This is an untested branch
                    log = {
                        metric_name.removeprefix(mode): metric_val
                        for metric_name, metric_val in log.items()
                    }
                    mode = mode[:-1]
            records[mode].append(log)

        return {
            mode: pd.DataFrame.from_records(record_list)
            for mode, record_list in records.items()
        }

    @classmethod
    def compute_metrics_from_log_file(cls, log_file: Path) -> dict[str, pd.DataFrame]:
        list_of_logs = [line for line in parse_log_file(log_file)]  # noqa: C416
        return cls.compute_metrics(list_of_logs=list_of_logs)

    def build_slurm_job(self) -> SlurmJob:
        return SlurmJob.build(
            job_id=self.cfg["setup"]["slurm_id"],
        )

    def kill_slurm_job(self) -> str:
        slurm_job = self.build_slurm_job()
        return slurm_job.kill_job()

    def save_metrics_as_parquet(self) -> None:
        log_file_path = self.log_dir / "log.jsonl"
        for mode, df in self.metrics.items():
            file_name = f"{mode}_metric.parquet"
            file_path = self.log_dir / file_name

            should_save = True

            if file_path.exists() and log_file_path.exists():
                parquet_mtime = file_path.stat().st_mtime
                log_mtime = log_file_path.stat().st_mtime

                if parquet_mtime > log_mtime:
                    should_save = False

            if should_save:
                df.to_parquet(file_path)

    def to_bytes(self) -> bytes:
        """Serialize the Experiment object to bytes."""
        data = asdict(self)
        return pickle.dumps(data)

    @classmethod
    def from_bytes(cls, data: bytes) -> "Experiment":
        """Deserialize bytes into an Experiment object."""
        deserialized_data = pickle.loads(data)
        return cls(**deserialized_data)

    @cached_property
    def id(self) -> str:
        if "id" in self.cfg:
            return self.cfg["id"]
        return self.cfg["setup"]["id"]

    def delete_all_checkpoint_folders(self) -> None:
        for checkpoint_path in self.get_all_checkpoints():
            logger.info(f"Deleting {checkpoint_path} from NFS...")
            shutil.rmtree(checkpoint_path)

    def get_all_checkpoints(self) -> list[Path]:
        log_dir = Path(self.get_path_to_log_dir(cfg=self.cfg))

        return [  # noqa: C416
            checkpoint_path
            for checkpoint_path in log_dir.glob("checkpoint-*")
            if checkpoint_path.is_dir()
        ]

    def _should_upload_file(self, file_path: Path) -> bool:
        if file_path not in self.metadata.uploaded_filepaths:
            return True
        return file_path.stat().st_mtime > self.metadata.uploaded_filepaths[file_path]

    def _update_metadata(self, file_path: Path) -> None:
        self.metadata.uploaded_filepaths[file_path] = file_path.stat().st_mtime

    def set_state(self, state: ExperimentState) -> None:
        self.metadata.state = state
        self.save_metadata()

    def get_state(self) -> ExperimentState:
        return self.metadata.state


class ExperimentDict(UserDict):
    def __init__(self):
        super().__init__()
        self.errors: dict[str, str] = {}

    @classmethod
    def from_exp_id_list(
        cls,
        exp_id_list: list[str],
        num_processes: int | None = None,
    ) -> "ExperimentDict":
        exp_dict = cls()
        exp_dict._load_experiments(
            Path(asset_manager.log_dir.path),
            exp_id_list,
            num_processes,
        )
        return exp_dict

    def _load_experiment(
        self, args: tuple[Path, str]
    ) -> tuple[str, Experiment | None, str | None]:
        log_dir, exp_id = args
        try:
            exp = Experiment.from_log_dir(log_dir=log_dir / exp_id)
            if exp:
                return exp_id, exp, None
            else:
                error_msg = (
                    f"Experiment is None when loading the experiment id: {exp_id}"
                )
                return exp_id, None, error_msg
        except Exception as e:
            error_msg = f"Exception {type(e).__name__}: {str(e)} when loading the experiment id: {exp_id}"
            return exp_id, None, error_msg

    def _load_experiments(
        self,
        log_dir: Path,
        exp_id_list: list[str],
        num_processes: int | None = None,
    ):
        start_time = time.time()
        num_processes = num_processes or multiprocessing.cpu_count()

        with multiprocessing.Pool(processes=num_processes) as pool:
            args = [(log_dir, exp_id) for exp_id in exp_id_list]
            results = pool.map(self._load_experiment, args)

        for exp_id, exp, error_msg in results:
            if exp is not None:
                self.data[exp_id] = exp
            if error_msg:
                self.errors[exp_id] = error_msg

        logger.info(f"Loading time: {time.time() - start_time:.2f} seconds")
        logger.info(f"Successfully loaded {len(self.data)} experiments")
        logger.info(f"Encountered {len(self.errors)} errors")
