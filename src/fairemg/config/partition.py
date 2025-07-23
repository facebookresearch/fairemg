# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import uuid
from pathlib import Path

from attrs import frozen

from fairemg.config.emg_device import (
    DEVICE_NAME_TO_DEVICE_MAP,
    EMULATION_TAGS,
    Device,
    get_emg_devices_from_corpora,
)
from fairemg.utils.asset_manager import get_asset_manager

asset_manager = get_asset_manager()


@frozen
class CorpusWithEmulationTag:
    corpus_id: str
    emulation: str
    emg_device: Device

    @classmethod
    def build(
        cls,
        corpus_id: str,
        emulation: str = "",
    ) -> "CorpusWithEmulationTag":
        assert not emulation or emulation in EMULATION_TAGS
        full_emg_device = get_emg_devices_from_corpora([corpus_id])[corpus_id] + (
            f"_{emulation}" if emulation else ""
        )
        assert (
            full_emg_device in DEVICE_NAME_TO_DEVICE_MAP
        ), f"{full_emg_device} is not a known device!"

        return CorpusWithEmulationTag(
            corpus_id=corpus_id,
            emulation=emulation,
            emg_device=DEVICE_NAME_TO_DEVICE_MAP[full_emg_device],
        )

    def __str__(self) -> str:
        e_str = f"_{self.emulation}" if self.emulation else ""
        return f"{self.corpus_id}{e_str}"


@frozen
class PartitionConfig:
    full_path: Path
    human_readable_name: str
    corpora: list[CorpusWithEmulationTag] | None
    samples_per_shard: int | None
    emg_window_duration: float | None
    emg_stride_duration: float | None

    @classmethod
    def build(
        cls,
        path_to_partition: Path | None = None,
        full_path_str_override: str | None = None,
        corpora: list[CorpusWithEmulationTag] | None = None,
        samples_per_shard: int | None = None,
        emg_window_duration: float | None = None,
        emg_stride_duration: float | None = None,
    ) -> "PartitionConfig":
        """Builds Partition path/name config.

        If `full_path_str_override` is provided, that is used as the
        full partition name, and no other field may be specified.
        This may be used to specify partitions in
        locations other than the default.

        If `full_path_str_override` is not provided, then the following fields
        must be provided:
        `corpora`, `samples_per_shard`, `emg_window_duration`, `emg_stride_duration`.
        """

        if full_path_str_override:
            if not (
                path_to_partition is None
                and corpora is None
                and samples_per_shard is None
                and emg_window_duration is None
                and emg_stride_duration is None
            ):
                raise ValueError(
                    "If `full_path_str_override` is provided then all other fields must be None."
                )
            if len(full_path_str_override) >= 255:
                raise ValueError("Paths must be < 255 characters")
            # set full_path directly as specified
            full_path = Path(full_path_str_override)
            human_readable_name = str(full_path.name)
        else:
            if (
                corpora is None
                or samples_per_shard is None
                or emg_window_duration is None
                or emg_stride_duration is None
            ):
                raise ValueError(
                    "If `full_path_str_override` is not provided then the following fields -- "
                    "`corpora`, `samples_per_shard`, `emg_window_duration`, and `emg_stride_duration`"
                    "-- must be provided"
                )
            if path_to_partition and len(str(path_to_partition)) >= (255 - 36 - 1):
                # len(uuid5()) = 36, and 1 trailing slash could be added to prefix
                raise ValueError(
                    "path_to_partition must be less than 218 (= 255 - 36 - 1) "
                    f"characters, got {len(str(path_to_partition))}"
                )
            human_readable_name = _mk_human_readable_name(
                corpora=corpora,
                emg_window_duration=emg_window_duration,
                emg_stride_duration=emg_stride_duration,
                samples_per_shard=samples_per_shard,
            )
            uuid_name = str(uuid.uuid5(uuid.NAMESPACE_OID, human_readable_name))

            if not path_to_partition:
                path_to_partition = Path(asset_manager.sharded_data_dir.path)
            full_path = path_to_partition / uuid_name

        return PartitionConfig(
            full_path=full_path,
            human_readable_name=human_readable_name,
            corpora=corpora,
            samples_per_shard=samples_per_shard,
            emg_window_duration=emg_window_duration,
            emg_stride_duration=emg_stride_duration,
        )

    @property
    def full_path_str_backcompat(self) -> str:
        return str(self.full_path)

    @property
    def name(self) -> str:
        return self.full_path.name


def _mk_human_readable_name(
    corpora: list[CorpusWithEmulationTag],
    emg_window_duration: float,
    emg_stride_duration: float,
    samples_per_shard: int,
) -> str:

    corpora_prefix = ""
    if corpora:
        sorted_corpora = sorted(corpora, key=lambda c: c.corpus_id)
        corpora_prefix = "__".join(str(c) for c in sorted_corpora)

    duration_str = stride_str = ""
    if emg_window_duration:
        duration_str = "_len_" + str(emg_window_duration).replace(".", "p") + "s"
    if emg_stride_duration:
        stride_str = "_stride_" + str(emg_stride_duration).replace(".", "p") + "s"

    samples_per_shard_str = ""
    if samples_per_shard:
        samples_per_shard_str = "_samples_per_shard_" + str(samples_per_shard)

    return f"{corpora_prefix}{duration_str}{stride_str}" f"{samples_per_shard_str}"
