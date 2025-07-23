# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
from attrs import frozen

EMULATION_TAGS: list[str] = []


@frozen
class Device:
    name: str
    channels: int
    frequency_hz: int
    imu_available: bool
    emulation: str = ""

    def apply_emulation(self, t: torch.Tensor) -> torch.Tensor:
        return t


@frozen
class SEMGRD(Device):
    name: str = "semgrd"
    channels: int = 16
    frequency_hz: int = 2000
    imu_available: bool = True


@frozen
class SEMGRDTwoHands(Device):
    name: str = "semgrd_two_hands"
    channels: int = 32
    frequency_hz: int = 2000
    imu_available: bool = False


DEVICE_NAME_TO_DEVICE_MAP: dict[str, Device] = {
    "semgrd": SEMGRD(),
    "semgrd_two_hands": SEMGRDTwoHands(),
}


def get_emg_devices_from_corpora(corpus_ids: list[str]) -> dict[str, str]:
    """Return dictionary of devices for each corpus_id.

    Any given device can only have one corpus associated."""
    devices = {}
    devices_to_corpus_ids = {}
    seen = set()
    for corpus_id in corpus_ids:
        corpus_id_parts = corpus_id.split("_")
        found_device = False
        for corpus_id_part in corpus_id_parts:
            if corpus_id_part in DEVICE_NAME_TO_DEVICE_MAP:
                seen.add(corpus_id_part)
                found_device = True
                devices[corpus_id] = corpus_id_part
                devices_to_corpus_ids[corpus_id_part] = corpus_id
                break
        if not found_device:
            raise ValueError(f"Could not find device for corpus_id {corpus_id}")
    return devices
