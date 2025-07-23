# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
from attrs import define


@define
class ComputeDevice:
    name: str = "compute_device"

    @classmethod
    def build(cls) -> "ComputeDevice":
        if torch.cuda.is_available():
            return GPU.build()
        else:
            return CPU()

    def supports_bf16(self) -> bool:
        raise NotImplementedError

    def supports_tf32(self) -> bool:
        raise NotImplementedError


@define
class CPU(ComputeDevice):
    name: str = "cpu"

    def supports_bf16(self) -> bool:
        return False

    def supports_tf32(self) -> bool:
        return False


@define
class GPU(ComputeDevice):
    name: str
    major_version: int  # major version of the device

    @classmethod
    def build(cls) -> "GPU":
        device = torch.device("cuda")
        device_properties = torch.cuda.get_device_properties(device)
        # Example of `device_properties`: _CudaDeviceProperties(name='NVIDIA A100-SXM4-80GB', major=8, minor=0, total_memory=81228MB, multi_processor_count=108)
        name = device_properties.name
        assert isinstance(name, str)
        major_version = device_properties.major
        assert isinstance(major_version, int)

        return cls(name=name, major_version=major_version)

    def supports_bf16(self) -> bool:
        return self.major_version >= 8

    def supports_tf32(self) -> bool:
        return self.major_version >= 8
