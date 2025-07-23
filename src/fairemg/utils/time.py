# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import datetime
import time

TIME_FORMAT: str = "%I:%M:%S%p %Z %b %d, %Y"  # 10:21:14PM EST Mar 04, 2020


def to_datetime(str_time: str):
    return datetime.datetime.strptime(str_time, TIME_FORMAT)


def get_current_time_str():
    return time.strftime(TIME_FORMAT)
