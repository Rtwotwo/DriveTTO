"""Translate only the current HUGSIM navigation scalar; no route lookup.

HUGSIM: right=0, left=1, straight=2.
NAVSIM training input: [left, straight, right, unknown].
"""

from numbers import Integral
import numpy as np

VERSION = "observed"
COMMAND_MAP = (2, 0, 1)


def encode_command(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError("HUGSIM navigation command must be an integer in {0,1,2}")
    if int(value) not in (0, 1, 2):
        raise ValueError("Unsupported HUGSIM navigation command: " + str(value))
    result = np.zeros(4, dtype=np.int64)
    result[COMMAND_MAP[int(value)]] = 1
    return result
