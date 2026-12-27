import json
import os
from pathlib import Path
import stat


def atomic(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def ensure_fifo(path):
    path = Path(path)
    try:
        os.mkfifo(path)
    except FileExistsError:
        pass
    if not stat.S_ISFIFO(path.lstat().st_mode):
        raise ValueError("Existing IPC path is not a FIFO: " + str(path))
