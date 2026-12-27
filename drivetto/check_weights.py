"""Compare local assets with the NAVSIM reference files without loading any model."""

import hashlib
import os
from pathlib import Path
import argparse

EXPECTED = {
    "DRIVETTO_CHAINFLOW_CKPT": "4fe5f3a764e29c9ee8e42d95246edad3fce8cc2f1ec60360669eed5f6c0edac4",
    "DRIVETTO_DRIVOR_V1": "257fa93d0145b6a67542f41eb1b02258649639ecee1b5a9a1f45e463594a26c8",
    "DRIVETTO_DRIVOR_V2": "fecabf4cecae5dee09387f242f139280b13facfea51ab3697af9dd07ae3a1b71",
    "DRIVETTO_BACKBONE": "dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d",
}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=["navtest_pdms", "navtest_epdms", "navhard_epdms"], required=True
    )
    args = parser.parse_args()
    skip = "DRIVETTO_DRIVOR_V2" if args.profile == "navtest_pdms" else "DRIVETTO_DRIVOR_V1"
    success = True
    for key, expected in EXPECTED.items():
        if key == skip:
            continue
        path = Path(os.getenv(key, ""))
        status = (
            "missing"
            if not path.is_file()
            else ("match" if digest(path) == expected else "different")
        )
        print(key, status)
        success = success and status == "match"
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
