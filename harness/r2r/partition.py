"""Real-pool partition discipline (doc 7.1): GUI-Odyssey and unused
AndroidControl/AITZ splits must be split ONCE, deterministically, into
recollect-half / eval-half before any use.  Split indices are committed to the
repo (they are tiny) and referenced by every recollect draw.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Iterable

SALT_V1 = "r2r-pool-v1"


def assign(item_id: str, salt: str = SALT_V1) -> str:
    h = int(hashlib.sha256(f"{salt}:{item_id}".encode()).hexdigest(), 16)
    return "recollect" if h % 2 == 0 else "eval"


def partition(ids: Iterable[str], salt: str = SALT_V1) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"recollect": [], "eval": []}
    for i in ids:
        out[assign(i, salt)].append(i)
    return out


def write_partition(ids: Iterable[str], out_path: str, pool_name: str,
                    salt: str = SALT_V1) -> dict[str, int]:
    parts = partition(ids, salt)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"pool": pool_name, "salt": salt, **parts}, f, ensure_ascii=False, indent=1)
    return {k: len(v) for k, v in parts.items()}


def main() -> None:
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="deterministic recollect/eval split")
    ap.add_argument("--pool-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids-file", help="one id per line; default: stdin")
    args = ap.parse_args()

    src = open(args.ids_file, encoding="utf-8") if args.ids_file else sys.stdin
    ids = [line.strip() for line in src if line.strip()]
    counts = write_partition(ids, args.out, args.pool_name)
    print(json.dumps({"pool": args.pool_name, "counts": counts}))


if __name__ == "__main__":
    main()
