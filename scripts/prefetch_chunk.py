#!/usr/bin/env python
"""Download one manifest chunk and exit.

Parallel A/B arms all train on the same chunk. Letting each of them call
``ShardPool.ensure`` would have four processes downloading the same ~30 GB
into the same directory at once -- wasted bandwidth at best, and a race on
the partial files at worst. Fetching it once up front makes every arm's
``ensure`` a no-op, so they start stepping immediately and on identical data.

    python scripts/prefetch_chunk.py --config configs/... --chunk 0
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protein_flow.config import load_config
from protein_flow.data.shard_manifest import ShardManifest
from protein_flow.data.shard_rotation import ShardPool


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--chunk", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    config = load_config(args.config)
    rotation = config.data.rotation
    manifest = ShardManifest.load(Path(rotation.manifest_path))
    pool = ShardPool(
        manifest,
        rotation.local_dir,
        min_free_gb=rotation.min_free_gb,
        retries=rotation.download_retries,
        verify=rotation.verify_downloads,
        download_timeout_seconds=rotation.download_timeout_minutes * 60,
    )
    pool.ensure(args.chunk)
    resident = pool.resident_files(args.chunk)
    print(f"chunk {args.chunk}: {len(resident)}/{len(manifest.chunks[args.chunk])} shard(s) resident")
    return 0 if resident else 1


if __name__ == "__main__":
    raise SystemExit(main())
