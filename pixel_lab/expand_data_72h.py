"""Expand bilingual corpus in PIXEL_DATA_DIR/packed for 72-hour zero-repetition pretraining (~28 GB train + ~3.5 GB anneal).

Appends fresh, strictly disjoint ClimbMix (EN) & FineWeb-2-Edu (JA) shards to manifest.json
and cleans raw downloaded parquet files after packing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pixel_lab.prepare_data import EN_REPO, JA_REPO, download_parallel, write_interleaved_shards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.environ.get("PIXEL_DATA_DIR", "./data/pixel_data"))
    args = ap.parse_args()
    root = Path(args.data_dir)
    cache_dir = root / "raw_cache_ext"
    packed_dir = root / "packed"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = packed_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Already used:
    #   Val:    EN shard_00000, JA test
    #   Train:  EN shard_00001..00028, JA train-00000..00008
    #   Anneal: EN shard_00029..00033, JA train-00009..00011
    # New strictly disjoint shards for 72h (~18 GB more unique train + ~1.8 GB more anneal):
    #   Extra Train:  EN shard_00034..00081 (48 shards ~12 GB UTF-8), JA train-00012..00027 (16 shards ~6.5 GB UTF-8)
    #   Extra Anneal: EN shard_00082..00086 (5 shards ~1.25 GB), JA train-00028..00031 (4 shards filtered score>=3.0 ~0.8 GB)
    en_ext_train = [(EN_REPO, f"shard_{i:05d}.parquet") for i in range(34, 82)]
    ja_ext_train = [(JA_REPO, f"data/train-{i:05d}-of-01239.parquet") for i in range(12, 28)]
    en_ext_anneal = [(EN_REPO, f"shard_{i:05d}.parquet") for i in range(82, 87)]
    ja_ext_anneal = [(JA_REPO, f"data/train-{i:05d}-of-01239.parquet") for i in range(28, 32)]

    all_tasks = en_ext_train + ja_ext_train + en_ext_anneal + ja_ext_anneal
    print(f"[expand] Downloading {len(all_tasks)} fresh parquet shards to {cache_dir} (D: HDD)...", flush=True)
    paths = download_parallel(all_tasks, str(cache_dir), workers=4)

    print("[expand] Packing extra bilingual train shards (train_ext_*)...", flush=True)
    ext_train_meta = write_interleaved_shards(
        [paths[k] for k in en_ext_train],
        [paths[k] for k in ja_ext_train],
        packed_dir,
        prefix="train_ext",
        shard_bytes=256 * 1024 * 1024,
        ja_min_score=2.5,
        seed=2026,
    )

    print("[expand] Packing extra high-quality annealing shards (anneal_ext_*)...", flush=True)
    ext_anneal_meta = write_interleaved_shards(
        [paths[k] for k in en_ext_anneal],
        [paths[k] for k in ja_ext_anneal],
        packed_dir,
        prefix="anneal_ext",
        shard_bytes=256 * 1024 * 1024,
        ja_min_score=3.0,
        seed=2027,
    )

    # Merge into manifest cleanly (deduplicating by path)
    existing_train = {s["path"]: s for s in manifest["train"]["shards"]}
    for s in ext_train_meta["shards"]:
        existing_train[s["path"]] = s
    manifest["train"]["shards"] = list(existing_train.values())
    manifest["train"]["total_packed_bytes"] = sum(s["bytes"] for s in manifest["train"]["shards"])
    manifest["train"]["total_pixels"] = manifest["train"]["total_packed_bytes"] // 3

    existing_anneal = {s["path"]: s for s in manifest["anneal"]["shards"]}
    for s in ext_anneal_meta["shards"]:
        existing_anneal[s["path"]] = s
    manifest["anneal"]["shards"] = list(existing_anneal.values())
    manifest["anneal"]["total_packed_bytes"] = sum(s["bytes"] for s in manifest["anneal"]["shards"])
    manifest["anneal"]["total_pixels"] = manifest["anneal"]["total_packed_bytes"] // 3

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[expand DONE] Total Train: {manifest['train']['total_packed_bytes']/1e9:.2f} GB "
        f"({manifest['train']['total_pixels']/1e9:.2f}B pixels, {len(manifest['train']['shards'])} shards)\n"
        f"              Total Anneal: {manifest['anneal']['total_packed_bytes']/1e9:.2f} GB "
        f"({manifest['anneal']['total_pixels']/1e9:.2f}B pixels, {len(manifest['anneal']['shards'])} shards)",
        flush=True,
    )


if __name__ == "__main__":
    main()
