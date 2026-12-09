"""Download and pack a high-quality bilingual (EN ClimbMix + JA FineWeb-2-Edu) corpus
into memory-mapped RGB-aligned uint8 binary shards for Pixel LLM training & controlled ablations.

Byte layout per document in .bin files (100% lossless, valid-UTF-8 collision-free):
  - raw UTF-8 bytes (never contain 0xFE or 0xFF)
  - 0..2 bytes of 0xFE padding so doc length is a multiple of 3 (1 RGB pixel = 3 bytes)
  - 3 bytes of 0xFF (white RGB pixel (255, 255, 255)) as <EOS>/<BOS> document separator
"""
import argparse
import concurrent.futures
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

PAD_BYTE = 0xFE
EOS_PIXEL = b"\xff\xff\xff"

EN_REPO = "karpathy/climbmix-400b-shuffle"
JA_REPO = "hotchpotch/fineweb-2-edu-japanese"


def pack_doc(text: str) -> bytes:
    raw = text.strip().encode("utf-8", errors="ignore")
    # Valid UTF-8 never contains 0xFE or 0xFF, but sanitize defensively.
    if b"\xfe" in raw or b"\xff" in raw:
        raw = raw.replace(b"\xfe", b" ").replace(b"\xff", b" ")
    pad = (-len(raw)) % 3
    return raw + (b"\xfe" * pad) + EOS_PIXEL


def download_one(repo: str, filename: str, cache_dir: str) -> str:
    return hf_hub_download(
        repo_id=repo,
        filename=filename,
        repo_type="dataset",
        local_dir=cache_dir,
    )


def download_parallel(tasks: list[tuple[str, str]], cache_dir: str, workers: int = 4) -> dict[tuple[str, str], str]:
    results = {}
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        fut_to_key = {ex.submit(download_one, repo, fn, cache_dir): (repo, fn) for repo, fn in tasks}
        done = 0
        for fut in concurrent.futures.as_completed(fut_to_key):
            key = fut_to_key[fut]
            path = fut.result()
            results[key] = path
            done += 1
            if done % 4 == 0 or done == len(tasks):
                print(f"[download] {done}/{len(tasks)} shards ready ({time.perf_counter()-t0:.1f}s)", flush=True)
    return results


def read_texts(parquet_path: str, min_bytes: int = 96, min_score: float | None = None) -> list[str]:
    cols = ["text"]
    schema_names = pq.read_schema(parquet_path).names
    if min_score is not None and "score" in schema_names:
        cols.append("score")
    tbl = pq.read_table(parquet_path, columns=cols)
    texts = tbl["text"].to_pylist()
    if min_score is not None and "score" in cols:
        scores = tbl["score"].to_numpy()
        out = [t for t, s in zip(texts, scores) if t and s >= min_score and len(t.encode("utf-8")) >= min_bytes]
    else:
        out = [t for t in texts if t and len(t.encode("utf-8")) >= min_bytes]
    return out


def write_val_set(docs: list[str], target_bytes: int, jsonl_path: Path, bin_path: Path, seed: int) -> dict:
    rng = random.Random(seed)
    idx = list(range(len(docs)))
    rng.shuffle(idx)
    kept_docs = []
    raw_bytes_total = 0
    packed_chunks = []
    for i in idx:
        t = docs[i].strip()
        rb = len(t.encode("utf-8"))
        if rb < 128 or rb > 32768:
            continue
        kept_docs.append(t)
        packed_chunks.append(pack_doc(t))
        raw_bytes_total += rb
        if raw_bytes_total >= target_bytes:
            break
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for t in kept_docs:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    packed = b"".join(packed_chunks)
    assert len(packed) % 3 == 0
    bin_path.write_bytes(packed)
    return {
        "docs": len(kept_docs),
        "raw_utf8_bytes": raw_bytes_total,
        "packed_bytes": len(packed),
        "packed_pixels": len(packed) // 3,
    }


def write_interleaved_shards(
    en_paths: list[str],
    ja_paths: list[str],
    out_dir: Path,
    prefix: str,
    shard_bytes: int = 256 * 1024 * 1024,  # ~256 MB (exact multiple of 3 adjusted below)
    ja_min_score: float | None = None,
    seed: int = 42,
    ablation_out: tuple[Path, Path, int] | None = None,
) -> dict:
    shard_bytes = (shard_bytes // 3) * 3
    rng = random.Random(seed)

    # Stream in waves (e.g. 2 EN shards + 1 JA shard per wave) to keep RAM usage modest (~2-3 GB)
    # while achieving a thorough bilingual document-level shuffle inside every output shard.
    en_idx = 0
    ja_idx = 0
    shard_id = 0
    total_bytes = 0
    total_en_bytes = 0
    total_ja_bytes = 0
    total_docs = 0
    shard_files = []

    ablation_docs_file = None
    ablation_bin_chunks = []
    ablation_bytes = 0
    ablation_target = ablation_out[2] if ablation_out else 0
    if ablation_out:
        ablation_docs_file = open(ablation_out[0], "w", encoding="utf-8")

    buf = bytearray()

    def flush_shard():
        nonlocal shard_id, buf
        if not buf:
            return
        assert len(buf) % 3 == 0
        p = out_dir / f"{prefix}_{shard_id:03d}.bin"
        p.write_bytes(buf)
        shard_files.append({"path": str(p), "bytes": len(buf), "pixels": len(buf) // 3})
        print(f"[pack] wrote {p.name}: {len(buf)/1e6:.1f} MB ({len(buf)//3:,} pixels)", flush=True)
        shard_id += 1
        buf = bytearray()

    # Determine ratio of EN:JA shards per wave
    en_per_wave = max(1, round(len(en_paths) / max(1, len(ja_paths))))
    wave = 0
    while en_idx < len(en_paths) or ja_idx < len(ja_paths):
        wave += 1
        docs_tagged: list[tuple[str, str]] = []
        for _ in range(en_per_wave):
            if en_idx < len(en_paths):
                for t in read_texts(en_paths[en_idx], min_bytes=96):
                    docs_tagged.append(("en", t))
                en_idx += 1
        if ja_idx < len(ja_paths):
            for t in read_texts(ja_paths[ja_idx], min_bytes=96, min_score=ja_min_score):
                docs_tagged.append(("ja", t))
            ja_idx += 1

        rng.shuffle(docs_tagged)
        for lang, t in docs_tagged:
            packed = pack_doc(t)
            n = len(packed)
            total_bytes += n
            total_docs += 1
            if lang == "en":
                total_en_bytes += n
            else:
                total_ja_bytes += n

            if ablation_docs_file is not None and ablation_bytes < ablation_target:
                ablation_docs_file.write(json.dumps({"lang": lang, "text": t.strip()}, ensure_ascii=False) + "\n")
                ablation_bin_chunks.append(packed)
                ablation_bytes += n
                if ablation_bytes >= ablation_target:
                    ablation_docs_file.close()
                    ablation_docs_file = None
                    ab_bin = b"".join(ablation_bin_chunks)
                    ablation_out[1].write_bytes(ab_bin)
                    print(f"[pack] wrote ablation corpus: {len(ab_bin)/1e6:.1f} MB ({len(ab_bin)//3:,} pixels)", flush=True)
                    ablation_bin_chunks.clear()

            buf.extend(packed)
            if len(buf) >= shard_bytes:
                flush_shard()

    flush_shard()
    if ablation_docs_file is not None:
        ablation_docs_file.close()
        ab_bin = b"".join(ablation_bin_chunks)
        ablation_out[1].write_bytes(ab_bin)
        ablation_bin_chunks.clear()

    return {
        "shards": shard_files,
        "total_docs": total_docs,
        "total_packed_bytes": total_bytes,
        "total_pixels": total_bytes // 3,
        "en_bytes": total_en_bytes,
        "ja_bytes": total_ja_bytes,
        "en_ratio": total_en_bytes / max(1, total_bytes),
        "ja_ratio": total_ja_bytes / max(1, total_bytes),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./data")
    ap.add_argument("--en_train_shards", type=int, default=28, help="Number of ClimbMix train shards (shard_00001..)")
    ap.add_argument("--ja_train_shards", type=int, default=9, help="Number of JA FineWeb2-Edu train shards (0..)")
    ap.add_argument("--en_anneal_shards", type=int, default=5, help="Fresh ClimbMix shards for WSD decay phase")
    ap.add_argument("--ja_anneal_shards", type=int, default=3, help="Fresh JA shards (filtered score>=3.0) for WSD decay phase")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    root = Path(args.data_dir)
    cache_dir = root / "raw_cache"
    packed_dir = root / "packed"
    cache_dir.mkdir(parents=True, exist_ok=True)
    packed_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str]] = [
        (EN_REPO, "shard_00000.parquet"),
        (JA_REPO, "data/test-00000-of-00001.parquet"),
    ]
    en_train_keys = [(EN_REPO, f"shard_{i:05d}.parquet") for i in range(1, 1 + args.en_train_shards)]
    ja_train_keys = [(JA_REPO, f"data/train-{i:05d}-of-01239.parquet") for i in range(args.ja_train_shards)]
    en_anneal_start = 1 + args.en_train_shards
    en_anneal_keys = [(EN_REPO, f"shard_{i:05d}.parquet") for i in range(en_anneal_start, en_anneal_start + args.en_anneal_shards)]
    ja_anneal_start = args.ja_train_shards
    ja_anneal_keys = [(JA_REPO, f"data/train-{i:05d}-of-01239.parquet") for i in range(ja_anneal_start, ja_anneal_start + args.ja_anneal_shards)]

    all_tasks = tasks + en_train_keys + ja_train_keys + en_anneal_keys + ja_anneal_keys
    print(f"[start] Downloading {len(all_tasks)} parquet shards to {cache_dir} ...", flush=True)
    paths = download_parallel(all_tasks, str(cache_dir), workers=args.workers)

    # 1. Held-out validation sets (strictly disjoint from train & anneal)
    print("[val] Building EN & JA held-out validation sets ...", flush=True)
    val_en_docs = read_texts(paths[(EN_REPO, "shard_00000.parquet")], min_bytes=128)
    val_ja_docs = read_texts(paths[(JA_REPO, "data/test-00000-of-00001.parquet")], min_bytes=128)
    val_en_meta = write_val_set(val_en_docs, 12 * 1024 * 1024, packed_dir / "val_en_docs.jsonl", packed_dir / "val_en.bin", seed=101)
    val_ja_meta = write_val_set(val_ja_docs, 12 * 1024 * 1024, packed_dir / "val_ja_docs.jsonl", packed_dir / "val_ja.bin", seed=202)
    print(f"[val] EN: {val_en_meta}", flush=True)
    print(f"[val] JA: {val_ja_meta}", flush=True)

    # 2. Main pretraining shards + matched ablation subset (300 MB)
    print("[train] Packing main bilingual pretraining shards ...", flush=True)
    train_meta = write_interleaved_shards(
        [paths[k] for k in en_train_keys],
        [paths[k] for k in ja_train_keys],
        packed_dir,
        prefix="train",
        shard_bytes=256 * 1024 * 1024,
        ja_min_score=2.5,
        seed=42,
        ablation_out=(packed_dir / "ablation_docs.jsonl", packed_dir / "ablation_train.bin", 360 * 1024 * 1024),
    )

    # 3. High-quality WSD annealing shards (fresh EN + score>=3.0 JA)
    print("[anneal] Packing high-quality WSD annealing shards ...", flush=True)
    anneal_meta = write_interleaved_shards(
        [paths[k] for k in en_anneal_keys],
        [paths[k] for k in ja_anneal_keys],
        packed_dir,
        prefix="anneal",
        shard_bytes=256 * 1024 * 1024,
        ja_min_score=3.0,
        seed=777,
    )

    manifest = {
        "val_en": val_en_meta,
        "val_ja": val_ja_meta,
        "train": train_meta,
        "anneal": anneal_meta,
        "pad_byte": PAD_BYTE,
        "eos_byte": 0xFF,
    }
    manifest_path = packed_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] Manifest saved to {manifest_path}", flush=True)
    print(
        f"[summary] Train: {train_meta['total_packed_bytes']/1e9:.2f} GB "
        f"({train_meta['total_pixels']/1e9:.2f}B pixels, EN={train_meta['en_ratio']*100:.1f}%, JA={train_meta['ja_ratio']*100:.1f}%)\n"
        f"          Anneal: {anneal_meta['total_packed_bytes']/1e9:.2f} GB "
        f"({anneal_meta['total_pixels']/1e9:.2f}B pixels, EN={anneal_meta['en_ratio']*100:.1f}%, JA={anneal_meta['ja_ratio']*100:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
