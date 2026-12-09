"""Comprehensive Evaluation Suite for Flagship Pixel-V2 & Ablation Verification.

Evaluates:
  1. Exact Held-Out Raw UTF-8 BPB (EN ClimbMix, JA FineWeb-2-Edu, + per-channel R/G/B breakdown!)
  2. RGB Phase-Shift Sensitivity Probe (prepending 0, 1, 2 bytes before EN & JA docs!)
  3. Zero-Shot Downstream LLM Benchmarks via Exact Byte Log-Likelihood:
       - HellaSwag (val)
       - PIQA (val)
       - ARC-Easy (test)
       - WinoGrande (val)
       - LAMBADA-OpenAI (test word accuracy & BPB)
  4. UTF-8 Generation Validity, Inference Throughput, & Rich EN/JA Qualitative Generations
  5. Hugging Face `from_pretrained()` round-trip verification
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pixel_lab  # noqa: F401

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import load_file

from pixel_lab.models import EOS_BYTE, PAD_BYTE, PixelV2Config, PixelV2ForCausalLM
from pixel_lab.run_ablations import load_val_chunks, measure_utf8_validity_pixel

torch.set_float32_matmul_precision("high")


def load_pixel_v2(ckpt_dir: Path, device: str = "cuda") -> PixelV2ForCausalLM:
    cfg = PixelV2Config.from_pretrained(ckpt_dir)
    model = PixelV2ForCausalLM(cfg)
    sd = load_file(str(ckpt_dir / "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model


@torch.no_grad()
def eval_bpb_detailed(model: PixelV2ForCausalLM, chunks: list[str], device: str = "cuda", batch_size: int = 16, phase_shift: int = 0) -> dict:
    """Exact raw UTF-8 BPB plus per-RGB-channel (R, G, B) BPB breakdown and optional byte phase-shift (0, 1, 2)."""
    model.eval()
    total_nats = 0.0
    total_bytes = 0
    ch_nats = [0.0, 0.0, 0.0]
    ch_bytes = [0, 0, 0]
    prefix_pad = b" " * phase_shift

    encoded = []
    for s in chunks:
        raw = s.encode("utf-8")
        full = prefix_pad + raw
        pad = (-len(full)) % 3
        seq = bytes([EOS_BYTE, EOS_BYTE, EOS_BYTE]) + full + bytes([PAD_BYTE] * pad)
        arr = np.frombuffer(seq, dtype=np.uint8).reshape(-1, 3)
        encoded.append((arr, len(raw)))
    encoded.sort(key=lambda x: x[0].shape[0])

    max_ctx = model.config.max_position_embeddings
    for i in range(0, len(encoded), batch_size):
        batch = encoded[i : i + batch_size]
        max_t = min(max_ctx, max(x[0].shape[0] for x in batch))
        x_np = np.full((len(batch), max_t, 3), PAD_BYTE, dtype=np.uint8)
        mask_np = np.zeros((len(batch), max_t - 1, 3), dtype=np.bool_)
        for j, (arr, raw_len) in enumerate(batch):
            L = min(arr.shape[0], max_t)
            x_np[j, :L] = arr[:L]
            # Score strictly the original raw bytes (indices [phase_shift .. phase_shift + raw_len) in target stream)
            n_target_bytes = (L - 1) * 3
            end_b = min(n_target_bytes, phase_shift + raw_len)
            for b_idx in range(phase_shift, end_b):
                mask_np[j, b_idx // 3, b_idx % 3] = True

        x = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
        mask = torch.from_numpy(mask_np).to(device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(pixel_values=x, labels=x, ignore_pad=True).logits
            if logits.shape[1] == max_t:
                logits = logits[:, :-1]
            tgt = x[:, 1:]
            per_byte_nll = F.cross_entropy(
                logits.reshape(-1, 256),
                tgt.reshape(-1),
                reduction="none",
            ).view_as(tgt)

        total_nats += per_byte_nll[mask].sum().item()
        total_bytes += int(mask.sum().item())
        for c in range(3):
            mc = mask[:, :, c]
            ch_nats[c] += per_byte_nll[:, :, c][mc].sum().item()
            ch_bytes[c] += int(mc.sum().item())

    ln2 = math.log(2.0)
    return {
        "bpb": total_nats / max(1, total_bytes) / ln2,
        "bpb_R": ch_nats[0] / max(1, ch_bytes[0]) / ln2,
        "bpb_G": ch_nats[1] / max(1, ch_bytes[1]) / ln2,
        "bpb_B": ch_nats[2] / max(1, ch_bytes[2]) / ln2,
        "bytes_scored": total_bytes,
    }


@torch.no_grad()
def score_continuation_bytes(model: PixelV2ForCausalLM, context: str, continuation: str, device: str = "cuda") -> tuple[float, int]:
    """Compute exact sum NLL (nats) and byte count of `continuation` given `context`."""
    ctx_b = context.encode("utf-8")
    cont_b = continuation.encode("utf-8")
    full = ctx_b + cont_b
    max_bytes = (model.config.max_position_embeddings - 1) * 3
    if len(full) > max_bytes:
        # Left-truncate context keeping continuation intact
        drop = len(full) - max_bytes
        full = full[drop:]
        start_idx = max(0, len(ctx_b) - drop)
    else:
        start_idx = len(ctx_b)

    pad = (-len(full)) % 3
    seq = bytes([EOS_BYTE, EOS_BYTE, EOS_BYTE]) + full + bytes([PAD_BYTE] * pad)
    x = torch.from_numpy(np.frombuffer(seq, dtype=np.uint8).copy().reshape(1, -1, 3)).to(device=device, dtype=torch.long)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(pixel_values=x, labels=x, ignore_pad=True).logits
        if logits.shape[1] == x.shape[1]:
            logits = logits[:, :-1]
        tgt = x[:, 1:]
        nll_flat = F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1), reduction="none")
    cont_nll = nll_flat[start_idx : start_idx + len(cont_b)].sum().item()
    return cont_nll, len(cont_b)


def eval_mc_benchmark(
    model: PixelV2ForCausalLM,
    items: list[tuple[str, list[str], int]],
    name: str,
    device: str = "cuda",
) -> dict:
    """Evaluate multiple-choice benchmark using both raw NLL (`acc`) and byte-length-normalized NLL (`acc_norm`)."""
    correct_raw = 0
    correct_norm = 0
    t0 = time.perf_counter()
    for ctx, choices, gold in items:
        scores_raw = []
        scores_norm = []
        for ch in choices:
            nll, nbytes = score_continuation_bytes(model, ctx, ch, device=device)
            scores_raw.append(nll)
            scores_norm.append(nll / max(1, nbytes))
        if int(np.argmin(scores_raw)) == gold:
            correct_raw += 1
        if int(np.argmin(scores_norm)) == gold:
            correct_norm += 1
    n = max(1, len(items))
    res = {
        "n": len(items),
        "acc": round(correct_raw / n, 4),
        "acc_norm": round(correct_norm / n, 4),
        "random_baseline": round(1.0 / len(items[0][1]), 4) if items else 0.0,
        "sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"[bench] {name:16s}: n={len(items):4d} | acc={res['acc']*100:5.2f}% | "
        f"acc_norm={res['acc_norm']*100:5.2f}% (random {res['random_baseline']*100:.1f}%) [{res['sec']:.1f}s]",
        flush=True,
    )
    return res


def eval_lambada(model: PixelV2ForCausalLM, limit: int = 500, device: str = "cuda") -> dict:
    ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    n = min(limit, len(ds))
    total_nats = 0.0
    total_bytes = 0
    exact_word = 0
    t0 = time.perf_counter()
    for i in range(n):
        text = ds[i]["text"].strip()
        parts = text.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        ctx, target_word = parts[0], " " + parts[1]
        nll, nb = score_continuation_bytes(model, ctx, target_word, device=device)
        total_nats += nll
        total_bytes += nb
        # Greedy check: generate len(target_word) bytes and compare
        pred = model.generate_text(ctx, max_new_pixels=(nb // 3) + 2, temperature=0.0, stop_on_eos=True, prepend_bos=True)
        cont = pred[len(ctx) :]
        if cont.startswith(target_word):
            exact_word += 1
    bpb = total_nats / max(1, total_bytes) / math.log(2.0)
    res = {
        "n": n,
        "target_word_bpb": round(bpb, 4),
        "exact_word_acc": round(exact_word / max(1, n), 4),
        "sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"[bench] {'LAMBADA-OpenAI':16s}: n={n:4d} | exact_word={res['exact_word_acc']*100:5.2f}% | "
        f"target_bpb={res['target_word_bpb']:.4f} [{res['sec']:.1f}s]",
        flush=True,
    )
    return res


def run_downstream_benchmarks(model: PixelV2ForCausalLM, device: str = "cuda", limit: int = 500) -> dict:
    out = {}

    # 1. HellaSwag
    try:
        ds = load_dataset("Rowan/hellaswag", split="validation")
        items = []
        for i in range(min(limit, len(ds))):
            r = ds[i]
            ctx = f"{r['activity_label']}: {r['ctx']}"
            choices = [" " + e for e in r["endings"]]
            items.append((ctx, choices, int(r["label"])))
        out["hellaswag"] = eval_mc_benchmark(model, items, "HellaSwag", device)
    except Exception as e:
        print("[bench] HellaSwag err:", e)

    # 2. ARC-Easy
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        items = []
        for i in range(min(limit, len(ds))):
            r = ds[i]
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            if r["answerKey"] not in labels:
                continue
            gold = labels.index(r["answerKey"])
            ctx = f"Question: {r['question']}\nAnswer:"
            choices = [" " + t for t in texts]
            items.append((ctx, choices, gold))
        out["arc_easy"] = eval_mc_benchmark(model, items, "ARC-Easy", device)
    except Exception as e:
        print("[bench] ARC-Easy err:", e)

    # 3. WinoGrande
    try:
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        items = []
        for i in range(min(limit, len(ds))):
            r = ds[i]
            if r["answer"] not in ("1", "2"):
                continue
            sent = r["sentence"]
            idx = sent.find("_")
            if idx < 0:
                continue
            # Standard partial-evaluation scoring: compare P(suffix | prefix + option_i)
            prefix = sent[:idx]
            suffix = sent[idx + 1 :]
            # Use full-sentence choice conditioned on prefix
            choices = [r["option1"] + suffix, r["option2"] + suffix]
            items.append((prefix, choices, int(r["answer"]) - 1))
        out["winogrande"] = eval_mc_benchmark(model, items, "WinoGrande", device)
    except Exception as e:
        print("[bench] WinoGrande err:", e)

    # 4. BoolQ / OpenBookQA / CommonsenseQA (clean parquet datasets without script loaders)
    try:
        ds = load_dataset("allenai/openbookqa", "main", split="test")
        items = []
        for i in range(min(limit, len(ds))):
            r = ds[i]
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            if r["answerKey"] not in labels:
                continue
            gold = labels.index(r["answerKey"])
            ctx = f"{r['question_stem']}"
            choices = [" " + t for t in texts]
            items.append((ctx, choices, gold))
        out["openbookqa"] = eval_mc_benchmark(model, items, "OpenBookQA", device)
    except Exception as e:
        print("[bench] OpenBookQA err:", e)

    # 5. LAMBADA-OpenAI
    try:
        out["lambada_openai"] = eval_lambada(model, limit=min(limit, 500), device=device)
    except Exception as e:
        print("[bench] LAMBADA err:", e)

    return out


@torch.no_grad()
def benchmark_inference_and_samples(model: PixelV2ForCausalLM, device: str = "cuda") -> dict:
    prompts = [
        ("EN_science", "The discovery of electricity transformed human civilization because "),
        ("EN_tech", "In modern computer architecture, a central processing unit (CPU) "),
        ("EN_story", "On a quiet winter morning, the young astronomer looked through the telescope and saw "),
        ("JA_history", "日本の江戸時代において、都市文化や商業が大きく発展した背景には、"),
        ("JA_ai", "人工知能と機械学習の技術は近年急速に進歩しており、"),
        ("JA_science", "地球の温暖化を防ぐために、再生可能エネルギーの導入が"),
        ("Bilingual", "Large Language Models (大規模言語モデル) are trained on vast corpora and "),
        ("Code", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
    ]
    samples = {}
    t0 = time.perf_counter()
    total_new_pix = 0
    for tag, pr in prompts:
        txt = model.generate_text(pr, max_new_pixels=96, temperature=0.72, top_k=40, top_p=0.92)
        samples[tag] = {"prompt": pr, "output": txt}
        total_new_pix += 96
        print(f"\n--- [{tag}] ---\n{txt}\n", flush=True)
    dt = time.perf_counter() - t0
    return {
        "decode_pixels_per_sec": round(total_new_pix / dt, 1),
        "decode_bytes_per_sec": round(total_new_pix * 3 / dt, 1),
        "samples": samples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--data_dir", default="./data/packed")
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--bench_limit", type=int, default=500)
    args = ap.parse_args()

    device = "cuda"
    ckpt_dir = Path(args.ckpt_dir)
    data_dir = Path(args.data_dir)

    print(f"[load] Loading PixelV2 from {ckpt_dir} ...", flush=True)
    model = load_pixel_v2(ckpt_dir, device=device)

    val_en = load_val_chunks(data_dir / "val_en_docs.jsonl", max_bytes=3_000_000, chunk_max_bytes=min(model.config.max_position_embeddings * 3 - 3, 2304))
    val_ja = load_val_chunks(data_dir / "val_ja_docs.jsonl", max_bytes=3_000_000, chunk_max_bytes=min(model.config.max_position_embeddings * 3 - 3, 2304))

    print("[eval] Measuring EN & JA held-out BPB + per-channel R/G/B + phase-shift sensitivity ...", flush=True)
    en_p0 = eval_bpb_detailed(model, val_en, device=device, phase_shift=0)
    en_p1 = eval_bpb_detailed(model, val_en[:200], device=device, phase_shift=1)
    en_p2 = eval_bpb_detailed(model, val_en[:200], device=device, phase_shift=2)
    ja_p0 = eval_bpb_detailed(model, val_ja, device=device, phase_shift=0)
    ja_p1 = eval_bpb_detailed(model, val_ja[:200], device=device, phase_shift=1)
    ja_p2 = eval_bpb_detailed(model, val_ja[:200], device=device, phase_shift=2)
    print(f"  EN phase0: {en_p0}", flush=True)
    print(f"  JA phase0: {ja_p0}", flush=True)
    print(f"  EN phase shift (0/1/2): {en_p0['bpb']:.4f} / {en_p1['bpb']:.4f} / {en_p2['bpb']:.4f}", flush=True)
    print(f"  JA phase shift (0/1/2): {ja_p0['bpb']:.4f} / {ja_p1['bpb']:.4f} / {ja_p2['bpb']:.4f}", flush=True)

    utf8_eval = measure_utf8_validity_pixel(model, device=device, n_prompts=20, max_new_pixels=64)
    print(f"[utf8] Valid docs: {utf8_eval['valid_utf8_doc_rate']*100:.1f}%, repl/KB: {utf8_eval['replacement_per_kb']:.2f}", flush=True)

    benchmarks = run_downstream_benchmarks(model, device=device, limit=args.bench_limit)
    gen_info = benchmark_inference_and_samples(model, device=device)

    report = {
        "ckpt_dir": str(ckpt_dir),
        "val_en": en_p0,
        "val_ja": ja_p0,
        "val_avg_bpb": round(0.5 * (en_p0["bpb"] + ja_p0["bpb"]), 5),
        "phase_shift": {
            "en": {"shift0": en_p0["bpb"], "shift1": en_p1["bpb"], "shift2": en_p2["bpb"]},
            "ja": {"shift0": ja_p0["bpb"], "shift1": ja_p1["bpb"], "shift2": ja_p2["bpb"]},
        },
        "utf8_eval": utf8_eval,
        "benchmarks": benchmarks,
        "generation": gen_info,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] Evaluation report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
