"""Controlled Scientific Verification of Summer110622/Pixel vs Modernized Pixel-V2 vs Byte vs BPE.

Directly addresses the open questions in paper/pixel.tex Section 4 on natural bilingual (EN + JA) text:
  1. Pixel_Original  : Exact repo architecture (float Linear(3,d) + independent R/G/B heads + AdamW)
  2. Pixel_CondHead  : Paper Section 4 proposed ablation (float Linear(3,d) + within-triplet R->G->B AR decoder)
  3. PixelV2_Base    : Discrete byte emb + causal byte conv + 2026 Transformer + R->G->B AR decoder + Muon
  4. PixelV2_Engram  : PixelV2_Base + BLT/Engram causal multi-scale byte/RGB n-gram conditional memory + Muon
  5. Byte_Modern     : Matched 2026 Transformer at 1 byte/pos (V=256) + Muon
  6. BPE_Modern      : Matched 2026 Transformer with 32k bilingual BPE tokenizer trained on the same corpus + Muon

All 6 models:
  - Train on the EXACT SAME shuffled bilingual EN/JA corpus (`ablation_docs.jsonl`)
  - Run for the EXACT SAME steady-state GPU wall-clock budget (excluding compile warmup)
  - Evaluate exact raw UTF-8 Bits-Per-Byte (BPB) on the EXACT SAME held-out EN & JA valid UTF-8 chunks!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pixel_lab  # noqa: F401

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from pixel_lab.models import (
    EOS_BYTE,
    PAD_BYTE,
    ModernTokenLM,
    PixelOriginalBaseline,
    PixelV2Config,
    PixelV2ForCausalLM,
    build_muon_adamw_optimizers,
    count_params,
)

torch.set_float32_matmul_precision("high")


def load_val_chunks(jsonl_path: Path, max_bytes: int = 1_500_000, chunk_max_bytes: int = 1536) -> list[str]:
    """Extract clean valid UTF-8 substrings <= chunk_max_bytes from held-out validation docs.
    Every model (RGB, Byte, BPE) scores the EXACT SAME strings, normalized by exact len(s.encode('utf-8')).
    """
    chunks = []
    total = 0
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["text"].strip()
            raw = text.encode("utf-8")
            if len(raw) < 256:
                continue
            # Truncate cleanly at a UTF-8 char boundary <= chunk_max_bytes
            if len(raw) > chunk_max_bytes:
                cut = raw[:chunk_max_bytes]
                while cut and (cut[-1] & 0xC0) == 0x80:
                    cut = cut[:-1]
                # Also drop incomplete leading multibyte char at end
                while cut:
                    try:
                        s = cut.decode("utf-8")
                        break
                    except UnicodeDecodeError:
                        cut = cut[:-1]
                else:
                    continue
            else:
                s = text
            rb = len(s.encode("utf-8"))
            if rb < 256:
                continue
            chunks.append(s)
            total += rb
            if total >= max_bytes:
                break
    return chunks


def train_or_load_bpe(ablation_jsonl: Path, save_path: Path, vocab_size: int = 32768) -> Tokenizer:
    if save_path.exists():
        print(f"[bpe] Loading cached BPE tokenizer from {save_path}", flush=True)
        return Tokenizer.from_file(str(save_path))
    print(f"[bpe] Training {vocab_size}-vocab bilingual byte-level BPE tokenizer on {ablation_jsonl} ...", flush=True)
    t0 = time.perf_counter()

    def doc_iter():
        seen = 0
        with open(ablation_jsonl, encoding="utf-8") as f:
            for line in f:
                t = json.loads(line)["text"]
                yield t
                seen += len(t.encode("utf-8"))
                if seen >= 80_000_000:  # 80 MB bilingual text is plenty for a clean 32k BPE vocab
                    break

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|bos|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(doc_iter(), trainer=trainer)
    tok.save(str(save_path))
    print(f"[bpe] Trained & saved in {time.perf_counter()-t0:.1f}s (vocab={tok.get_vocab_size()})", flush=True)
    return tok


def prepare_bpe_bin(ablation_jsonl: Path, tok: Tokenizer, out_path: Path) -> np.ndarray:
    if out_path.exists():
        return np.memmap(out_path, dtype=np.uint16, mode="r")
    print(f"[bpe] Encoding ablation corpus to {out_path} ...", flush=True)
    t0 = time.perf_counter()
    bos_id = tok.token_to_id("<|bos|>")
    ids_all = []
    batch = []
    with open(ablation_jsonl, encoding="utf-8") as f:
        for line in f:
            batch.append(json.loads(line)["text"])
            if len(batch) >= 2048:
                for enc in tok.encode_batch(batch):
                    ids_all.extend(enc.ids)
                    ids_all.append(bos_id)
                batch.clear()
        if batch:
            for enc in tok.encode_batch(batch):
                ids_all.extend(enc.ids)
                ids_all.append(bos_id)
    arr = np.array(ids_all, dtype=np.uint16)
    arr.tofile(out_path)
    print(f"[bpe] Encoded {len(arr):,} tokens in {time.perf_counter()-t0:.1f}s", flush=True)
    return np.memmap(out_path, dtype=np.uint16, mode="r")


def prepare_byte_bin(ablation_jsonl: Path, out_path: Path) -> np.ndarray:
    if out_path.exists():
        return np.memmap(out_path, dtype=np.uint8, mode="r")
    print(f"[byte] Packing ablation byte stream to {out_path} ...", flush=True)
    buf = bytearray()
    with open(ablation_jsonl, encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)["text"].strip().encode("utf-8", errors="ignore")
            raw = raw.replace(b"\xfe", b" ").replace(b"\xff", b" ")
            buf.extend(raw)
            buf.append(EOS_BYTE)
    out_path.write_bytes(buf)
    return np.memmap(out_path, dtype=np.uint8, mode="r")


@torch.no_grad()
def eval_bpb_pixel(model: nn.Module, chunks: list[str], device: str, batch_size: int = 16) -> float:
    """Exact raw UTF-8 Bits-Per-Byte on valid UTF-8 chunks with <BOS>=(255,255,255) prepended."""
    model.eval()
    total_nats = 0.0
    total_bytes = 0
    # Bucket by length to minimize padding overhead
    encoded = []
    for s in chunks:
        raw = s.encode("utf-8")
        pad = (-len(raw)) % 3
        # Prepend BOS white pixel (255,255,255); pad tail with PAD_BYTE (254, ignored in CE loss)
        seq = bytes([EOS_BYTE, EOS_BYTE, EOS_BYTE]) + raw + bytes([PAD_BYTE] * pad)
        arr = np.frombuffer(seq, dtype=np.uint8).reshape(-1, 3)
        encoded.append((arr, len(raw)))
    encoded.sort(key=lambda x: x[0].shape[0])

    for i in range(0, len(encoded), batch_size):
        batch = encoded[i : i + batch_size]
        max_t = max(x[0].shape[0] for x in batch)
        x_np = np.full((len(batch), max_t, 3), PAD_BYTE, dtype=np.uint8)
        for j, (arr, _) in enumerate(batch):
            x_np[j, : arr.shape[0]] = arr
        x = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(pixel_values=x, labels=x, ignore_pad=True)
            logits = out.logits
            if logits.shape[1] == max_t:
                logits = logits[:, :-1]
            tgt = x[:, 1:]
            nats = F.cross_entropy(
                logits.reshape(-1, 256),
                tgt.reshape(-1),
                ignore_index=PAD_BYTE,
                reduction="sum",
            ).item()
        total_nats += nats
        total_bytes += sum(b[1] for b in batch)
    model.train()
    return total_nats / (total_bytes * math.log(2.0))


@torch.no_grad()
def eval_bpb_byte(model: nn.Module, chunks: list[str], device: str, batch_size: int = 8) -> float:
    model.eval()
    total_nats = 0.0
    total_bytes = 0
    encoded = []
    for s in chunks:
        raw = s.encode("utf-8")
        seq = np.empty(len(raw) + 1, dtype=np.int64)
        seq[0] = EOS_BYTE
        seq[1:] = np.frombuffer(raw, dtype=np.uint8)
        encoded.append((seq, len(raw)))
    encoded.sort(key=lambda x: len(x[0]))

    for i in range(0, len(encoded), batch_size):
        batch = encoded[i : i + batch_size]
        max_t = max(len(x[0]) for x in batch)
        x_np = np.full((len(batch), max_t), PAD_BYTE, dtype=np.int64)
        for j, (arr, _) in enumerate(batch):
            x_np[j, : len(arr)] = arr
        x = torch.from_numpy(x_np).to(device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x).logits[:, :-1]
            tgt = x[:, 1:]
            nats = F.cross_entropy(
                logits.reshape(-1, 256),
                tgt.reshape(-1),
                ignore_index=PAD_BYTE,
                reduction="sum",
            ).item()
        total_nats += nats
        total_bytes += sum(b[1] for b in batch)
    model.train()
    return total_nats / (total_bytes * math.log(2.0))


@torch.no_grad()
def eval_bpb_bpe(model: nn.Module, tok: Tokenizer, chunks: list[str], device: str, batch_size: int = 16) -> float:
    model.eval()
    bos_id = tok.token_to_id("<|bos|>")
    total_nats = 0.0
    total_bytes = 0
    encoded = []
    for s in chunks:
        ids = [bos_id] + tok.encode(s).ids
        encoded.append((ids, len(s.encode("utf-8"))))
    encoded.sort(key=lambda x: len(x[0]))

    for i in range(0, len(encoded), batch_size):
        batch = encoded[i : i + batch_size]
        max_t = max(len(x[0]) for x in batch)
        x_np = np.full((len(batch), max_t), bos_id, dtype=np.int64)
        t_np = np.full((len(batch), max_t), -100, dtype=np.int64)
        for j, (ids, _) in enumerate(batch):
            x_np[j, : len(ids)] = ids
            t_np[j, : len(ids)] = ids
        x = torch.from_numpy(x_np).to(device=device)
        t = torch.from_numpy(t_np).to(device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x).logits[:, :-1]
            tgt = t[:, 1:]
            nats = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            ).item()
        total_nats += nats
        total_bytes += sum(b[1] for b in batch)
    model.train()
    return total_nats / (total_bytes * math.log(2.0))


@torch.no_grad()
def measure_utf8_validity_pixel(model: nn.Module, device: str, n_prompts: int = 20, max_new_pixels: int = 32) -> dict:
    """Measure UTF-8 byte validity of generated text on English & Japanese prompts."""
    model.eval()
    en_prompts = [
        "The history of science shows that ",
        "In computer science, an algorithm is ",
        "Water molecules consist of ",
        "During the twentieth century, ",
        "Artificial intelligence has ",
        "The capital city of France is ",
        "When designing a neural network, ",
        "Photosynthesis is the process by which ",
        "Mathematics provides a foundation for ",
        "Modern operating systems manage ",
    ]
    ja_prompts = [
        "日本の歴史において、",
        "人工知能の技術は",
        "地球の気候変動について",
        "コンピュータの仕組みは",
        "新しいエネルギー源として",
        "東京は日本の首都であり、",
        "科学技術の発展によって",
        "プログラミングを学ぶ際には",
        "宇宙の起源を解明するために",
        "経済学の基本的な考え方として",
    ]
    prompts = (en_prompts + ja_prompts)[:n_prompts]
    valid_docs = 0
    total_gen_bytes = 0
    replacement_chars = 0
    samples = {}

    for pr in prompts:
        raw_pr = pr.encode("utf-8")
        if hasattr(model, "generate_text"):
            txt = model.generate_text(pr, max_new_pixels=max_new_pixels, temperature=0.8, top_k=40)
            gen_part = txt[len(pr) :]
            bad = gen_part.count("\ufffd")
            if bad == 0:
                valid_docs += 1
            replacement_chars += bad
            total_gen_bytes += max(1, len(gen_part.encode("utf-8")))
            if len(samples) < 4 and (pr in (en_prompts[0], ja_prompts[0], en_prompts[1], ja_prompts[1])):
                samples[pr] = txt[:160]
        else:
            # PixelOriginalBaseline greedy/sampling generation
            pad = (-len(raw_pr)) % 3
            seq = bytes([EOS_BYTE, EOS_BYTE, EOS_BYTE]) + raw_pr + bytes([0] * pad)
            out = torch.tensor(list(seq), dtype=torch.long, device=device).view(1, -1, 3)
            gen_bytes = bytearray()
            for _ in range(max_new_pixels):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if getattr(model, "within_triplet_ar", False):
                        B, T, _ = out.shape
                        x = model.input_projection(out.to(model.input_projection.weight.dtype) / 127.5 - 1.0)
                        x = x + model.position(torch.arange(T, device=device))[None]
                        for blk in model.blocks:
                            x = blk(x)
                        h = model.norm(x)
                        nxt = model.local_decoder.sample_pixel(h[:, -1], temperature=0.8, top_k=40)
                    else:
                        logits = model(pixel_values=out).logits[:, -1]
                        nxt_c = []
                        for c in range(3):
                            sc = logits[:, c] / 0.8
                            sc[:, PAD_BYTE] = float("-inf")
                            th = sc.topk(40, dim=-1).values[..., -1, None]
                            sc = sc.masked_fill(sc < th, float("-inf"))
                            nxt_c.append(torch.multinomial(F.softmax(sc, dim=-1), 1).squeeze(-1))
                        nxt = torch.stack(nxt_c, dim=-1)
                out = torch.cat((out, nxt.unsqueeze(1)), dim=1)
                trip = nxt[0].tolist()
                if EOS_BYTE in trip:
                    break
                for b in trip:
                    if b != PAD_BYTE and b != EOS_BYTE:
                        gen_bytes.append(b)
            try:
                bytes(gen_bytes).decode("utf-8")
                valid_docs += 1
            except UnicodeDecodeError:
                pass
            decoded = bytes(gen_bytes).decode("utf-8", errors="replace")
            replacement_chars += decoded.count("\ufffd")
            total_gen_bytes += max(1, len(gen_bytes))
            if len(samples) < 4 and (pr in (en_prompts[0], ja_prompts[0], en_prompts[1], ja_prompts[1])):
                samples[pr] = pr + decoded[:120]

    model.train()
    return {
        "valid_utf8_doc_rate": valid_docs / len(prompts),
        "replacement_per_kb": replacement_chars / (total_gen_bytes / 1000.0),
        "samples": samples,
    }


def wsd_lr_mult(frac: float, warmup: float = 0.05, decay_start: float = 0.80, min_mult: float = 0.05) -> float:
    if frac < warmup:
        return max(1e-3, frac / warmup)
    if frac < decay_start:
        return 1.0
    p = min(1.0, (frac - decay_start) / max(1e-6, 1.0 - decay_start))
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * p))


def set_opt_lrs(opts: list[tuple[torch.optim.Optimizer, list[float]]], mult: float):
    for opt, base_lrs in opts:
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * mult


def run_one_experiment(
    name: str,
    kind: str,  # "pixel" | "byte" | "bpe"
    model: nn.Module,
    use_muon: bool,
    train_data: np.ndarray,
    val_en: list[str],
    val_ja: list[str],
    tok: Tokenizer | None,
    budget_sec: float,
    micro_bs: int,
    grad_accum: int,
    seq_len: int,
    device: str = "cuda",
    bytes_per_pos: float = 3.0,
) -> dict:
    print(f"\n{'='*72}\n[EXP] {name} (kind={kind}, seq_len={seq_len}, bs={micro_bs}x{grad_accum}, budget={budget_sec:.0f}s)\n{'='*72}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = model.to(device)
    pstats = count_params(model)
    print(f"[{name}] params: {pstats}", flush=True)

    if use_muon:
        opt_m, opt_a = build_muon_adamw_optimizers(model, muon_lr=0.003, adamw_lr=0.0015, emb_lr=0.005, weight_decay=0.05)
        opts = []
        if opt_m is not None:
            opts.append((opt_m, [pg["lr"] for pg in opt_m.param_groups]))
        opts.append((opt_a, [pg["lr"] for pg in opt_a.param_groups]))
    else:
        opt_a = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
        opts = [(opt_a, [1e-3])]

    compiled = torch.compile(model)
    rng = np.random.default_rng(1337)
    n_total = len(train_data) // 3 if kind == "pixel" else len(train_data)

    def sample_batch():
        starts = rng.integers(0, n_total - seq_len - 2, size=micro_bs)
        if kind == "pixel":
            arr = np.stack([train_data[s * 3 : (s + seq_len) * 3].reshape(seq_len, 3) for s in starts])
            return torch.from_numpy(arr).to(device=device, dtype=torch.long, non_blocking=True)
        else:
            arr = np.stack([train_data[s : s + seq_len].astype(np.int64) for s in starts])
            return torch.from_numpy(arr).to(device=device, dtype=torch.long, non_blocking=True)

    # Compile & warmup (3 steps excluded from steady-state wall-clock budget)
    compiled.train()
    t_warm = time.perf_counter()
    for _ in range(3):
        for opt, _ in opts:
            opt.zero_grad(set_to_none=True)
        x = sample_batch()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = compiled(pixel_values=x, labels=x).loss if kind == "pixel" else compiled(input_ids=x, labels=x).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt, _ in opts:
            opt.step()
    torch.cuda.synchronize()
    print(f"[{name}] compile+warmup done in {time.perf_counter()-t_warm:.1f}s (init loss={loss.item():.4f})", flush=True)

    # Re-reset model weights cleanly after compile warmup? No, 3 steps at warm LR is negligible,
    # and keeping compiled graph hot avoids recompile. Still reset peak mem & start exact timer!
    torch.cuda.reset_peak_memory_stats()

    def do_eval():
        if kind == "pixel":
            en = eval_bpb_pixel(model, val_en, device)
            ja = eval_bpb_pixel(model, val_ja, device)
        elif kind == "byte":
            en = eval_bpb_byte(model, val_en, device)
            ja = eval_bpb_byte(model, val_ja, device)
        else:
            en = eval_bpb_bpe(model, tok, val_en, device)
            ja = eval_bpb_bpe(model, tok, val_ja, device)
        return en, ja, 0.5 * (en + ja)

    history = []
    train_time = 0.0
    step = 0
    total_positions = 0
    next_eval_sec = 60.0

    while train_time < budget_sec:
        frac = min(1.0, train_time / budget_sec)
        set_opt_lrs(opts, wsd_lr_mult(frac))

        t0 = time.perf_counter()
        for opt, _ in opts:
            opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x = sample_batch()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = compiled(pixel_values=x, labels=x) if kind == "pixel" else compiled(input_ids=x, labels=x)
                l = out.loss / grad_accum
            l.backward()
            step_loss += l.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt, _ in opts:
            opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        train_time += dt
        step += 1
        total_positions += micro_bs * grad_accum * seq_len

        if train_time >= next_eval_sec or train_time >= budget_sec:
            en_bpb, ja_bpb, avg_bpb = do_eval()
            bytes_seen = total_positions * bytes_per_pos
            bps = bytes_seen / max(1e-6, train_time)
            rec = {
                "step": step,
                "train_sec": round(train_time, 1),
                "positions": total_positions,
                "bytes_seen": int(bytes_seen),
                "bytes_per_sec": round(bps, 1),
                "train_loss": round(step_loss, 4),
                "val_en_bpb": round(en_bpb, 4),
                "val_ja_bpb": round(ja_bpb, 4),
                "val_avg_bpb": round(avg_bpb, 4),
            }
            history.append(rec)
            print(
                f"[{name}] t={train_time:5.1f}s step={step:4d} | {bps/1e3:6.1f} KB/s | "
                f"EN={en_bpb:.4f} JA={ja_bpb:.4f} AVG={avg_bpb:.4f} BPB",
                flush=True,
            )
            next_eval_sec += 60.0

    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9
    utf8_info = measure_utf8_validity_pixel(model, device) if kind == "pixel" else None
    if utf8_info:
        print(
            f"[{name}] UTF-8 valid docs: {utf8_info['valid_utf8_doc_rate']*100:.1f}%, "
            f"repl/KB: {utf8_info['replacement_per_kb']:.2f}",
            flush=True,
        )

    res = {
        "name": name,
        "kind": kind,
        "params": pstats,
        "seq_len": seq_len,
        "batch_positions": micro_bs * grad_accum * seq_len,
        "steps": step,
        "train_sec": round(train_time, 2),
        "total_positions": total_positions,
        "bytes_seen": int(total_positions * bytes_per_pos),
        "bytes_per_sec": round((total_positions * bytes_per_pos) / max(1e-6, train_time), 1),
        "peak_mem_gb": round(peak_mem_gb, 3),
        "final": history[-1],
        "history": history,
        "utf8_eval": utf8_info,
    }
    del compiled, model, opts
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./data/packed")
    ap.add_argument("--out_dir", default="./results")
    ap.add_argument("--budget_sec", type=float, default=240.0, help="Steady-state GPU seconds per model")
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of experiment names to run")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_en = load_val_chunks(data_dir / "val_en_docs.jsonl", max_bytes=1_200_000, chunk_max_bytes=1533)
    val_ja = load_val_chunks(data_dir / "val_ja_docs.jsonl", max_bytes=1_200_000, chunk_max_bytes=1533)
    print(f"[val] Loaded {len(val_en)} EN chunks & {len(val_ja)} JA chunks", flush=True)

    ab_jsonl = data_dir / "ablation_docs.jsonl"
    pixel_bin = np.fromfile(data_dir / "ablation_train.bin", dtype=np.uint8)  # 377MB in RAM -> zero HDD contention!
    byte_bin = prepare_byte_bin(ab_jsonl, data_dir / "ablation_byte.bin")
    bpe_tok = train_or_load_bpe(ab_jsonl, out_dir / "bpe_32k.json", vocab_size=32768)
    bpe_bin = prepare_bpe_bin(ab_jsonl, bpe_tok, data_dir / "ablation_bpe.bin")

    # Compute exact average bytes per BPE token on the ablation corpus
    bpe_bytes_per_tok = len(byte_bin) / max(1, len(bpe_bin))
    print(f"[stats] BPE average raw bytes per token (bilingual): {bpe_bytes_per_tok:.3f}", flush=True)

    # Common ~27M active backbone scale (d=512, L=8, H=8, KV=4, FFN=2048)
    # All models cover ~1536 bytes context window (512 RGB pixels, 1536 bytes, ~448 BPE tokens)
    # and match ~24,576 bytes per optimizer step (16*512*3 = 24,576 bytes)!
    experiments = [
        (
            "1_Pixel_Original",
            "pixel",
            lambda: PixelOriginalBaseline(
                hidden_size=512, num_hidden_layers=8, num_attention_heads=8,
                intermediate_size=2048, max_position_embeddings=520, within_triplet_ar=False
            ),
            False, pixel_bin, 16, 1, 512, 3.0,
        ),
        (
            "2_Pixel_CondHead",
            "pixel",
            lambda: PixelOriginalBaseline(
                hidden_size=512, num_hidden_layers=8, num_attention_heads=8,
                intermediate_size=2048, max_position_embeddings=520, within_triplet_ar=True, d_local=256
            ),
            False, pixel_bin, 16, 1, 512, 3.0,
        ),
        (
            "3_PixelV2_Base",
            "pixel",
            lambda: PixelV2ForCausalLM(PixelV2Config(
                hidden_size=512, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=4,
                intermediate_size=2048, max_position_embeddings=520, mlp_type="relu2",
                input_mode="discrete_conv", head_mode="ar_local", d_local=256, n_local_layers=2, n_local_heads=4,
                use_engram=False, byte_emb_dim=192, conv_kernel=6,
            )),
            True, pixel_bin, 16, 1, 512, 3.0,
        ),
        (
            "4_PixelV2_Engram",
            "pixel",
            lambda: PixelV2ForCausalLM(PixelV2Config(
                hidden_size=512, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=4,
                intermediate_size=2048, max_position_embeddings=520, mlp_type="relu2",
                input_mode="discrete_conv", head_mode="ar_local", d_local=256, n_local_layers=2, n_local_heads=4,
                use_engram=True, engram_buckets=65537, engram_hash_dim=64, engram_layer=2,
                byte_emb_dim=192, conv_kernel=6,
            )),
            True, pixel_bin, 16, 1, 512, 3.0,
        ),
        (
            "5_Byte_Modern",
            "byte",
            lambda: ModernTokenLM(
                vocab_size=256, hidden_size=512, num_hidden_layers=8, num_attention_heads=8,
                num_key_value_heads=4, intermediate_size=2048, max_position_embeddings=1536, mlp_type="relu2"
            ),
            True, byte_bin, 8, 2, 1536, 1.0,
        ),
        (
            "6_BPE_Modern",
            "bpe",
            lambda: ModernTokenLM(
                vocab_size=bpe_tok.get_vocab_size(), hidden_size=512, num_hidden_layers=8, num_attention_heads=8,
                num_key_value_heads=4, intermediate_size=2048, max_position_embeddings=512, mlp_type="relu2"
            ),
            True, bpe_bin, 16, 1, 448, bpe_bytes_per_tok,
        ),
        (
            "7_PixelV3_ByteLocal",
            "pixel",
            lambda: PixelV2ForCausalLM(PixelV2Config(
                hidden_size=512, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=4,
                intermediate_size=2048, max_position_embeddings=520, mlp_type="relu2",
                input_mode="byte_local_enc", head_mode="byte_stream_local",
                d_local=256, n_enc_layers=1, n_local_layers=2, n_local_heads=4,
                use_engram=False, conv_kernel=6,
            )),
            True, pixel_bin, 16, 1, 512, 3.0,
        ),
    ]

    out_path = out_dir / "ablation_results.json"
    all_results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"runs": {}, "bpe_bytes_per_tok": bpe_bytes_per_tok}
    all_results["bpe_bytes_per_tok"] = bpe_bytes_per_tok

    for name, kind, factory, use_muon, data, mbs, ga, slen, bpp in experiments:
        if args.only and name not in args.only:
            continue
        res = run_one_experiment(
            name=name, kind=kind, model=factory(), use_muon=use_muon,
            train_data=data, val_en=val_en, val_ja=val_ja, tok=bpe_tok,
            budget_sec=args.budget_sec, micro_bs=mbs, grad_accum=ga, seq_len=slen, bytes_per_pos=bpp,
        )
        all_results["runs"][name] = res
        out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 92)
    print(f"{'Model':20s} | {'ActiveP':>8s} | {'TotalP':>8s} | {'KB/s':>7s} | {'VRAM':>5s} | {'EN BPB':>7s} | {'JA BPB':>7s} | {'AVG BPB':>7s}")
    print("-" * 92)
    for name, r in all_results["runs"].items():
        f = r["final"]
        print(
            f"{name:20s} | {r['params']['active_dense']/1e6:7.2f}M | {r['params']['total']/1e6:7.2f}M | "
            f"{r['bytes_per_sec']/1e3:7.1f} | {r['peak_mem_gb']:4.2f}G | "
            f"{f['val_en_bpb']:7.4f} | {f['val_ja_bpb']:7.4f} | {f['val_avg_bpb']:7.4f}"
        )
    print("=" * 92, flush=True)


if __name__ == "__main__":
    main()
