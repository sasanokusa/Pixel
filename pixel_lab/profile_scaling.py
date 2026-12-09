"""Throughput profiler & 72-hour compute-optimal sizing tool for Flagship Pixel-V3 on RTX 5060 Ti 16GB.

Tests:
  1. Micro-ablations (BF16 vs FP8 tensorwise loss parity, ReLU^2 vs SwiGLU, Muon LR) on Pixel-V3
  2. 72-hour scaling candidates (160M to 360M dense Pixel-V3, ctx=768..1024 pixels = 2.3..3.1 KB, VRAM, TFLOPS, B-pixels)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pixel_lab  # noqa: F401

import numpy as np
import torch
from torchao.float8 import Float8LinearConfig, convert_to_float8_training

from pixel_lab.models import PixelV2Config, PixelV2ForCausalLM, build_muon_adamw_optimizers, count_params
from pixel_lab.run_ablations import eval_bpb_pixel, load_val_chunks, set_opt_lrs, wsd_lr_mult

torch.set_float32_matmul_precision("high")


def apply_fp8_backbone(model: PixelV2ForCausalLM):
    def fp8_filter(mod, fqn):
        return (
            isinstance(mod, torch.nn.Linear)
            and fqn.startswith("blocks.")
            and mod.in_features % 16 == 0
            and mod.out_features % 16 == 0
        )

    convert_to_float8_training(
        model,
        config=Float8LinearConfig.from_recipe_name("tensorwise"),
        module_filter_fn=fp8_filter,
    )


def profile_config(
    label: str,
    cfg: PixelV2Config,
    micro_bs: int,
    grad_accum: int,
    seq_len: int,
    use_fp8: bool = True,
    hours: float = 72.0,
) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = "cuda"

    m = PixelV2ForCausalLM(cfg).to(device)
    pstats = count_params(m)
    if use_fp8:
        apply_fp8_backbone(m)
    opt_m, opt_a = build_muon_adamw_optimizers(m, muon_lr=0.003, adamw_lr=0.0015, emb_lr=0.004)
    cm = torch.compile(m)

    x = torch.randint(0, 250, (micro_bs, seq_len, 3), device=device, dtype=torch.long)

    def run_step():
        if opt_m is not None:
            opt_m.zero_grad(set_to_none=True)
        opt_a.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = cm(pixel_values=x, labels=x).loss / grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if opt_m is not None:
            opt_m.step()
        opt_a.step()

    try:
        for _ in range(2):
            run_step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        iters = 5
        for _ in range(iters):
            run_step()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        step_pix = micro_bs * grad_accum * seq_len
        pix_s = step_pix / dt
        bytes_s = pix_s * 3.0
        # Active FLOPs: backbone (at T) + local enc/dec (at 3T)
        n_global = sum(p.numel() for n, p in m.named_parameters() if n.startswith("blocks."))
        n_local = sum(p.numel() for n, p in m.named_parameters() if n.startswith(("enc_blocks.", "local_decoder.blocks.")))
        eff_flops_per_pix = 6.0 * (n_global + 3.0 * n_local)
        tflops = (eff_flops_per_pix * step_pix) / dt / 1e12
        total_pix_h = pix_s * (hours * 3600.0)
        total_bytes_gb = total_pix_h * 3.0 / 1e9
        pix_per_param = total_pix_h / max(1, pstats["non_emb"])
        rec = {
            "label": label,
            "use_fp8": use_fp8,
            "micro_bs": micro_bs,
            "grad_accum": grad_accum,
            "seq_len": seq_len,
            "params": pstats,
            "ms_per_step": round(dt * 1e3, 1),
            "pix_per_sec": round(pix_s, 0),
            "kb_per_sec": round(bytes_s / 1e3, 1),
            "tflops": round(tflops, 2),
            "peak_vram_gb": round(peak_gb, 2),
            "proj_hours": hours,
            "proj_billion_pixels": round(total_pix_h / 1e9, 3),
            "proj_gb_utf8": round(total_bytes_gb, 2),
            "proj_bpe_equiv_B": round(total_bytes_gb / 4.676, 2),
            "proj_pix_per_param": round(pix_per_param, 1),
        }
        print(
            f"{label:30s} | P={pstats['total']/1e6:5.1f}M | {pix_s:6.0f} pix/s ({bytes_s/1e3:5.1f} KB/s) | "
            f"{tflops:4.1f} TF | VRAM={peak_gb:5.2f}G | {hours:.0f}h -> {total_pix_h/1e9:.2f}B pix "
            f"({total_bytes_gb:.1f} GB / {total_bytes_gb/4.676:.2f}B BPE, {pix_per_param:.1f} pix/P)",
            flush=True,
        )
    except torch.cuda.OutOfMemoryError as e:
        rec = {"label": label, "error": f"OOM: {e}"}
        print(f"{label:30s} | OOM!", flush=True)

    del cm, m, opt_m, opt_a
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def run_micro_ablation(
    name: str,
    cfg: PixelV2Config,
    train_bin: np.ndarray,
    val_en: list[str],
    val_ja: list[str],
    use_fp8: bool = False,
    muon_lr: float = 0.003,
    budget_sec: float = 180.0,
    micro_bs: int = 8,
    grad_accum: int = 4,
    seq_len: int = 512,
) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda"

    m = PixelV2ForCausalLM(cfg).to(device)
    pstats = count_params(m)
    if use_fp8:
        apply_fp8_backbone(m)
    opt_m, opt_a = build_muon_adamw_optimizers(m, muon_lr=muon_lr, adamw_lr=0.0015, emb_lr=0.004, weight_decay=0.05)
    opts = []
    if opt_m is not None:
        opts.append((opt_m, [pg["lr"] for pg in opt_m.param_groups]))
    opts.append((opt_a, [pg["lr"] for pg in opt_a.param_groups]))
    cm = torch.compile(m)

    rng = np.random.default_rng(777)
    n_pix = len(train_bin) // 3

    def get_batch():
        starts = rng.integers(0, n_pix - seq_len - 2, size=micro_bs)
        arr = np.stack([train_bin[s * 3 : (s + seq_len) * 3].reshape(seq_len, 3) for s in starts])
        return torch.from_numpy(arr).to(device=device, dtype=torch.long, non_blocking=True)

    cm.train()
    for _ in range(2):
        for o, _ in opts:
            o.zero_grad(set_to_none=True)
        x = get_batch()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = cm(pixel_values=x, labels=x).loss
        loss.backward()
        for o, _ in opts:
            o.step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t_train = 0.0
    step = 0
    pix_seen = 0
    while t_train < budget_sec:
        set_opt_lrs(opts, wsd_lr_mult(min(1.0, t_train / budget_sec)))
        t0 = time.perf_counter()
        for o, _ in opts:
            o.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            x = get_batch()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = cm(pixel_values=x, labels=x).loss / grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        for o, _ in opts:
            o.step()
        torch.cuda.synchronize()
        t_train += time.perf_counter() - t0
        step += 1
        pix_seen += micro_bs * grad_accum * seq_len

    en = eval_bpb_pixel(m, val_en, device, batch_size=8)
    ja = eval_bpb_pixel(m, val_ja, device, batch_size=8)
    avg = 0.5 * (en + ja)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    pix_s = pix_seen / t_train
    print(
        f"[micro] {name:26s} | steps={step:4d} | {pix_s:6.0f} pix/s ({pix_s*3/1e3:5.1f} KB/s) | "
        f"VRAM={peak_gb:.2f}G | EN={en:.4f} JA={ja:.4f} AVG={avg:.4f}",
        flush=True,
    )
    res = {
        "name": name,
        "params": pstats,
        "steps": step,
        "pix_per_sec": round(pix_s, 1),
        "kb_per_sec": round(pix_s * 3 / 1e3, 1),
        "peak_vram_gb": round(peak_gb, 2),
        "val_en_bpb": round(en, 4),
        "val_ja_bpb": round(ja, 4),
        "val_avg_bpb": round(avg, 4),
    }
    del cm, m, opts
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["micro", "scale", "both"], default="both")
    ap.add_argument("--data_dir", default=os.environ.get("PIXEL_DATA_DIR", "./data/packed"))
    ap.add_argument("--out_dir", default=os.environ.get("PIXEL_RUN_DIR", "./runs/results"))
    ap.add_argument("--hours", type=float, default=72.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    if args.mode in ("micro", "both"):
        data_dir = Path(args.data_dir)
        val_en = load_val_chunks(data_dir / "val_en_docs.jsonl", max_bytes=1_000_000, chunk_max_bytes=1533)
        val_ja = load_val_chunks(data_dir / "val_ja_docs.jsonl", max_bytes=1_000_000, chunk_max_bytes=1533)
        train_bin = np.fromfile(data_dir / "ablation_train.bin", dtype=np.uint8)

        base_kw = dict(
            hidden_size=768, num_hidden_layers=12, num_attention_heads=12, num_key_value_heads=4,
            max_position_embeddings=520, input_mode="byte_local_enc", head_mode="byte_stream_local",
            d_local=384, n_enc_layers=1, n_local_layers=2, n_local_heads=6,
            use_engram=False, conv_kernel=6,
        )
        micro_runs = [
            ("V3_BF16_ReLU2_lr3e-3",   PixelV2Config(intermediate_size=3072, mlp_type="relu2",  **base_kw), False, 0.003),
            ("V3_FP8_ReLU2_lr3e-3",    PixelV2Config(intermediate_size=3072, mlp_type="relu2",  **base_kw), True,  0.003),
            ("V3_FP8_SwiGLU_lr3e-3",   PixelV2Config(intermediate_size=2048, mlp_type="swiglu", **base_kw), True,  0.003),
            ("V3_FP8_ReLU2_lr4.5e-3",  PixelV2Config(intermediate_size=3072, mlp_type="relu2",  **base_kw), True,  0.0045),
        ]
        results["micro"] = []
        for name, cfg, fp8, mlr in micro_runs:
            results["micro"].append(run_micro_ablation(name, cfg, train_bin, val_en, val_ja, use_fp8=fp8, muon_lr=mlr, budget_sec=150.0))

    if args.mode in ("scale", "both"):
        candidates = [
            ("175M_d896_L16_ctx768_FP8",   PixelV2Config(hidden_size=896,  num_hidden_layers=16, num_attention_heads=14, num_key_value_heads=2, intermediate_size=3584, max_position_embeddings=1024, input_mode="byte_local_enc", head_mode="byte_stream_local", d_local=384, n_enc_layers=1, n_local_layers=2, n_local_heads=6, use_engram=False), 8, 8, 768, True),
            ("235M_d1024_L18_ctx768_BF16", PixelV2Config(hidden_size=1024, num_hidden_layers=18, num_attention_heads=16, num_key_value_heads=4, intermediate_size=4096, max_position_embeddings=1024, input_mode="byte_local_enc", head_mode="byte_stream_local", d_local=384, n_enc_layers=1, n_local_layers=2, n_local_heads=6, use_engram=False), 6, 10, 768, False),
            ("235M_d1024_L18_ctx768_FP8",  PixelV2Config(hidden_size=1024, num_hidden_layers=18, num_attention_heads=16, num_key_value_heads=4, intermediate_size=4096, max_position_embeddings=1024, input_mode="byte_local_enc", head_mode="byte_stream_local", d_local=384, n_enc_layers=1, n_local_layers=2, n_local_heads=6, use_engram=False), 6, 10, 768, True),
            ("280M_d1024_L22_ctx768_FP8",  PixelV2Config(hidden_size=1024, num_hidden_layers=22, num_attention_heads=16, num_key_value_heads=4, intermediate_size=4096, max_position_embeddings=1024, input_mode="byte_local_enc", head_mode="byte_stream_local", d_local=384, n_enc_layers=1, n_local_layers=2, n_local_heads=6, use_engram=False), 6, 10, 768, True),
            ("280M_d1024_L22_ctx1024_FP8", PixelV2Config(hidden_size=1024, num_hidden_layers=22, num_attention_heads=16, num_key_value_heads=4, intermediate_size=4096, max_position_embeddings=1024, input_mode="byte_local_enc", head_mode="byte_stream_local", d_local=384, n_enc_layers=1, n_local_layers=2, n_local_heads=6, use_engram=False), 4, 12, 1024, True),
            ("330M_d1152_L20_ctx768_FP8",  PixelV2Config(hidden_size=1152, num_hidden_layers=20, num_attention_heads=18, num_key_value_heads=3, intermediate_size=4608, max_position_embeddings=1024, input_mode="byte_local_enc", head_mode="byte_stream_local", d_local=384, n_enc_layers=1, n_local_layers=2, n_local_heads=6, use_engram=False), 4, 15, 768, True),
        ]
        results["scale"] = []
        for label, cfg, mbs, ga, slen, fp8 in candidates:
            results["scale"].append(profile_config(label, cfg, mbs, ga, slen, use_fp8=fp8, hours=args.hours))

    out_path = out_dir / "scaling_profile_72h.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
