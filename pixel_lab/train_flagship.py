"""Flagship Pixel-V2/V3 (Tokenizer-Free RGB 3-Byte LLM) 72-Hour Resumable Trainer.

Features:
  - 100% Pause/Resume safe: checks `control.json` every optimizer step; on "pause", atomically saves
    full FP32 model + Muon/AdamW states + cumulative GPU training time + exact data stream cursor to
    `<out_dir>/checkpoint_resume.pt` and exits cleanly so 100% of GPU VRAM is released!
  - HDD-optimized RAM-buffered Shard Prefetcher: sequentially loads one 256MB shard into RAM at a time
    in a background thread -> zero random HDD seeks, 100% GPU utilization!
  - Supports WSD (Warmup -> Stable -> Cosine Decay + High-Quality Annealing Data) across arbitrary
    pause/resume sessions using cumulative active GPU training seconds.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

# Suppress visible ptxas.exe / cl.exe console popups during torch.compile on Windows
# (both in this process and in any torch._inductor compile_worker child processes).
if sys.platform == "win32":
    import subprocess as _sp

    _NO_CONSOLE_DIR = str(Path(__file__).resolve().parent / "_no_console")
    _cur_pp = os.environ.get("PYTHONPATH", "")
    if _NO_CONSOLE_DIR not in _cur_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = f"{_NO_CONSOLE_DIR}{os.pathsep}{_cur_pp}" if _cur_pp else _NO_CONSOLE_DIR
    if not getattr(_sp.Popen.__init__, "_pixel_no_window_patched", False):
        _orig_popen_init = _sp.Popen.__init__

        def _no_window_popen_init(self, *args, **kwargs):
            cf = kwargs.get("creationflags", 0) or 0
            if not (cf & (0x00000010 | 0x00000008)):
                kwargs["creationflags"] = cf | 0x08000000  # CREATE_NO_WINDOW
            return _orig_popen_init(self, *args, **kwargs)

        _no_window_popen_init._pixel_no_window_patched = True
        _sp.Popen.__init__ = _no_window_popen_init

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pixel_lab  # noqa: F401

import numpy as np
import torch
from safetensors.torch import save_file
from torchao.float8 import Float8LinearConfig, convert_to_float8_training

from pixel_lab.models import (
    PixelV2Config,
    PixelV2ForCausalLM,
    build_muon_adamw_optimizers,
    count_params,
)
from pixel_lab.run_ablations import eval_bpb_pixel, load_val_chunks, measure_utf8_validity_pixel, set_opt_lrs

torch.set_float32_matmul_precision("high")


def atomic_replace_retry(src: Path, dst: Path, retries: int = 15, base_sleep: float = 0.02):
    """Windows-safe os.replace with retry on transient PermissionError (WinError 5/32)."""
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(min(0.25, base_sleep * (1.5 ** attempt)))


def atomic_write_json(path: Path, obj: dict, ignore_errors: bool = False):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
        atomic_replace_retry(tmp, path)
    except PermissionError:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        if not ignore_errors:
            raise


def read_control_command(ctrl_path: Path) -> str:
    if not ctrl_path.exists():
        return "run"
    try:
        return json.loads(ctrl_path.read_text(encoding="utf-8")).get("command", "run")
    except Exception:
        return "run"


class HDDPrefetchRGBStream:
    """Sequential-read RAM-buffered shard reader with background prefetch (zero HDD random seeks!)."""

    def __init__(self, shard_paths: list[Path], seq_len: int, seed: int = 42):
        self.shard_paths = [Path(p) for p in shard_paths]
        self.seq_len = seq_len
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.epoch = 0
        self.shard_order = list(range(len(self.shard_paths)))
        self.rng.shuffle(self.shard_order)
        self.shard_pos = 0
        self.cur_buf: np.ndarray | None = None
        self.cur_starts: np.ndarray | None = None
        self.cur_idx = 0
        self.cur_offset = 0

        self._prefetch_thread: threading.Thread | None = None
        self._prefetch_result: tuple[np.ndarray, int, int, list[int]] | None = None
        self._load_current_and_prefetch()

    def _next_plan(self, pos: int, order: list[int], epoch: int) -> tuple[int, list[int], int]:
        if pos >= len(order):
            epoch += 1
            pos = 0
            order = list(range(len(self.shard_paths)))
            np.random.default_rng(self.seed + epoch * 10007).shuffle(order)
        return pos, order, epoch

    def _read_shard_ram(self, path: Path) -> np.ndarray:
        # Pure sequential read into RAM (~1.5s for 268MB on HDD) -> zero random seeks afterwards!
        return np.fromfile(path, dtype=np.uint8)

    def _start_prefetch(self):
        nxt_pos, nxt_order, nxt_epoch = self._next_plan(self.shard_pos, self.shard_order, self.epoch)
        nxt_path = self.shard_paths[nxt_order[nxt_pos]]

        def worker():
            buf = self._read_shard_ram(nxt_path)
            self._prefetch_result = (buf, nxt_pos + 1, nxt_epoch, nxt_order)

        self._prefetch_result = None
        self._prefetch_thread = threading.Thread(target=worker, daemon=True)
        self._prefetch_thread.start()

    def _activate_buffer(self, buf: np.ndarray, offset: int | None = None, cur_idx: int = 0):
        n_pix = len(buf) // 3
        if offset is None:
            offset = int(self.rng.integers(0, self.seq_len))
        n_chunks = (n_pix - offset - 1) // self.seq_len
        starts = offset + np.arange(n_chunks, dtype=np.int64) * self.seq_len
        # Deterministic shuffle seeded by (epoch, shard_pos, offset) so resume is exact!
        shuf_rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + self.shard_pos * 997 + offset)
        shuf_rng.shuffle(starts)
        self.cur_buf = buf
        self.cur_offset = offset
        self.cur_starts = starts
        self.cur_idx = min(cur_idx, len(starts))

    def _load_current_and_prefetch(self, restore_state: dict | None = None):
        if restore_state is not None:
            self.epoch = int(restore_state["epoch"])
            self.shard_order = list(restore_state["shard_order"])
            self.shard_pos = int(restore_state["shard_pos"])
            cur_slot = max(0, self.shard_pos - 1)
            path = self.shard_paths[self.shard_order[cur_slot]]
            buf = self._read_shard_ram(path)
            self._activate_buffer(buf, offset=int(restore_state["cur_offset"]), cur_idx=int(restore_state["cur_idx"]))
            self._start_prefetch()
            return

        if self._prefetch_thread is not None:
            self._prefetch_thread.join()
            self._prefetch_thread = None
        if self._prefetch_result is not None:
            buf, self.shard_pos, self.epoch, self.shard_order = self._prefetch_result
            self._prefetch_result = None
        else:
            self.shard_pos, self.shard_order, self.epoch = self._next_plan(self.shard_pos, self.shard_order, self.epoch)
            path = self.shard_paths[self.shard_order[self.shard_pos]]
            self.shard_pos += 1
            buf = self._read_shard_ram(path)
        self._activate_buffer(buf)
        self._start_prefetch()

    def state_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "shard_order": self.shard_order,
            "shard_pos": self.shard_pos,
            "cur_offset": self.cur_offset,
            "cur_idx": self.cur_idx,
        }

    def load_state_dict(self, st: dict):
        if self._prefetch_thread is not None:
            self._prefetch_thread.join()
            self._prefetch_thread = None
        self._load_current_and_prefetch(restore_state=st)

    def next_batch(self, batch_size: int, device: str) -> torch.Tensor:
        rows = []
        while len(rows) < batch_size:
            if self.cur_idx >= len(self.cur_starts):
                self._load_current_and_prefetch()
            s = int(self.cur_starts[self.cur_idx])
            self.cur_idx += 1
            rows.append(self.cur_buf[s * 3 : (s + self.seq_len) * 3].reshape(self.seq_len, 3))
        arr = np.stack(rows)
        return torch.from_numpy(arr).to(device=device, dtype=torch.long, non_blocking=True)


def wsd_schedule(frac: float, warmup_frac: float = 0.015, decay_start: float = 0.85, min_mult: float = 0.02) -> float:
    if frac < warmup_frac:
        return max(1e-3, frac / warmup_frac)
    if frac < decay_start:
        return 1.0
    p = min(1.0, (frac - decay_start) / max(1e-6, 1.0 - decay_start))
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * p))


def extract_clean_state_dict(model: PixelV2ForCausalLM) -> dict[str, torch.Tensor]:
    sd = {}
    for k, v in model.state_dict().items():
        if hasattr(v, "to_original_precision"):
            sd[k] = v.to_original_precision().detach().cpu()
        else:
            sd[k] = v.detach().cpu()
    return sd


def save_hf_checkpoint(model: PixelV2ForCausalLM, save_dir: Path, meta: dict):
    save_dir.mkdir(parents=True, exist_ok=True)
    sd = extract_clean_state_dict(model)
    model.config.save_pretrained(save_dir)
    tmp_st = save_dir / "model.safetensors.tmp"
    save_file(sd, str(tmp_st))
    atomic_replace_retry(tmp_st, save_dir / "model.safetensors")
    atomic_write_json(save_dir / "training_meta.json", meta)


def save_resume_state(
    path: Path,
    model: PixelV2ForCausalLM,
    opt_m: torch.optim.Optimizer | None,
    opt_a: torch.optim.Optimizer,
    train_stream: HDDPrefetchRGBStream,
    anneal_stream: HDDPrefetchRGBStream,
    extra: dict,
):
    payload = {
        "model": extract_clean_state_dict(model),
        "opt_m": opt_m.state_dict() if opt_m is not None else None,
        "opt_a": opt_a.state_dict(),
        "train_stream": train_stream.state_dict(),
        "anneal_stream": anneal_stream.state_dict(),
        "extra": extra,
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    atomic_replace_retry(tmp, path)


def apply_fp8_backbone(model: PixelV2ForCausalLM, fp8_local: bool = False):
    def fp8_filter(mod, fqn):
        if not isinstance(mod, torch.nn.Linear):
            return False
        if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
            return False
        if fqn.startswith("blocks."):
            return True
        if fp8_local and fqn.startswith(("enc_blocks.", "local_decoder.blocks.")):
            return True
        return False

    convert_to_float8_training(
        model,
        config=Float8LinearConfig.from_recipe_name("tensorwise"),
        module_filter_fn=fp8_filter,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.environ.get("PIXEL_DATA_DIR", "./data/packed"))
    ap.add_argument("--out_dir", default=os.environ.get("PIXEL_RUN_DIR", "./runs/flagship_72h"))
    ap.add_argument("--train_hours", type=float, default=72.0)
    ap.add_argument("--resume", action="store_true", default=False)
    # Architecture
    ap.add_argument("--hidden_size", type=int, default=1024)
    ap.add_argument("--num_layers", type=int, default=20)
    ap.add_argument("--num_heads", type=int, default=16)
    ap.add_argument("--num_kv_heads", type=int, default=4)
    ap.add_argument("--intermediate_size", type=int, default=4096)
    ap.add_argument("--mlp_type", default="relu2")
    ap.add_argument("--input_mode", default="byte_local_enc")
    ap.add_argument("--head_mode", default="byte_stream_local")
    ap.add_argument("--seq_len", type=int, default=768)
    ap.add_argument("--max_pos", type=int, default=1024)
    ap.add_argument("--d_local", type=int, default=384)
    ap.add_argument("--n_enc_layers", type=int, default=1)
    ap.add_argument("--n_local_layers", type=int, default=2)
    ap.add_argument("--n_local_heads", type=int, default=6)
    ap.add_argument("--byte_emb_dim", type=int, default=256)
    ap.add_argument("--use_engram", action="store_true", default=False)
    ap.add_argument("--engram_buckets", type=int, default=131071)
    ap.add_argument("--engram_hash_dim", type=int, default=64)
    ap.add_argument("--engram_layer", type=int, default=2)
    # Optimization
    ap.add_argument("--micro_bs", type=int, default=6)
    ap.add_argument("--grad_accum", type=int, default=10)
    ap.add_argument("--muon_lr", type=float, default=0.003)
    ap.add_argument("--adamw_lr", type=float, default=0.0015)
    ap.add_argument("--emb_lr", type=float, default=0.004)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--use_fp8", action="store_true", default=True)
    ap.add_argument("--no_fp8", dest="use_fp8", action="store_false")
    ap.add_argument("--fp8_local", action="store_true", default=False)
    ap.add_argument("--eval_interval_sec", type=float, default=1800.0)
    ap.add_argument("--milestone_interval_sec", type=float, default=21600.0)
    ap.add_argument("--decay_start", type=float, default=0.85)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Mirror stdout/stderr directly to clean UTF-8 stdout.log inside out_dir (avoids PowerShell UTF-16 redirection)
    if os.environ.get("PIXEL_INTERNAL_LOG", "0") == "1":
        _lf = open(out_dir / "stdout.log", "a", encoding="utf-8", buffering=1)
        class _Tee:
            def __init__(self, a, b): self.a, self.b = a, b
            def write(self, s):
                try: self.a.write(s)
                except Exception: pass
                self.b.write(s)
            def flush(self):
                try: self.a.flush()
                except Exception: pass
                self.b.flush()
        sys.stdout = _Tee(sys.stdout, _lf)
        sys.stderr = _Tee(sys.stderr, _lf)
    cfg_json_path = out_dir / "run_config.json"
    ctrl_path = out_dir / "control.json"
    status_path = out_dir / "status.json"
    log_path = out_dir / "train_log.jsonl"
    resume_path = out_dir / "checkpoint_resume.pt"

    # When resuming via GUI button with `--resume`, load exact saved args from run_config.json!
    if args.resume and cfg_json_path.exists():
        saved = json.loads(cfg_json_path.read_text(encoding="utf-8"))["args"]
        for k, v in saved.items():
            if k not in ("resume",):
                setattr(args, k, v)
        print(f"[resume] Loaded saved run_config from {cfg_json_path}", flush=True)

    # Single-instance guard: abort immediately if another live trainer owns this out_dir
    prev_status: dict = {}
    if status_path.exists():
        try:
            prev_status = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            prev_status = {}
    prev_pid = prev_status.get("pid")
    if prev_pid and int(prev_pid) != os.getpid():
        try:
            if sys.platform == "win32":
                import ctypes

                h = ctypes.windll.kernel32.OpenProcess(0x00100000 | 0x1000, False, int(prev_pid))
                if h:
                    code = ctypes.c_ulong()
                    ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
                    ctypes.windll.kernel32.CloseHandle(h)
                    if code.value == 259:  # STILL_ACTIVE
                        print(f"[guard] Trainer PID {prev_pid} is already running for {out_dir}. Exiting duplicate instance.", flush=True)
                        return
            else:
                os.kill(int(prev_pid), 0)
                print(f"[guard] Trainer PID {prev_pid} is already running for {out_dir}. Exiting duplicate instance.", flush=True)
                return
        except Exception:
            pass

    atomic_write_json(ctrl_path, {"command": "run", "updated_at": datetime.now().isoformat()})
    # Preserve prior progress metrics during startup/compile so the GUI never flashes 0.00h / Step 0
    status_state = dict(prev_status) if prev_status else {}
    status_state.update({
        "state": "starting",
        "pid": os.getpid(),
        "target_hours": args.train_hours,
        "cumulative_train_sec": prev_status.get("cumulative_train_sec", 0.0),
        "step": prev_status.get("step", 0),
        "phase": "starting",
        "updated_at": datetime.now().isoformat(),
        "out_dir": str(out_dir),
    })
    atomic_write_json(status_path, status_state)

    device = "cuda"
    data_dir = Path(args.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    train_shards = [Path(s["path"]) for s in manifest["train"]["shards"]]
    anneal_shards = [Path(s["path"]) for s in manifest["anneal"]["shards"]]
    print(
        f"[data] Train shards: {len(train_shards)} ({manifest['train']['total_pixels']/1e9:.2f}B pix) | "
        f"Anneal shards: {len(anneal_shards)} ({manifest['anneal']['total_pixels']/1e9:.2f}B pix)",
        flush=True,
    )

    val_en = load_val_chunks(data_dir / "val_en_docs.jsonl", max_bytes=1_500_000, chunk_max_bytes=min(args.seq_len * 3, 2304))
    val_ja = load_val_chunks(data_dir / "val_ja_docs.jsonl", max_bytes=1_500_000, chunk_max_bytes=min(args.seq_len * 3, 2304))

    cfg = PixelV2Config(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        num_key_value_heads=args.num_kv_heads,
        intermediate_size=args.intermediate_size,
        max_position_embeddings=args.max_pos,
        mlp_type=args.mlp_type,
        input_mode=args.input_mode,
        head_mode=args.head_mode,
        d_local=args.d_local,
        n_enc_layers=args.n_enc_layers,
        n_local_layers=args.n_local_layers,
        n_local_heads=args.n_local_heads,
        use_engram=args.use_engram,
        engram_buckets=args.engram_buckets,
        engram_hash_dim=args.engram_hash_dim,
        engram_layer=args.engram_layer,
        byte_emb_dim=args.byte_emb_dim,
        conv_kernel=6,
    )
    torch.manual_seed(42)
    np.random.seed(42)
    model = PixelV2ForCausalLM(cfg).to(device)
    pstats = count_params(model)
    print(f"[model] Flagship params: {pstats}", flush=True)

    # Load saved FP32 weights BEFORE applying FP8 wrappers so state_dict keys match 100%!
    resume_payload = None
    if args.resume and resume_path.exists():
        print(f"[resume] Loading checkpoint from {resume_path} ...", flush=True)
        resume_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_payload["model"], strict=True)
        print(f"[resume] Restored model weights (step={resume_payload['extra']['step']})", flush=True)

    if args.use_fp8:
        apply_fp8_backbone(model, fp8_local=getattr(args, "fp8_local", False))
        print(f"[model] Enabled torchao FP8 tensorwise (fp8_local={getattr(args, 'fp8_local', False)})", flush=True)

    opt_m, opt_a = build_muon_adamw_optimizers(
        model,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        emb_lr=args.emb_lr,
        weight_decay=args.weight_decay,
    )
    if resume_payload is not None:
        if opt_m is not None and resume_payload.get("opt_m") is not None:
            opt_m.load_state_dict(resume_payload["opt_m"])
        opt_a.load_state_dict(resume_payload["opt_a"])
        print("[resume] Restored Muon + AdamW optimizer states", flush=True)

    opts = []
    if opt_m is not None:
        opts.append((opt_m, [pg["lr"] for pg in opt_m.param_groups]))
    opts.append((opt_a, [pg["lr"] for pg in opt_a.param_groups]))

    train_stream = HDDPrefetchRGBStream(train_shards, seq_len=args.seq_len, seed=42)
    anneal_stream = HDDPrefetchRGBStream(anneal_shards, seq_len=args.seq_len, seed=999)

    cumulative_sec = 0.0
    step = 0
    total_pixels = 0
    best_avg_bpb = 999.0
    last_val_en = None
    last_val_ja = None
    last_val_avg = None
    last_sample_en = ""
    last_sample_ja = ""
    next_eval_cum = min(300.0, args.eval_interval_sec)  # first live eval after 5 min, then every eval_interval_sec
    next_milestone_cum = args.milestone_interval_sec
    in_anneal = False

    if resume_payload is not None:
        ex = resume_payload["extra"]
        cumulative_sec = float(ex["cumulative_train_sec"])
        step = int(ex["step"])
        total_pixels = int(ex["total_pixels"])
        best_avg_bpb = float(ex.get("best_avg_bpb", 999.0))
        last_val_en = ex.get("val_en_bpb")
        last_val_ja = ex.get("val_ja_bpb")
        last_val_avg = ex.get("val_avg_bpb")
        last_sample_en = ex.get("sample_en", "")
        last_sample_ja = ex.get("sample_ja", "")
        next_eval_cum = cumulative_sec + args.eval_interval_sec
        next_milestone_cum = float(ex.get("next_milestone_cum", ((int(cumulative_sec // args.milestone_interval_sec) + 1) * args.milestone_interval_sec)))
        train_stream.load_state_dict(resume_payload["train_stream"])
        anneal_stream.load_state_dict(resume_payload["anneal_stream"])
        del resume_payload
        gc.collect()
        print(
            f"[resume] Ready to continue from step={step:,}, elapsed={cumulative_sec/3600:.2f}h/{args.train_hours:.1f}h, "
            f"seen={total_pixels/1e9:.3f}B pix, best_bpb={best_avg_bpb:.4f}",
            flush=True,
        )
    else:
        atomic_write_json(
            cfg_json_path,
            {"args": vars(args), "params": pstats, "started_at": datetime.now().isoformat()},
        )

    status_state["state"] = "compiling"
    status_state["cumulative_train_sec"] = round(cumulative_sec, 1)
    status_state["step"] = step
    status_state["updated_at"] = datetime.now().isoformat()
    atomic_write_json(status_path, status_state)

    compiled = torch.compile(model)
    compiled.train()
    t_warm = time.perf_counter()
    for o, _ in opts:
        o.zero_grad(set_to_none=True)
    x0 = train_stream.next_batch(args.micro_bs, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l0 = compiled(pixel_values=x0, labels=x0).loss
    l0.backward()
    for o, _ in opts:
        o.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(f"[compile] Warmup done in {time.perf_counter()-t_warm:.1f}s (probe loss={l0.item():.4f})", flush=True)
    torch.cuda.reset_peak_memory_stats()

    step_pixels = args.micro_bs * args.grad_accum * args.seq_len
    budget_sec = args.train_hours * 3600.0
    smooth_loss = None
    ema_dt = None
    last_status_write = 0.0

    def log_event(obj: dict):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def build_extra() -> dict:
        return {
            "step": step,
            "cumulative_train_sec": round(cumulative_sec, 2),
            "total_pixels": total_pixels,
            "total_bytes": total_pixels * 3,
            "best_avg_bpb": best_avg_bpb,
            "val_en_bpb": last_val_en,
            "val_ja_bpb": last_val_ja,
            "val_avg_bpb": last_val_avg,
            "sample_en": last_sample_en,
            "sample_ja": last_sample_ja,
            "next_milestone_cum": next_milestone_cum,
            "train_epoch": train_stream.epoch,
            "params": pstats,
        }

    def update_status(state_str: str, **kw):
        nonlocal last_status_write
        now_t = time.perf_counter()
        if state_str == "running" and (now_t - last_status_write) < 3.0:
            return
        last_status_write = now_t
        pix_s = step_pixels / max(1e-6, ema_dt) if ema_dt else 0.0
        tflops = (6.0 * pstats["non_emb"] * step_pixels) / max(1e-6, ema_dt) / 1e12 if ema_dt else 0.0
        payload = {
            "state": state_str,
            "pid": os.getpid() if state_str not in ("paused", "completed") else None,
            "target_hours": args.train_hours,
            "cumulative_train_sec": round(cumulative_sec, 1),
            "step": step,
            "phase": "anneal" if in_anneal else ("warmup" if cumulative_sec / budget_sec < 0.015 else "stable"),
            "lr_mult": round(wsd_schedule(min(1.0, cumulative_sec / budget_sec), decay_start=args.decay_start), 4),
            "smooth_loss": round(smooth_loss, 4) if smooth_loss is not None else None,
            "val_en_bpb": round(last_val_en, 4) if last_val_en is not None else None,
            "val_ja_bpb": round(last_val_ja, 4) if last_val_ja is not None else None,
            "val_avg_bpb": round(last_val_avg, 4) if last_val_avg is not None else None,
            "best_avg_bpb": round(best_avg_bpb, 4) if best_avg_bpb < 900 else None,
            "pix_per_sec": round(pix_s, 0),
            "kb_per_sec": round(pix_s * 3 / 1e3, 1),
            "tflops": round(tflops, 2),
            "total_pixels": total_pixels,
            "total_bytes_gb": round(total_pixels * 3 / 1e9, 3),
            "train_epoch": train_stream.epoch,
            "sample_en": last_sample_en[:240],
            "sample_ja": last_sample_ja[:240],
            "resume_ckpt_exists": resume_path.exists(),
            "out_dir": str(out_dir),
            "updated_at": datetime.now().isoformat(),
            **kw,
        }
        atomic_write_json(status_path, payload, ignore_errors=(state_str == "running"))

    update_status("running")
    stop_reason = "completed"

    try:
        while cumulative_sec < budget_sec:
            cmd = read_control_command(ctrl_path)
            if cmd == "pause":
                print(f"\n[CONTROL] Pause requested by user at step={step:,} ({cumulative_sec/3600:.2f}h). Saving full state & releasing GPU...", flush=True)
                update_status("pausing")
                save_resume_state(resume_path, model, opt_m, opt_a, train_stream, anneal_stream, build_extra())
                save_hf_checkpoint(model, out_dir / "checkpoint_latest", build_extra())
                update_status("paused", last_ckpt_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                print("[CONTROL] Checkpoint saved cleanly. Exiting process to free 100% of GPU VRAM.", flush=True)
                return
            elif cmd == "save_now":
                print(f"\n[CONTROL] Manual checkpoint save requested at step={step:,}...", flush=True)
                save_resume_state(resume_path, model, opt_m, opt_a, train_stream, anneal_stream, build_extra())
                save_hf_checkpoint(model, out_dir / "checkpoint_latest", build_extra())
                atomic_write_json(ctrl_path, {"command": "run", "updated_at": datetime.now().isoformat()})
                update_status("running", last_ckpt_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                print("[CONTROL] Saved! Continuing training.", flush=True)
            elif cmd == "stop_and_eval":
                print(f"\n[CONTROL] Early finish requested at step={step:,} ({cumulative_sec/3600:.2f}h). Proceeding to final export...", flush=True)
                stop_reason = "user_early_finish"
                break

            frac = min(1.0, cumulative_sec / budget_sec)
            if frac >= args.decay_start and not in_anneal:
                in_anneal = True
                print(f"\n[PHASE] >>> Entering WSD Cosine Decay + High-Quality Annealing at {cumulative_sec/3600:.2f}h (step={step:,}) <<<\n", flush=True)
            lr_mult = wsd_schedule(frac, warmup_frac=0.015, decay_start=args.decay_start, min_mult=0.02)
            set_opt_lrs(opts, lr_mult)

            stream = anneal_stream if in_anneal else train_stream
            t0 = time.perf_counter()
            for o, _ in opts:
                o.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(args.grad_accum):
                x = stream.next_batch(args.micro_bs, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = compiled(pixel_values=x, labels=x).loss / args.grad_accum
                loss.backward()
                step_loss += loss.item()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            for o, _ in opts:
                o.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            step += 1
            cumulative_sec += dt
            total_pixels += step_pixels
            smooth_loss = step_loss if smooth_loss is None else 0.96 * smooth_loss + 0.04 * step_loss
            ema_dt = dt if ema_dt is None else 0.9 * ema_dt + 0.1 * dt
            update_status("running")

            if step % 25 == 0 or step == 1:
                pix_s = step_pixels / max(1e-6, ema_dt)
                tflops = (6.0 * pstats["non_emb"] * step_pixels) / max(1e-6, ema_dt) / 1e12
                print(
                    f"[{datetime.now().strftime('%H:%M:%S')}] step={step:6d} | t={cumulative_sec/3600:5.2f}h/{args.train_hours:.1f}h "
                    f"({'ANN' if in_anneal else 'STB'}) | lr_m={lr_mult:.3f} | loss={step_loss:.4f} (ema {smooth_loss:.4f}) | "
                    f"gn={grad_norm:.2f} | {pix_s:6.0f} pix/s ({pix_s*3/1e3:5.1f} KB/s, {tflops:4.1f} TF) | "
                    f"seen={total_pixels/1e9:.3f}B pix ({total_pixels*3/1e9:.2f} GB)",
                    flush=True,
                )
                log_event({
                    "type": "train",
                    "ts": datetime.now().isoformat(),
                    "step": step,
                    "elapsed_sec": round(cumulative_sec, 1),
                    "phase": "anneal" if in_anneal else "stable",
                    "lr_mult": round(lr_mult, 4),
                    "loss": round(step_loss, 5),
                    "smooth_loss": round(smooth_loss, 5),
                    "grad_norm": round(grad_norm, 3),
                    "pix_per_sec": round(pix_s, 1),
                    "tflops": round(tflops, 2),
                    "total_pixels": total_pixels,
                    "train_epoch": train_stream.epoch,
                })

            if cumulative_sec >= next_eval_cum:
                en_bpb = eval_bpb_pixel(model, val_en, device, batch_size=max(4, args.micro_bs))
                ja_bpb = eval_bpb_pixel(model, val_ja, device, batch_size=max(4, args.micro_bs))
                avg_bpb = 0.5 * (en_bpb + ja_bpb)
                last_val_en, last_val_ja, last_val_avg = en_bpb, ja_bpb, avg_bpb
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                last_sample_en = model.generate_text("The history of science shows that ", max_new_pixels=48, temperature=0.72, top_k=40)
                last_sample_ja = model.generate_text("日本の科学技術の発展において、", max_new_pixels=48, temperature=0.72, top_k=40)
                model.train()
                torch.cuda.empty_cache()
                print(
                    f"\n[EVAL step={step:,} t={cumulative_sec/3600:.2f}h] EN={en_bpb:.4f} BPB | JA={ja_bpb:.4f} BPB | "
                    f"AVG={avg_bpb:.4f} BPB | peak VRAM={peak_gb:.2f} GB\n"
                    f"  EN: {last_sample_en[:180]!r}\n"
                    f"  JA: {last_sample_ja[:180]!r}\n",
                    flush=True,
                )
                ev = {
                    "type": "eval",
                    "ts": datetime.now().isoformat(),
                    "step": step,
                    "elapsed_sec": round(cumulative_sec, 1),
                    "total_pixels": total_pixels,
                    "total_bytes": total_pixels * 3,
                    "val_en_bpb": round(en_bpb, 5),
                    "val_ja_bpb": round(ja_bpb, 5),
                    "val_avg_bpb": round(avg_bpb, 5),
                    "peak_vram_gb": round(peak_gb, 3),
                    "sample_en": last_sample_en,
                    "sample_ja": last_sample_ja,
                }
                log_event(ev)
                save_resume_state(resume_path, model, opt_m, opt_a, train_stream, anneal_stream, build_extra())
                save_hf_checkpoint(model, out_dir / "checkpoint_latest", ev)
                if avg_bpb < best_avg_bpb:
                    best_avg_bpb = avg_bpb
                    save_hf_checkpoint(model, out_dir / "checkpoint_best", ev)
                    print(f"[ckpt] New best AVG BPB = {best_avg_bpb:.4f} -> saved checkpoint_best", flush=True)
                if cumulative_sec >= next_milestone_cum:
                    h_tag = int(round(cumulative_sec / 3600.0))
                    save_hf_checkpoint(model, out_dir / f"milestone_{h_tag:02d}h", ev)
                    print(f"[ckpt] Saved milestone_{h_tag:02d}h", flush=True)
                    next_milestone_cum += args.milestone_interval_sec
                update_status("running", last_ckpt_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                next_eval_cum = cumulative_sec + args.eval_interval_sec

    except KeyboardInterrupt:
        print(f"\n[SIGINT] Caught Ctrl+C at step={step:,}. Saving atomic resume checkpoint before exiting...", flush=True)
        update_status("pausing")
        save_resume_state(resume_path, model, opt_m, opt_a, train_stream, anneal_stream, build_extra())
        save_hf_checkpoint(model, out_dir / "checkpoint_latest", build_extra())
        update_status("paused", last_ckpt_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        return

    # Final evaluation & export
    en_bpb = eval_bpb_pixel(model, val_en, device, batch_size=max(4, args.micro_bs))
    ja_bpb = eval_bpb_pixel(model, val_ja, device, batch_size=max(4, args.micro_bs))
    avg_bpb = 0.5 * (en_bpb + ja_bpb)
    last_val_en, last_val_ja, last_val_avg = en_bpb, ja_bpb, avg_bpb
    utf8_eval = measure_utf8_validity_pixel(model, device, n_prompts=20, max_new_pixels=48)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    final_meta = {
        "type": "final",
        "stop_reason": stop_reason,
        "ts": datetime.now().isoformat(),
        "step": step,
        "elapsed_sec": round(cumulative_sec, 1),
        "elapsed_hours": round(cumulative_sec / 3600.0, 3),
        "total_pixels": total_pixels,
        "total_bytes": total_pixels * 3,
        "avg_pix_per_sec": round(total_pixels / max(1e-6, cumulative_sec), 1),
        "val_en_bpb": round(en_bpb, 5),
        "val_ja_bpb": round(ja_bpb, 5),
        "val_avg_bpb": round(avg_bpb, 5),
        "best_avg_bpb": round(min(best_avg_bpb, avg_bpb), 5),
        "peak_vram_gb": round(peak_gb, 3),
        "utf8_eval": utf8_eval,
        "params": pstats,
        "train_epochs_completed": train_stream.epoch,
    }
    log_event(final_meta)
    save_resume_state(resume_path, model, opt_m, opt_a, train_stream, anneal_stream, build_extra())
    save_hf_checkpoint(model, out_dir / "checkpoint_final", final_meta)
    if avg_bpb <= best_avg_bpb:
        save_hf_checkpoint(model, out_dir / "checkpoint_best", final_meta)
    atomic_write_json(out_dir / "final_summary.json", final_meta)
    update_status("completed", last_ckpt_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print(
        f"\n{'='*72}\n[DONE] Flagship Pixel Training Complete ({stop_reason})!\n"
        f"  Active GPU Time: {cumulative_sec/3600:.2f}h | Steps: {step:,} | Seen: {total_pixels/1e9:.3f}B pix ({total_pixels*3/1e9:.2f} GB)\n"
        f"  Final EN BPB: {en_bpb:.4f} | Final JA BPB: {ja_bpb:.4f} | Final AVG BPB: {avg_bpb:.4f}\n"
        f"{'='*72}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        print(f"\n[FATAL ERROR]\n{tb}", flush=True)
        try:
            out_arg = os.environ.get("PIXEL_RUN_DIR", "./runs/flagship_72h")
            if "--out_dir" in sys.argv:
                idx = sys.argv.index("--out_dir")
                if idx + 1 < len(sys.argv):
                    out_arg = sys.argv[idx + 1]
            st_p = Path(out_arg) / "status.json"
            if st_p.exists():
                st = json.loads(st_p.read_text(encoding="utf-8"))
                st["state"] = "error"
                st["pid"] = None
                st["error"] = str(exc)
                atomic_write_json(st_p, st)
        except Exception:
            pass
        raise
