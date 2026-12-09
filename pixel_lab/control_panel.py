"""Pixel LLM 72-Hour Training Control Panel (Native Windows Tkinter GUI).

Gives the user one-click Pause (saves full checkpoint + frees 100% GPU VRAM) and Resume
(continues from exact step, optimizer state, cumulative time, and data cursor) anytime,
plus live GPU/Disk/BPB monitoring and log viewer.
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

_THIS_DIR = Path(__file__).resolve().parent
RUN_DIR = Path(os.environ.get("PIXEL_RUN_DIR", "./runs/flagship_72h"))
TRAIN_SCRIPT = _THIS_DIR / "train_flagship.py"
EVAL_SCRIPT = _THIS_DIR / "evaluate.py"
PYTHON_EXE = Path(sys.executable)
# Always spawn train_flagship.py with console python.exe + CREATE_NO_WINDOW (NOT pythonw.exe!),
# so Windows gives the whole process tree a hidden headless console and child ptxas/cl processes
# NEVER pop up visible black CLI windows.
_console_py = PYTHON_EXE.with_name("python.exe")
TRAIN_PYTHON_EXE = _console_py if _console_py.exists() else PYTHON_EXE
NO_CONSOLE_DIR = _THIS_DIR / "_no_console"


def is_pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    except Exception:
        return False


def get_gpu_stats() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            creationflags=0x08000000,
            timeout=2,
            text=True,
        ).strip()
        u, mu, mt, temp, pwr = [x.strip() for x in out.split(",")]
        return f"GPU {u}% | VRAM {mu}/{mt} MiB | {temp}°C | {pwr}W"
    except Exception:
        return "GPU: 取得中..."


def get_disk_stats() -> str:
    parts = []
    targets = [str(RUN_DIR.resolve().anchor or ".")]
    if os.name == "nt" and "C:\\" not in targets:
        targets.insert(0, "C:\\")
    for drv in targets:
        try:
            u = shutil.disk_usage(drv)
            parts.append(f"{drv.rstrip('/\\')}: 空き {u.free/1e9:.1f} GB")
        except Exception:
            pass
    return "  |  ".join(parts)


class PixelControlPanel:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Pixel LLM 72h 学習コントロールパネル（一時停止 / 再開）")
        self.root.geometry("760x640")
        self.root.configure(bg="#141820")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TProgressbar", troughcolor="#222836", background="#3b82f6", thickness=18)

        # Header
        hdr = tk.Frame(root, bg="#141820")
        hdr.pack(fill="x", padx=18, pady=(14, 6))
        tk.Label(
            hdr, text="Pixel LLM 本番学習 コントロールパネル", font=("Yu Gothic UI", 16, "bold"),
            fg="#f8fafc", bg="#141820"
        ).pack(side="left")
        self.badge = tk.Label(
            hdr, text="待機中", font=("Yu Gothic UI", 11, "bold"),
            fg="#ffffff", bg="#475569", padx=12, pady=4
        )
        self.badge.pack(side="right")

        # Main Toggle Button Card
        btn_frame = tk.Frame(root, bg="#1d2432", bd=0, highlightthickness=1, highlightbackground="#2e3748")
        btn_frame.pack(fill="x", padx=18, pady=8)

        self.main_btn = tk.Button(
            btn_frame,
            text="⏸ 一時停止してGPUを解放 (Pause)",
            font=("Yu Gothic UI", 14, "bold"),
            bg="#dc2626", fg="#ffffff", activebackground="#b91c1c", activeforeground="#ffffff",
            relief="flat", cursor="hand2", height=2,
            command=self.on_toggle_pause_resume,
        )
        self.main_btn.pack(fill="x", padx=14, pady=(14, 8))

        sub_btns = tk.Frame(btn_frame, bg="#1d2432")
        sub_btns.pack(fill="x", padx=14, pady=(0, 12))

        self.save_btn = tk.Button(
            sub_btns, text="💾 今すぐ保存", font=("Yu Gothic UI", 10, "bold"),
            bg="#334155", fg="#e2e8f0", relief="flat", cursor="hand2", padx=12, pady=6,
            command=self.on_save_now,
        )
        self.save_btn.pack(side="left", padx=(0, 8))

        self.folder_btn = tk.Button(
            sub_btns, text="📁 出力フォルダを開く", font=("Yu Gothic UI", 10),
            bg="#334155", fg="#e2e8f0", relief="flat", cursor="hand2", padx=12, pady=6,
            command=self.on_open_folder,
        )
        self.folder_btn.pack(side="left", padx=(0, 8))

        self.finish_btn = tk.Button(
            sub_btns, text="🏁 ここで学習終了＆最終保存", font=("Yu Gothic UI", 10),
            bg="#7c2d12", fg="#fed7aa", relief="flat", cursor="hand2", padx=12, pady=6,
            command=self.on_early_finish,
        )
        self.finish_btn.pack(side="right")

        # Progress Card
        prog_card = tk.Frame(root, bg="#1d2432", highlightthickness=1, highlightbackground="#2e3748")
        prog_card.pack(fill="x", padx=18, pady=6)

        self.prog_lbl = tk.Label(
            prog_card, text="進捗: 0.00h / 72.0h (0.0%)  |  Step: 0  |  Phase: -",
            font=("Yu Gothic UI", 11, "bold"), fg="#e2e8f0", bg="#1d2432", anchor="w"
        )
        self.prog_lbl.pack(fill="x", padx=14, pady=(10, 4))

        self.pbar = ttk.Progressbar(prog_card, orient="horizontal", mode="determinate", maximum=100.0)
        self.pbar.pack(fill="x", padx=14, pady=(0, 8))

        self.metrics_lbl = tk.Label(
            prog_card,
            text="Loss: -  |  EN BPB: -  |  JA BPB: -  |  Best AVG: -  |  速度: - KB/s (- TFLOPS)",
            font=("Consolas", 10), fg="#93c5fd", bg="#1d2432", anchor="w"
        )
        self.metrics_lbl.pack(fill="x", padx=14, pady=(0, 4))

        self.hw_lbl = tk.Label(
            prog_card,
            text="GPU: -   |   Disk: -",
            font=("Consolas", 9), fg="#94a3b8", bg="#1d2432", anchor="w"
        )
        self.hw_lbl.pack(fill="x", padx=14, pady=(0, 10))

        # Live Sample / Log Box
        log_frame = tk.Frame(root, bg="#1d2432", highlightthickness=1, highlightbackground="#2e3748")
        log_frame.pack(fill="both", expand=True, padx=18, pady=(6, 14))
        tk.Label(
            log_frame, text="リアルタイム学習ログ & 最新生成サンプル",
            font=("Yu Gothic UI", 10, "bold"), fg="#cbd5e1", bg="#1d2432", anchor="w"
        ).pack(fill="x", padx=12, pady=(8, 4))

        self.log_text = tk.Text(
            log_frame, bg="#0f172a", fg="#e2e8f0", font=("Consolas", 9),
            relief="flat", wrap="word", state="disabled"
        )
        self.log_text.pack(fill="both", expand=True, padx=12, pady=(0, 10))

        self.current_running = False
        self.launch_proc: subprocess.Popen | None = None
        self.launch_until: float = 0.0
        self.refresh()

    def write_cmd(self, cmd: str):
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        p = RUN_DIR / "control.json"
        tmp = RUN_DIR / "control.json.tmp"
        tmp.write_text(json.dumps({"command": cmd, "updated_at": datetime.now().isoformat()}, indent=2), encoding="utf-8")
        os.replace(tmp, p)

    def read_status(self) -> dict:
        p = RUN_DIR / "status.json"
        if not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def on_toggle_pause_resume(self):
        st = self.read_status()
        alive = is_pid_alive(st.get("pid")) or is_pid_alive(st.get("launch_pid"))
        if self.launch_proc is not None and self.launch_proc.poll() is None:
            alive = True
        if alive:
            if not is_pid_alive(st.get("pid")):
                return  # Still launching (before trainer wrote its own PID); ignore duplicate clicks
            self.write_cmd("pause")
            self.badge.config(text="一時停止中（保存処理中...）", bg="#d97706")
            self.main_btn.config(state="disabled", text="⏳ チェックポイント保存 & GPU解放中...")
        else:
            if not (RUN_DIR / "checkpoint_resume.pt").exists() and not (RUN_DIR / "run_config.json").exists():
                messagebox.showwarning("未開始", "まだ本番学習のチェックポイントが作成されていません。\n準備完了後に自動で開始されます。")
                return
            self.write_cmd("run")
            with open(RUN_DIR / "stdout.log", "a", encoding="utf-8") as log_f:
                log_f.write(f"\n=== RESUMED VIA CONTROL PANEL AT {datetime.now().isoformat()} ===\n")
            env = os.environ.copy()
            env.setdefault("HF_HOME", str(RUN_DIR.parent / "hf_cache"))
            env.setdefault("HF_DATASETS_CACHE", str(RUN_DIR.parent / "hf_cache" / "datasets"))
            env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(RUN_DIR.parent / "inductor_cache"))
            env.setdefault("TRITON_CACHE_DIR", str(RUN_DIR.parent / "triton_cache"))
            env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
            # PIXEL_INTERNAL_LOG=1 handles UTF-8 logging via _Tee inside train_flagship.py (avoid double-opening stdout.log!)
            env["PIXEL_INTERNAL_LOG"] = "1"
            cur_pp = env.get("PYTHONPATH", "")
            nc_str = str(NO_CONSOLE_DIR)
            if nc_str not in cur_pp.split(os.pathsep):
                env["PYTHONPATH"] = f"{nc_str}{os.pathsep}{cur_pp}" if cur_pp else nc_str
            proc = subprocess.Popen(
                [str(TRAIN_PYTHON_EXE), "-u", str(TRAIN_SCRIPT), "--out_dir", str(RUN_DIR), "--resume"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                creationflags=0x08000000 | 0x00000200,  # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
            )
            self.launch_proc = proc
            self.launch_until = time.time() + 180.0
            # Immediately record launch_pid while preserving previous progress so refresh() never resets UI or double-launches
            st["state"] = "starting"
            st["launch_pid"] = proc.pid
            st["updated_at"] = datetime.now().isoformat()
            try:
                tmp = RUN_DIR / "status.json.tmp"
                tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, RUN_DIR / "status.json")
            except Exception:
                pass
            self.badge.config(text="再開中 (モデル読込・コンパイル中...)", bg="#2563eb")
            self.main_btn.config(state="disabled", text="⏳ モデル復元・コンパイル中 (約1〜3分かかります)...")

    def on_save_now(self):
        st = self.read_status()
        if is_pid_alive(st.get("pid")):
            self.write_cmd("save_now")
            messagebox.showinfo("保存指示", "現在のステップ完了時にチェックポイントを保存します。")
        else:
            messagebox.showinfo("情報", "現在学習は停止中です（最新のチェックポイントはすでに保存済みです）。")

    def on_early_finish(self):
        st = self.read_status()
        if not is_pid_alive(st.get("pid")):
            messagebox.showinfo("情報", "現在学習プロセスは稼働していません。")
            return
        if messagebox.askyesno("確認", "ここで学習を終了し、最終チェックポイントを書き出しますか？"):
            self.write_cmd("stop_and_eval")

    def on_open_folder(self):
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        os.startfile(str(RUN_DIR))

    def refresh(self):
        st = self.read_status()
        pid = st.get("pid")
        alive = is_pid_alive(pid)
        launching = False
        if not alive:
            if self.launch_proc is not None and self.launch_proc.poll() is None and time.time() < self.launch_until:
                launching = True
            elif st.get("state") == "starting" and is_pid_alive(st.get("launch_pid")):
                launching = True
        else:
            self.launch_proc = None
        state = st.get("state", "not_started")

        if alive:
            if state == "pausing":
                self.badge.config(text="保存＆GPU解放中...", bg="#d97706")
                self.main_btn.config(state="disabled", text="⏳ 保存＆GPU解放中...", bg="#92400e")
            elif state in ("starting", "compiling"):
                self.badge.config(text="起動 / コンパイル中 (約1〜3分)", bg="#2563eb")
                self.main_btn.config(state="normal", text="⏸ 一時停止を予約 (Pause)", bg="#dc2626")
            else:
                self.badge.config(text="● 学習稼働中 (GPU使用中)", bg="#16a34a")
                self.main_btn.config(state="normal", text="⏸ 一時停止してGPUを解放 (Pause)", bg="#dc2626", activebackground="#b91c1c")
        elif launching:
            self.badge.config(text="再開中 (Python / モデル起動中...)", bg="#2563eb")
            self.main_btn.config(state="disabled", text="⏳ モデル復元・コンパイル中 (約1〜3分かかります)...", bg="#1e40af")
        else:
            if state == "completed":
                self.badge.config(text="✔ 学習完了", bg="#0284c7")
                self.main_btn.config(state="disabled", text="✔ 72時間学習が完了しました", bg="#334155")
            elif (RUN_DIR / "checkpoint_resume.pt").exists() or state == "paused":
                self.badge.config(text="⏸ 一時停止中（GPU完全解放済）", bg="#64748b")
                self.main_btn.config(state="normal", text="▶ 学習を再開する (Resume)", bg="#16a34a", activebackground="#15803d")
            else:
                self.badge.config(text="準備中 / 未開始", bg="#475569")
                self.main_btn.config(state="normal", text="▶ 学習を再開する (Resume)", bg="#2563eb")

        cum_h = float(st.get("cumulative_train_sec", 0.0)) / 3600.0
        tgt_h = float(st.get("target_hours", 72.0))
        pct = min(100.0, (cum_h / max(1e-6, tgt_h)) * 100.0)
        rem_h = max(0.0, tgt_h - cum_h)
        self.pbar["value"] = pct
        self.prog_lbl.config(
            text=f"進捗: {cum_h:.2f}h / {tgt_h:.1f}h ({pct:.1f}%・残 {rem_h:.1f}h)  |  "
                 f"Step: {st.get('step', 0):,}  |  Phase: {st.get('phase', '-')}  |  "
                 f"読込済: {st.get('total_bytes_gb', 0.0):.2f} GB"
        )
        self.metrics_lbl.config(
            text=f"Loss: {st.get('smooth_loss', '-')} | EN BPB: {st.get('val_en_bpb', '-')} | "
                 f"JA BPB: {st.get('val_ja_bpb', '-')} | Best: {st.get('best_avg_bpb', '-')} | "
                 f"{st.get('kb_per_sec', '-')} KB/s ({st.get('tflops', '-')} TF)"
        )
        self.hw_lbl.config(text=f"{get_gpu_stats()}   |   {get_disk_stats()}")

        # Show latest log tail (seek last 16KB only, avoiding full-file read every 2s!) + samples
        lines = []
        stdout_log = RUN_DIR / "stdout.log"
        if stdout_log.exists():
            try:
                with open(stdout_log, "rb") as f:
                    size = f.seek(0, 2)
                    f.seek(max(0, size - 16384))
                    raw_b = f.read()
                enc = "utf-16" if raw_b.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8"
                raw_lines = raw_b.decode(enc, errors="replace").splitlines()
                lines.extend(raw_lines[-18:])
            except Exception:
                pass
        if st.get("sample_en") or st.get("sample_ja"):
            lines.append("\n--- 最新生成サンプル ---")
            if st.get("sample_en"):
                lines.append(f"[EN] {st['sample_en']}")
            if st.get("sample_ja"):
                lines.append(f"[JA] {st['sample_ja']}")
        if st.get("last_ckpt_time"):
            lines.append(f"\n最終チェックポイント保存: {st['last_ckpt_time']}")

        self.log_text.config(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.insert("end", "\n".join(lines) if lines else "本番学習の開始を待機しています...")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

        self.root.after(2000, self.refresh)


def main():
    root = tk.Tk()
    PixelControlPanel(root)
    root.mainloop()


if __name__ == "__main__":
    main()
