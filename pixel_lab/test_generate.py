"""Interactive / CLI text generation test for any saved Pixel-V2/V3 checkpoint (tokenizer-free!)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pixel_lab  # noqa: F401

import torch
from safetensors.torch import load_file

from pixel_lab.models import PixelV2Config, PixelV2ForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("PIXEL_CKPT_DIR", "./runs/flagship_72h/checkpoint_best"))
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--max_new_pixels", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=0.72)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.92)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    cfg = PixelV2Config.from_pretrained(ckpt)
    model = PixelV2ForCausalLM(cfg)
    model.load_state_dict(load_file(str(ckpt / "model.safetensors")), strict=True)
    model.to(args.device).eval()
    print(f"Loaded Pixel model ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params) on {args.device}")

    if args.prompt is not None:
        print(model.generate_text(args.prompt, args.max_new_pixels, args.temperature, args.top_k, args.top_p))
        return

    print("Interactive mode (Ctrl+C or empty line to quit):")
    while True:
        try:
            pr = input("\nPrompt> ")
        except (EOFError, KeyboardInterrupt):
            break
        if not pr.strip():
            break
        out = model.generate_text(pr, args.max_new_pixels, args.temperature, args.top_k, args.top_p)
        print("\n--- Output ---\n" + out)


if __name__ == "__main__":
    main()
