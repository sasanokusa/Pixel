# Pixel 参考程度文献

**Tokenizer-free RGB pixel-color language-model research framework.**

Pixel packs UTF-8 bytes into RGB triplets and trains a causal neural network directly on `pixel_values` tensors. No learned BPE/WordPiece vocabulary is used.

## Install
```bash
pip install -e .
```

## Train
```bash
pip install -e ".[train]"
python examples/train.py --text data.txt --output_dir ./pixel-checkpoint
```

## Generate
```bash
python examples/generate.py --model ./pixel-checkpoint --prompt "Hello"
```

## Hugging Face compatibility
`PixelConfig` and `PixelForCausalLM` implement the Transformers configuration/model interfaces, including `save_pretrained()` and `from_pretrained()`. Inputs are `pixel_values` with shape `[batch, sequence, 3]`; a tokenizer and `input_ids` are intentionally not required. Use `pixel.register_auto_classes()` to register Auto classes in the active Python process.

## Comparing RGB, byte, and BPE training

[Read the paper (PDF)](paper/pixel.pdf) · [LaTeX source](paper/pixel.tex)

How does predicting an RGB triplet compare with conventional next-token training? We trained three causal Transformers from scratch on the same 448 sentences and evaluated them on the same 64 held-out combinations. The lines show three-seed means (7, 17, 27). Shading spans the smallest and largest result at each step.

![Held-out bits per byte and exact six-byte completion for RGB, next-byte, and BPE Transformers](experiments/training_comparison.png)

| Prediction unit | Parameters | Input units per sentence | Final bits per byte ↓ | Final exact suffix ↑ |
| --- | ---: | ---: | ---: | ---: |
| RGB triplet (three parallel byte heads) | 118,272 | 16 | 0.752 | 21.4% |
| Next UTF-8 byte | 118,132 | 48 | 0.222 | 100.0% |
| Next BPE token | 118,261 | 23 | 0.210 | 100.0% |

At step 300, both next-token models generated the suffix correctly on all 64 sentences for every seed. RGB matched 15, 19, and 7 suffixes across the three seeds.

Each seed uses identical batches of 32 sentences for all three models across 300 AdamW updates (learning rate 0.002). Each model has two layers, four attention heads, and width 64. We adjusted the feed-forward widths to match parameter counts within 0.12%. Sequence lengths differ, so each update can require a different amount of compute. This paired run uses its own minibatch generator, independent of model initialization.

The loss sums the negative log probabilities of the reference encoding after the first three bytes and divides by the same 45 target bytes, in bits. BPE learns its 323-token vocabulary on the training split. It can encode a familiar object name in a single token. For exact suffix accuracy, all models see the same 42-byte prefix and generate the following six bytes greedily. The result measures generalization to new combinations within this one English sentence template.

To regenerate the comparison on CPU, run the following command from the repository root.

```bash
pip install -e . matplotlib
python -m experiments.compare_training
```

[Per-seed measurements at every checkpoint](experiments/training_comparison.json)

## Transformer experiment

Can a small Pixel Transformer predict the next RGB triplet on unseen combinations of familiar words? We trained the repository's `PixelForCausalLM` from scratch on 448 synthetic sentences and reserved 64 distinct sentences for evaluation. All sentences use the same template, for example `the blue wolf saw a coin. the wolf hid the coin.` Each sentence occupies exactly 16 RGB pixels.

![Training and held-out bits per byte decline over 300 steps; exact suffix matches fluctuate late in training](experiments/heldout_transformer.png)

| Model | Held-out bits per predicted byte ↓ | Exact six-byte suffixes ↑ |
| --- | ---: | ---: |
| Untrained Pixel | 8.036 | 0 / 64 |
| Position-only baseline | 1.154 | 0 / 64 |
| Pixel after 300 steps | **0.772** | **10 / 64** |

The loss scores all 45 bytes after the first pixel using the true preceding pixels. The suffix test gives the model 14 pixels and asks it to generate the final two greedily, including the repeated object name. The baseline learns a separate byte distribution at each position from the training split. At step 275, Pixel reproduced 39 suffixes, dropping to 10 at the final step. This single-seed run shows lower average prediction loss on the template, with inconsistent exact recall.

**Reproduce on CPU.** The model has 118,272 parameters, two layers, four attention heads, and a hidden size of 64. The run uses AdamW, a learning rate of 0.002, batches of 32, and seed 7. From the repository root, run

```bash
pip install -e . matplotlib
python -m experiments.train_transformer
```

The script regenerates the figure and the [per-step measurements and package versions](experiments/heldout_metrics.json).

## Mathematical result
An 8-bit RGB pixel has (256^3=2^{24}) possible states. A sequence of (N) pixels has (2^{24N}) possible states, i.e. a finite representational capacity of (24N) bits. This is a cardinality result, **not** proof of semantic compression, improved learning, or performance scaling.

- Paper: [paper/pixel.tex](paper/pixel.tex)
- Lean proof: [formal/Pixel.lean](formal/Pixel.lean)
- Tests: [tests](tests)

## Research caveat
RGB byte packing is exactly a reversible grouping of three UTF-8 bytes. It removes subword tokenization but does not reduce the underlying byte information. Learned color encoders and claims of improved expressivity require separate experiments and formal arguments.

## Pixel-V3 Extensions (`pixel_lab/`)

This fork extends upstream `Pixel` with **Pixel-V3** (`pixel_lab/`), keeping strict **RGB 3-byte pixel packing** while modernizing the byte-to-pixel encoder, backbone, and local autoregressive byte decoder:

- **Architecture ([`pixel_lab/models.py`](pixel_lab/models.py))**:
  - Byte-level local causal Transformer encoder (`byte_local_enc`) fusing UTF-8 bytes inside each 3-byte RGB pixel.
  - Modernized GQA + RoPE + RMSNorm + ReLU² backbone (`PixelV2ForCausalLM` / `PixelV2Config`) with optional FP8 training (`torchao.float8`) and Muon + AdamW hybrid optimization.
  - Autoregressive byte-stream local decoder (`byte_stream_local`) eliminating intra-pixel conditional independence errors on multi-byte UTF-8 text (e.g., 3-byte Japanese characters).
- **72-Hour Resumable Training & Control Panel ([`pixel_lab/train_flagship.py`](pixel_lab/train_flagship.py), [`pixel_lab/control_panel.py`](pixel_lab/control_panel.py))**:
  - One-click **Pause / Resume** GUI (`control_panel.py`) that atomically saves full model/optimizer/data-stream/cumulative-time state and releases 100% of GPU VRAM, with Windows console-popup suppression (`_no_console/sitecustomize.py`) and single-instance launch protection.
  - Sequential RAM-prefetched shard streaming (`HDDPrefetchRGBStream`) and WSD learning-rate scheduling + annealing support.
  - Verified on a single consumer **RTX 5060 Ti 16 GB** (`281.6M` dense parameters, EN/JA bilingual corpus): reached **`AVG 1.0917 BPB`** held-out validation loss during ongoing 72h pretraining.
  - See [`pixel_lab/README_72H.md`](pixel_lab/README_72H.md) for data preparation, training, generation, and evaluation commands.

> **Note:** Subsequent non-RGB tokenizer-free experiments (2-Stage Dynamic H-Net × Gated DeltaNet / Sparse MoE × MoD × JEPA) diverged completely from the RGB pixel paradigm and have been moved into a separate, independent repository (**ByteWeave**).

## License

Pixel is distributed under the [MIT License](LICENSE).
