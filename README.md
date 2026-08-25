# Guitar transcription on GAPS — statistical vs. neural (LLM-driven programming)

Does a from-scratch neural network beat a classical signal-processing
baseline on polyphonic guitar transcription. If so, by how much? Two arms, built
and tuned under identical rules, scored identically.

Dataset: [GAPS v1.1](https://huggingface.co/datasets/xavriley/GAPS)
(Riley et al., ISMIR 2024) — 300 classical guitar performances, 14 h, 200+
performers, note-level MIDI alignments, official 270/30 piece-level split.

## Contents

- [`guitar_transcription.ipynb`](guitar_transcription.ipynb) — the full
  comparison, with outputs preserved from a real run:
  1. wav + aligned MIDI → log-mel / CQT / piano-roll targets on a shared
     31.25 fps grid
  2. **Arm 1 — statistical**: fixed harmonic-template dictionary, KL-NMF
     activations on the CQT, median-filter note decoding; only two scalars
     (threshold, min duration) are fit, by grid search on validation pieces
  3. **Arm 2 — neural**: Onsets & Frames-style CRNN (~11 M params) on log-mel,
     trained from scratch, early-stopped on val loss
  4. Verdict: note onset F-measure (mir_eval, 50 ms) + frame F1, per-piece
     scatter, qualitative piano-roll comparison

## Results (30 held-out test pieces)

| | Note onset F | Frame F1 |
|---|---|---|
| NMF + harmonic templates | 0.575 | 0.497 |
| CRNN (Onsets & Frames) | **0.920** | **0.764** |

The CRNN wins on every one of the 30 test pieces. The GAPS paper's benchmark
CRNN (larger, pretrained, velocity-aware) reports 94.3 % note onset F on the
same split — the remaining gap is the price of a from-scratch,
single-GPU-afternoon training budget.

## Notes

- This is a curated export from a larger private repo — helper modules
  (data caching, NMF, model, and eval code) are referenced as `src/` but the
  substantive logic is visible in the notebook. Meant to be read with its
  outputs, not re-run as-is.
- Audio and MIDI are fetched from Hugging Face and are not included here.
