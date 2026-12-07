# Calibration and evaluation data

Raw datasets, model weights, teacher token traces and gold answers are supplied by the user
under their original licenses. The release contains scale arrays and result summaries only.

## B1 states

```text
data/b1/
  layer02/{train,dev,heldout}.npz
  layer04/{train,dev,heldout}.npz
  layer05/{train,dev,heldout}.npz
  layer06/{train,dev,heldout}.npz
  layer14/{train,dev,heldout}.npz
  layer17/{train,dev,heldout}.npz
  layer21/{train,dev,heldout}.npz
```

Each NPZ is pickle-free and contains exactly:

| Array | Shape / dtype | Meaning |
|---|---|---|
| `x` | `[N,32,128,128]`, float32 | Native pre-quantization states; no conversion to BF16 before storing |
| `doc` | `[N]`, Unicode | Independent document identity |
| `stage` | `[N]`, Unicode | `early`, `middle`, `late` |
| `branch` | `[N]`, integer | 0: floating reference, 1: parent INT4 trajectory |

Historical B1 uses 36 training states per layer: two documents × two branches × nine
checkpoints. Each branch/document has three windows in each stage. Preserve identical
teacher input IDs across branches. Do not substitute dequantized checkpoints for `x`:
the INT4 branch must supply the FP32 state **before the current quantization**.

The converter `scripts/export_collected_states.py` validates archived per-state SHA256,
layer/step/document identity and packed-branch natural-D16 markers, selects the historical
even-ranked windows, and writes this portable form. It expects the original collection layout:

```text
collection/<document>/source.json                 # capture_steps: 18 positions
collection/<document>/{fp32,packed}/states/manifest.jsonl
collection/<document>/{fp32,packed}/states/*.pt
```

Example conversion:

```bash
python scripts/export_collected_states.py --collection /path/to/collection --output data/b1
```

For newly collected data, keep train/dev/heldout document-disjoint. Historical splits are
provided for provenance and have already been reused in exploratory research.
`replayssm-b1 fit` only opens training files. A new collection needs a newly registered
protocol; its outputs should not be labeled the historical 98/120 artifact.

## AIME input and gold

`tasks.json` is a list of 30 objects with exactly `question_id` (1–30) and `input_ids`.
`input_ids` must include the original model chat template and reasoning settings.
Do not reconstruct prompts from a different template and call them identical.

```json
[{"question_id": 1, "input_ids": [123, 456]}]
```

The example shows one row only; the runner requires all 30. A separate `gold.json`
maps string question IDs to integer answers. Generation never reads gold. The scoring
script decodes exact `output_ids` with `skip_special_tokens=False` and the matching tokenizer,
locks extraction decisions, then reads gold. `strict_extract.py` is byte-for-byte the historical
extractor. Hashes of the historical task manifest and extractor appear in `configs/aime65k.json`.

## Readout parent refit

The optional `scripts/fit_readout_parent.py` accepts, per layer 14/21, one `train.npz`
with `x` `[N,32,128,128]`, `u` `[N,32,128,16]` and `doc` `[N]` strings.
`x` is the historical local BF16 checkpoint promoted to FP32, `u` contains actual
propagated D16 readout directions. This proxy input is deliberately separate from B1's
native FP32 closed-loop pre-quantization states. The two data formats must not be conflated.
