> Calibration integrity correction: strict overflow-only clipping detection and shared fit/evaluate data validation are now enabled. Refitted scales may differ from the historical buggy selector; recorded scores remain historical.

> FP32 checkpoint-state correction (2026-12-07): the default CPU calibration and native dual-axis checkpoint reads now reconstruct directly into FP32, and decode writes quantize the new FP32 state directly. BF16 weights, final model activations, and FP16/FP32 ring operands are separate contracts. Historical 98/120 results and frozen scale arrays are preserved as historical evidence; the corrected precision path has not been revalidated on GPU or AIME. The original package is preserved separately as historical-bf16-readback.

# ReplaySSM B1: offline calibration for INT4 recurrent states

[中文方法与复现说明](docs/METHOD_ZH.md) · [Reproduction guide](docs/REPRODUCE.md) · [Release scope](docs/RELEASE_SCOPE.md)

This repository packages the **historical Qwen3.5-9B B1 contiguous configuration**:
**98 correct out of 120 AIME2026 generations** (30 questions × 4 seeds/rounds).
It is a source cleanup and numerical-reference release of that experiment, not a new evaluation.

The model retains BF16 weights. Recurrent checkpoint payloads are signed, physically packed
INT4 `[-8, 7]`, with stochastic rounding (SR), natural ReplaySSM D16 writeback,
and two fixed FP32 scale factors. B1 changes offline scales only.

## Method

For each value head, the state is `S[V,K]`, with `V=K=128`.
Decoder layers **2, 4, 5, 6, 14, 17, 21** use contiguous Key groups of 32;
the other 17 GDN layers use groups of 128. These are zero-based **decoder** IDs,
not GDN ordinals. The historical layer list was informed by reconstruction and
output-sensitivity diagnostics; it was not produced by a pre-registered universal threshold.

The frozen parent already includes D16 readout-aware scale calibration at layers 14 and 21.
B1 then fits a bounded group gain and a centered Key-column gain on a balanced mixture of
floating-reference and deployed-INT4-trajectory pre-quantization states:

\[
\Delta^*_{v,k}=s_v^{(0)}[v,g(k)]s_k^{(0)}[k]
\exp(a_{g(k)}+b_k),\qquad g(k)=\lfloor k/32\rfloor.
\]

The learned corrections are folded into the two FP32 scales before deployment.
There is no online scale search, new online permutation, dynamic head selection,
or mixed-bit checkpoint payload. See [the complete numerical contract](docs/METHOD_ZH.md).

## Recorded results

| Configuration | r0 | r1 | r2 | r3 | Correct / 120 |
|---|---:|---:|---:|---:|---:|
| B1 contiguous | 24 | 25 | 24 | 25 | **98** |

B1 has 8 extracted wrong answers, 14 extraction failures, and 13 generations reaching
the token cap. Its parent has 96/120; the same-protocol FP32 reference has 102/120.
The recorded +2 over the parent is a point estimate on repeatedly evaluated questions,
not proof of statistically significant superiority. Four rounds reuse the same 30 questions.

## Quick start: CPU inspection and calibration

```bash
python -m pip install -e '.[test]'
python -m pytest -q
replayssm-b1 inspect checkpoints/b1_98.npz
replayssm-b1 export-native checkpoints/b1_98.npz outputs/native.pt
```

The public NPZ archives contain the exact original numerical scale arrays, with private
metadata removed. The original parent and final `.pt` container hashes, plus numerical-array
hashes, are in [provenance/scales.json](provenance/scales.json). A converted `.pt` file
has a new container SHA; its scale tensors must remain identical.

To fit B1 on your own collected states:

```bash
replayssm-b1 fit --parent checkpoints/parent96.npz --data data/b1 --output outputs/refit
replayssm-b1 evaluate --scales outputs/refit/b1.npz --data data/b1 \
  --split heldout --output outputs/heldout.json
```

Input is documented in [DATA_FORMAT.md](docs/DATA_FORMAT.md). The fit command reads
`train.npz` only. Evaluation does not select or alter scales. The exact historical teacher
token files, raw checkpoint states, model weights, and AIME question text are not bundled.
Changing calibration trajectories or prompts is a new experiment, not exact historical replay.

## Native GPU inference and AIME

Linux/CUDA serving uses the archived SGLang source in `vendor/sglang/python`, including
the ReplaySSM recurrent kernels, packed state pool, scale loading, SR, and CUDA writeback.
This is a modified runtime snapshot; installing an arbitrary upstream SGLang version is insufficient.

```bash
# Print a plan without starting a process or occupying a GPU:
python scripts/serve.py --model /path/to/Qwen3.5-9B --gpu 0 --round 0 \
  --port 30000 --run-dir runs/server0_r0
```

Install the native environment and add `--execute` only when the named GPU is allocated
to your run. See [REPRODUCE.md](docs/REPRODUCE.md) for three TP1 servers, per-round seed
changes, native pool admission, one-send request ledgers, and strict scoring.
The scripts contain no lab-specific GPU holders, SSH routes, automatic process killing,
or retry of ambiguous sent requests.

## Repository map

```text
src/replayssm_b1/       Portable B1 fitter, codec reference, artifacts, strict extractor
scripts/               Native launch, state conversion, AIME dispatch and scoring
checkpoints/           Exact numerical pre-readout, parent, and B1 scale arrays (no model weights)
configs/               Frozen layer IDs, calibration splits, native launch and 65K protocol
runtime/               Opt-in native pool audit and separate capture instrumentation
vendor/sglang/python/  Archived modified SGLang runtime (upstream notices retained)
tests/                 CPU tests and unchanged historical numerical functions for parity
results/               Historical strict score summary; no new AIME claim
provenance/            Source and scale hashes
docs/                  Method, reproducibility, data contract, limitations and release scope
```

## License and attribution

Upstream SGLang and inherited notices are preserved under their existing terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `LICENSES/Apache-2.0.txt`.
**The author must choose the license for the new research code before claiming this
repository as a uniformly licensed open-source release.** This packaging task does not
assign a new license to the author's contributions. See [LICENSE.md](LICENSE.md).
