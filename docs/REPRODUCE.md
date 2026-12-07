> FP32 checkpoint-state correction (2026-12-07): the default CPU calibration and native dual-axis checkpoint reads now reconstruct directly into FP32, and decode writes quantize the new FP32 state directly. BF16 weights, final model activations, and FP16/FP32 ring operands are separate contracts. Historical 98/120 results and frozen scale arrays are preserved as historical evidence; the corrected precision path has not been revalidated on GPU or AIME. The original package is preserved separately as historical-bf16-readback.

# Reproducing the recorded configuration

## Evidence levels

1. **Verified in this cleanup:** CPU reference tests; direct numerical equality with
   explicit historical moments/objective arithmetic; corrected clipping-column selection and evaluation validation; scale tensor export equality; source syntax checks.
2. **Recorded historical evidence:** the original native runtime and frozen scales were used
   for the archived 98/120 result. Historical scoring is copied without recalculation.
3. **Not performed during cleanup:** a fresh Linux environment build, new CUDA Graph/native
   capacity validation, or a new 120-generation AIME run. Those remain user-machine checks.

## CPU environment

Python 3.11 is recommended. The cleanup tests ran with Python 3.11.2, NumPy 1.26.0,
Torch 2.11.0+cpu and pytest on Windows. These are the **cleanup test versions**, not a
claim about the original historical GPU environment. For the closest numerical reference,
use NumPy 1.26.x; comparison tests will expose differences introduced by other versions.

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows: .venv\Scripts\Activate.ps1
pip install -e '.[test]'
pytest -q
```

## Start from the recorded scales

| File | Role |
|---|---|
| `checkpoints/mixed_pre_readout.npz` | Seven g32 layers before the 14/21 readout step |
| `checkpoints/parent96.npz` | Historical parent, with readout-calibrated 14/21 |
| `checkpoints/b1_98.npz` | Historical B1 contiguous final scales |

All arrays are numeric, pickle-free, with no machine paths or raw state dumps.
Public archives preserve numerical contents; metadata changes mean file/container
SHA values differ. Verify `provenance/scales.json` before inference.

For recalibration, first prepare the data in `DATA_FORMAT.md`.

```bash
# Optional: reconstruct the parent readout refit using the original local proxy inputs.
python scripts/fit_readout_parent.py --data data/readout --output outputs/readout_parent

# Historical B1 starts from the provided readout parent.
replayssm-b1 fit --parent checkpoints/parent96.npz --data data/b1 --output outputs/b1
replayssm-b1 evaluate --scales outputs/b1/b1.npz --data data/b1 \
  --split dev --output outputs/b1_dev.json
replayssm-b1 evaluate --scales outputs/b1/b1.npz --data data/b1 \
  --split heldout --output outputs/b1_heldout.json
```

The historical B1 fitted all seven target layers; it did **not** apply a later held-out gate
or the 35B guarded-B1 acceptance rule. Changing acceptance logic defines a different variant.

## Native Linux/CUDA environment

The runtime snapshot derives from SGLang revision
`03828f420547bfb737f954b306e2bec94c971cdb`, with local ReplaySSM modifications.
`vendor/sglang/python/pyproject.toml` retains its dependency declarations. The copied
runtime is the source used by the historical mapped B1 implementation, rather than a
patch assumed compatible with the latest upstream release.

Environment inspected at packaging time: Torch 2.9.1, Triton 3.5.1, Transformers 5.5.4,
FlashInfer 0.6.7.post3. These versions describe the inspected server environment;
they are not a complete historical lockfile. CUDA compiler/toolkit, driver and GPU
architecture must also be compatible. The recorded hardware was NVIDIA A800.

```bash
# In a dedicated Linux/CUDA environment, after installing matching PyTorch/CUDA:
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0.dev11764 pip install -e vendor/sglang/python
pip install -e '.[eval]'
```

Installation can be substantial. CPU installation of the B1 package does not install
or validate CUDA dependencies. No GPU jobs are started by package installation.

## Three-server generation

Each round uses three independent TP1 services, B8, 16 state-cache slots per service,
CUDA Graph batch sizes 1–8, context length 262144, prefill chunks 4096, and ten questions
per service. The published runner assigns question `(q-1) % 3` to a service.
Use GPU IDs belonging to your allocation. Do not copy another user's physical mapping.

Print each launch plan first; add `--execute` to launch it in a dedicated terminal:

```bash
python scripts/serve.py --model /path/to/Qwen3.5-9B --gpu 0 --round 0 \
  --port 30000 --run-dir runs/server0_r0 --execute
python scripts/serve.py --model /path/to/Qwen3.5-9B --gpu 1 --round 0 \
  --port 30001 --run-dir runs/server1_r0 --execute
python scripts/serve.py --model /path/to/Qwen3.5-9B --gpu 2 --round 0 \
  --port 30002 --run-dir runs/server2_r0 --execute
```

Supply exact original tokenized prompts. Once each server is ready and each
`pool_contract.json` reports PASS, run:

```bash
python scripts/run_aime.py --tasks data/aime_tasks.json --round 0 \
  --urls http://127.0.0.1:30000 http://127.0.0.1:30001 http://127.0.0.1:30002 \
  --pool-audits runs/server0_r0/pool_contract.json runs/server1_r0/pool_contract.json \
                runs/server2_r0/pool_contract.json \
  --output runs/aime/r0
```

Pool PASS validates loaded scales, packed payload, layer groups and ring dtypes; it is
not a substitute for testing CUDA Graph writeback/round-trip correctness and 65K capacity
on a new machine. Run those native smoke/admission checks before an expensive evaluation.
The original full lab orchestration (resource holders, private handoff paths and automatic
lab-specific probes) is deliberately not exported as a portable GPU manager.

After the round completes and all requests return, stop only your own three services,
then launch them with `--round 1` and new output directories. Repeat for rounds 2 and 3.
The launcher fixes service seed `20261014+1000*r` and SR seed `910000+r`;
the dispatcher uses `sampling_seed=20261014+1000*r+q`.

An existing output directory is refused. A sent request without a committed response
is preserved as an ambiguous failure and is never automatically resent.
Server startup and GPU cleanup remain explicit, user-owned operations.

## Strict scoring

```bash
python scripts/score_aime.py --round-dirs runs/aime/r0 runs/aime/r1 runs/aime/r2 runs/aime/r3 \
  --tokenizer /path/to/Qwen3.5-9B --gold data/aime_gold.json --output runs/strict_scoring
```

The unchanged extractor requires a final channel (`</think>`), accepts literal integer
answers, and does not search for the correct number in reasoning. Extraction is frozen
before opening gold. Keep correct, extracted-wrong, extraction-failed and capped counts
separate. For statistical analysis, cluster by the 30 questions rather than pretending
the four repeated samples create 120 independent questions.

## Why a fresh score can differ

The prompt/template, model checkpoint, device scheduling, request arrival order, software
versions, reduction order and SR slot/event stream can all matter. Fixed seeds do not
guarantee bitwise identity after a different trajectory or scheduling decision. The new
portable dispatcher reproduces protocol settings and one-send accounting; it does not
recreate the timing of the original private controller. Report a new run as a new run.

## Calibration integrity correction (2026-12-07)

Clipping occurrence now uses the strict normalized range predicate `z < -8 or z > 7`. Saturation residuals are zero for in-range elements, both for stable-column ranking and the reported clipping metric. Division/multiplication roundoff is never counted as clipping.

`score()` now calls the same `validate_data()` used by `fit()`, including both branches and early/middle/late coverage for every document/branch. The CLI evaluate command inherits this check and refuses invalid input before writing an evaluation report.

This intentionally changes erroneous historical column eligibility and can change newly fitted a/b scales. Archived frozen scale tensors and recorded historical AIME scores are unchanged, but do not establish the accuracy of a corrected refit. Historical tests compare only explicitly preserved arithmetic, not the corrected search outputs.

## FP32 writeback interface correction

The dense CUDA packer dispatches FP32 and explicit legacy BF16 input types; no BF16 conversion is inserted. The grouped Triton wrapper accepts FP32. Metadata-only finalization does not require a BF16 row tensor and never launches the quantization kernel. Fused checkpoint commit selects the FP32 fast path; the extension module name incorporates C++/CUDA source hashes to avoid stale BF16-only binaries. The non-affine C++ packer saturation is signed [-8,7].

Both fit and evaluate CLI commands accept `--eta` (default0.5). Fit reports, evaluation mean, per-document values and late-stage balanced values use the same weight; the freeze records eta. Global energy-ratio state_nmse/clipping/variance remain explicitly unweighted descriptive totals.

Tests exercise the real Python dispatch wrappers with mocked kernel calls and the actual fast-path predicate. They do not compile CUDA or prove GPU packing correctness/performance. This Windows CPU environment has no nvcc, and a Linux CUDA build plus Graph writeback test remains required before deployment.

## Public codec interface correction

`dequantize_fixed()` and `ReplaySSMStateCodec.dequantize()` default to FP32 output, independently of the original input dtype. BF16 output requires an explicit dtype argument. Custom DUAL constructors use FP32 scale metadata and signed INT8 affine zero-points; the K/V single-axis metadata contract is unchanged.

Checked `pack_int4()` and `pack_uint4()` validate the original integer tensor before any narrowing conversion. Graph-safe unchecked packers remain caller-validated interfaces without host synchronization.

Both `int4-dual-axis-sym` and zero-point affine DUAL now use signed [-8,7], matching GPU dual-axis writeback. The old [-7,7] DUAL reference behavior is corrected, not retained as a deployable alternative. Historical recorded scores and frozen scales are not new validation of this change.


### Packed-state fallback corrections

The vendor pool and capture overlay now use matching per-Key layouts for
Value scales and affine zero points in the PyTorch fallback. Both copies use
actual per-layer groups and Key maps to construct exact zero payloads at
initialization and slot clearing, including mixed g32/g128 artifacts with
nonzero zero points. Adjacent packed nibbles need not share a zero point.

Graph fallback writes reduce batch destinations before merging into storage.
Invalid/padding slots cannot overwrite slot zero. Normal callers must supply
unique active valid slots, as required by the fused CUDA writer; the reference
fallback deterministically selects the last active row for repeated slots.
Natural and force masks are finalized together, with force taking priority
on overlap. `qdata_already_written=True` never quantizes or rewrites payloads.
The combined event counter advances exactly once per invocation, including an
all-false mask, matching the existing CUDA schedule. Per-row event/writeback
counts increase only for committed valid destinations. Future SR event seeds
therefore no longer receive the previous fallback's extra increment.

`storage_bytes()` now reports unique object-owned tensor storage bytes,
including Key maps, independent contiguous scale/zero-point copies, and graph
telemetry. Aliased views count their full underlying storage once. This is not
CUDA allocator reserved memory, context overhead, or external workspace usage.
`allocation_audit()` separates authority tensor names from all resident tensor
names and includes a deduplicated storage inventory. Older payload-only totals
must not be compared to the new resident-storage totals without this distinction.

Regression tests exercise both the vendor and overlay CPU implementations with
noncontiguous Key grouping, mixed groups, nonzero zero points, invalid padding,
combined/metadata-only events and resident-storage alias accounting. These
checks do not establish native CUDA Graph capture or numerical GPU parity.
Frozen production scales and historical AIME result files remain unchanged;
no new AIME run was performed as part of this packaging repair.
