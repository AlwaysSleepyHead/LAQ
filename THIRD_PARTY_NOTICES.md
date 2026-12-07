# Third-party notices and modifications

## SGLang

Upstream: https://github.com/sgl-project/sglang

Base revision recorded on the inspected checkout:
`03828f420547bfb737f954b306e2bec94c971cdb`.
The distributed runtime is a **modified snapshot**, not an unmodified upstream tag.
Original file copyright/license notices are retained. Apache-2.0 is included in
`LICENSES/Apache-2.0.txt` and the runtime's `LICENSE`.

Research modifications include ReplaySSM D16 state/replay handling, packed recurrent-state
authority, immutable dual-axis FP32 scale loading, per-layer g32/g128 layouts, signed INT4
packing and readback, stochastic-rounding streams, direct register writeback, and diagnostic
hooks. Relevant modules include:

* `sglang/srt/layers/attention/fla/fused_recurrent_linear_replayssm.py`
* `sglang/srt/layers/attention/fla/replayssm_state_codec.py`
* `sglang/srt/layers/attention/fla/dual_axis_affine_int4.py`
* `sglang/srt/layers/attention/linear/gdn_backend.py`
* `sglang/srt/layers/attention/linear/kernels/gdn_triton.py`
* `sglang/srt/mem_cache/packed_gdn_state_kg64.py`
* `sglang/srt/mem_cache/memory_pool.py`
* `sglang/srt/mem_cache/dual_axis_affine_int4_triton.py`
* `sglang/srt/mem_cache/dual_axis_int4_cuda.py` and `csrc/dual_axis_int4_writeback.*`
* configuration/model/scheduler integration retained in the archived runtime.

Their exact snapshot hashes are recorded in `provenance/source_hashes.json`.
Text line endings are normalized to LF for Git distribution. The source-hash file records
the retrieved originals; `provenance/release_manifest.json` records the distributed bytes.
The snapshot also contains upstream code for unrelated models; its inclusion preserves
the original runtime import/dependency structure rather than claiming those implementations
as this research's contribution. Some CUDA/Triton/attention files retain separate upstream
attributions; those headers have not been removed.

## Research-code cleanup

The new `src/replayssm_b1` API removes experiment-directory imports and lab orchestration.
Original B1 numerical routines were kept as an unchanged test reference, and the portable
fit is tested for exact numerical agreement on the test fixture. The strict final-channel
extractor was copied without edits. Readout-parent functions are extracted without changing
their numerical bodies. Documentation distinguishes historical results from cleanup checks.

The source cleanup does not assign a new license to original research contributions.
See `LICENSE.md`.
