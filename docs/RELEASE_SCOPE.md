> FP32 checkpoint-state correction (2026-12-07): the default CPU calibration and native dual-axis checkpoint reads now reconstruct directly into FP32, and decode writes quantize the new FP32 state directly. BF16 weights, final model activations, and FP16/FP32 ring operands are separate contracts. Historical 98/120 results and frozen scale arrays are preserved as historical evidence; the corrected precision path has not been revalidated on GPU or AIME. The original package is preserved separately as historical-bf16-readback.

# Release scope and publication notes

This package is the **9B B1 contiguous historical method**, not the current 35B experiments.

Included:

* Portable state/SR expectation, signed packing and default FP32 readback references (explicit historical BF16 compatibility only).
* Original B1 fit sequence, balanced F/Q states, effective-step penalty and bounds.
* Original numerical functions for the preceding 14/21 local readout calibration.
* Three frozen numerical scale archives, without model weights or private pickle metadata.
* SGLang Python/CUDA-source snapshot with the recorded FP32 checkpoint precision correction.
* Separate capture instrumentation overlay and its original native-state observer.
* Parameterized TP1 launch plan, opt-in pool contract, no-retry AIME runner and strict scorer.
* Historical result summary, source/array hashes and CPU parity tests.

Not included:

* Model weights, calibration documents, original teacher token traces, AIME question text or gold.
* Raw tensor dumps, CUDA binaries/caches, private SSH configuration, credentials or host GPU UUIDs.
* Old queue controllers, cron/automation prompts, lab GPU occupancy or process-killing scripts.
* A fabricated automatic selector that retroactively outputs seven layers.
* A new full-GPU validation result or a guarantee of 98/120 on another machine.

The method can be inspected and refitted from supplied state files without a GPU.
The exact frozen numeric artifacts enable native integration without re-creating the
historical data collection. Complete historical end-to-end reproduction additionally
requires the original external model/data/token artifacts and an admitted native environment.

## Capture instrumentation

`runtime/capture.py` and `runtime/capture_overlay/` retain historical B1 collection hooks.
They are **diagnostic source**, not enabled by `scripts/serve.py`. Use a separate copy of
the runtime for collection. The original collector runs B1/Graph OFF, fixes teacher tokens,
sets `RESEARCH_STATE_CAPTURE` and `RESEARCH_CAPTURE_CONFIG`, and explicitly registers
capture steps/document/mode. The floating branch installs `capture.install_float_observer()`;
the packed branch observes the new FP32 state inside natural-D16 writeback.
The overlay is based on the collection runtime and should not be copied into a running
production server. A complete machine-independent model/token collection launcher has
not been validated by this code cleanup; the portable fitter consumes its documented output.

## License decision

The Apache-2.0 text and upstream file headers are retained for SGLang-derived material.
Some inherited files contain their own notices. New research-code license selection is
left to the author and has not been guessed. This should be resolved before describing
the entire repository as open source under a single license.

## Suggested GitHub workflow

The directory can be used as a repository root. The release ZIP excludes `.git`, caches,
environment files and generated runs. Review the license choice, then use a repository
you control. Example commands (not executed against any remote by this cleanup):

```bash
git init -b main
git add .
git commit -m "Release historical 9B ReplaySSM B1 contiguous implementation"
git remote add origin <your-repository-url>
git push -u origin main
```

Do not add raw datasets or run directories by disabling `.gitignore` indiscriminately.
Source manifests record the archived runtime; `provenance/release_manifest.json` records
the files actually distributed after packaging.
