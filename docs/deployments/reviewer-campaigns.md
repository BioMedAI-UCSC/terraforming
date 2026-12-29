# Reviewer campaign preparation and concurrency

Call `reviewer_runtime.main(campaign)` from your own experiment entry point
with the repository's `scripts/` directory on the Python path. Use `validation`,
`surface` or `multiday` for the campaign. Each campaign needs two jobs.
Use the generic [Nautilus launcher](../../apps/nautalis/README.md), a pinned
source commit, the same PVC, experiment folder and run ID for both jobs.

1. Stage `/work/reviewer-inputs` on CPU. Validation also needs
   `/work/reviewer-windows`; multiday calibration needs
   `/work/reviewer-multiday-windows`.
2. Run the experiment with `--prepare-only` on a **CPU-only job** (omit `--gpu`).
   It installs constrained packages once, checks compatibility, hashes inputs,
   science source, packaged physics tables and installed packages, and writes
   `reviewer-runtime.json` in the persistent experiment work directory.
3. Wait for that CPU job to succeed. Launch the same experiment/run ID with
   `--gpu`, passing `--workers N --gpu-memory-per-worker-mib PEAK` after the
   launcher's `--` separator. Preparation and installation are forbidden on GPU.

`PEAK` must be the measured maximum GPU memory in MiB for the largest control,
including compilation, on the intended device/settings. Retain that measurement
with the deployment evidence. Do not reuse the T21 reference-run measurement
for the T170 control. Use at least two workers; their combined measured peaks
must fit the currently free GPU memory and leave 10% of total memory in reserve.
Choose a larger GPU if two controls do not fit. No measurement is guessed by
the launcher. The campaigns support one visible GPU per job.

Every control gets its own log. `control-status.json` records every outcome,
including launch failures. Later independent controls still run after a failure;
analysis and calibration start only after all required controls succeed.
The validation campaign now runs its independent controls before calibration.

Each attempt records `execution.json` with the device, driver, worker count,
measured peak and numerical environment. `gpu-utilization.csv` records memory
and utilization through computation. Review these records and increase useful
concurrency for subsequent deployments when measured capacity permits. XLA flags
are preserved from the job environment. The monitor ends with the campaign;
there is no computation timeout or job deadline.

Retries reuse a validated runtime and saved control checkpoints. Changed source,
physics tables, dependencies, inputs or installed package bytes require a new
run ID. Previous evidence is preserved. Keep launch records in external artifact storage.
