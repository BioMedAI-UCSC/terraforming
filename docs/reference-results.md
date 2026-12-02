# Five-sol Ames comparison: device and water evidence

These are the original default T21 and T42 rows reported in
[PR #137](https://github.com/BioMedAI-UCSC/terraforming/pull/137).
The executed source was `f172a59198b37ed4d17038e6f7fc75a29b538dc7`.
The integration revision `046fb2e762e22676919b20295a63e1866e16a897` changed
only documentation. These results identify those runs; they do not certify
later source changes or agreement on other GPUs.

| Published row | GPU | Driver | Precision / JAX / jaxlib | Five-sol atmospheric water (kg/m²) |
|---|---|---|---|---|
| T21/L56, default | Tesla V100-SXM2-32GB; UUID `GPU-800268d6-1b1b-33c3-544c-9837aef3d301` | 580.178.04 | float64 / 0.11.0 / 0.11.0 | 6.126184748947358 × 10⁻⁸ |
| T42/L56, default | Tesla V100-SXM2-32GB; UUID `GPU-ce4f46dd-c7ad-44b3-4854-e6e0e8e8723b` | 580.178.04 | float64 / 0.11.0 / 0.11.0 | 6.797134751117275 × 10⁻⁸ |

Both runs used 1,920 end-of-step samples, a 231-second timestep, and five
88,704-second model solar days. They started at Ls 0 with the released
hydrostatic pressure initialization, 170 K isothermal air, and the released
equilibrated latitude-dependent soil profile. Both used the reference
12-band radiation, an 1,848-second radiation update interval, and a 0.1-sol
hyperdiffusion timescale. Top divergence damping used the native C24 area at
T21 and C48 area at T42. The archive includes each full `config.json`, including
vertical coordinates, damping coefficients, source hashes and input hashes.

The backend was CUDA, GPU preallocation was disabled, and compilation caching
was disabled. The per-process memory fraction was 0.4 for the two concurrent
T21 controls and 0.85 for the T42 control. The archived source sets the XLA
default `--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2`;
the archived jobs and launchers contain no override. No explicit deterministic
GPU flags were set there. The complete effective process environment was not
saved, so stronger claims about determinism are not supported. The archive
contains the prepared package versions and the executed runner source.

## Daily water archive

Download the [water evidence archive](https://github.com/BioMedAI-UCSC/terraforming/releases/tag/ames-reference-water-20261201).
It contains daily global means in CSV, daily spatial fields in NetCDF, end-of-sol
fields, cumulative means, configuration, device records, source-file checksums
and the extraction script. SHA256 of `ames-reference-water-20261201.tar.gz`:

```text
f16005e620b7b594d518f81e287185ead6ad68b10f4d553c5996c539d5eeb0ca
```

The daily values were recovered from the original files, without rerunning the
model. Every source mean/state file matched its archived verification hash.
Each saved mean covers all steps from the start. For sol `i`, the daily mean is
`i * cumulative_mean[i] - (i - 1) * cumulative_mean[i - 1]`.
The five equal-duration daily means reproduce the published mean to floating-point
rounding. Spatial means use Gaussian latitude weights and uniform longitude
weights. Atmospheric water includes vapor and cloud ice. It uses the saved
step-mean column mass, rather than multiplying separate pressure and mixing-ratio
means. Instantaneous end-of-sol values are labeled separately in the archive.

The [reviewer's independent runs](https://github.com/BioMedAI-UCSC/terraforming/pull/123#issuecomment-7302396926)
reported T21 water of 6.12618 × 10⁻⁸ kg/m² on a deterministic RTX 2080 Ti run
and 6.10161 × 10⁻⁸ on an A10, and T42 water of 6.81688 × 10⁻⁸ on an RTX 3090.
The A10 and RTX 3090 differences are about −0.40% and +0.29% respectively.
These measure repeatability across runs. They do not identify the cause or
establish an error in water physics. The original daily values now permit a
trajectory comparison when matching daily values from those runs are available.
Temperature/water distribution agreement and main-branch approval remain separate
review requirements.
