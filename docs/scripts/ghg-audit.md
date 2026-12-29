# Audit greenhouse-gas coefficients

Supply an independent reference explicitly:

```sh
PYTHONPATH=package python scripts/audit_ghg_coefficients.py \
  --reference /path/to/compound-sources.json --output outputs/ghg-audit.json
```

The JSON object has these fields:

- `ipcc.rows`: one entry for every key in `COMPOUNDS`. Each value is the array
  `[atmospheric_lifetime_years, radiative_efficiency_W_m2_ppb, GWP100]`.
- `marinova.solar_flux_w_m2`, `co2_gray_opacity`, and `stefan_boltzmann_w_m2_k4`:
  the scalar inputs to the published gray-fit calculation.
- `marinova.gray_coefficients`: gas names mapped to `[amplitude, exponent]`.
- `marinova.gas_partial_pressures_pa`: the pressure array used for every gas.
- `marinova.temperature_increases_k`: gas names mapped to warming arrays of
  the same length as the pressure array.

Transcribe the registry reference from IPCC AR6 WG1 Table 7.SM.7, linked in
`package/src/interventions/compounds.py`. Use the Marinova, McKay and Hashimoto
(2005) source tables for the gray-fit coefficients and warming comparisons,
as described in [the greenhouse-effect notes](../wiki/greenhouse-effect.md).
Record source URLs, table/page identifiers and transcription details as extra
JSON metadata; the audit preserves the complete reference in its output.
Do not generate the independent reference from the registry being tested.

There is no bundled reference file. Missing `--reference` is a command-line
error. A successful registry check does not validate Earth efficiencies on Mars
or establish spectral agreement with the published warming calculation.
