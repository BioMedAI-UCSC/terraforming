# Mars model inputs

These seven NetCDF files come unchanged from [NASA Ames Mars GCM v3.2.1](https://github.com/nasa/AmesGCM/tree/ba47cada5f9eb89c75c4f10d06dbae6e7f9ecb26/data).
They total about 247 MiB. `MarsGCM` checks them against [SHA256SUMS](SHA256SUMS).
The same hashes are pinned in `scripts/run_reference_comparison.py`.

| File | What the model uses it for |
| --- | --- |
| `mars_topo_mola16.nc` | MOLA elevations set terrain and the starting air pressure. |
| `mars_TES_albedo8_new.nc` | Surface reflectivity controls how much sunlight the ground absorbs. |
| `mars_thermal_inertia8_2011.nc` | Thermal inertia controls how quickly the ground heats and cools. |
| `mars_sfc_emissivity8.nc` | Emissivity sets the thermal radiation from the ground. |
| `GRS_interp16.nc` | Ground ice affects the thermal properties of the soil. |
| `npcflag8.nc` | The north polar cap mask sets the initial surface water ice. |
| `DustScenario_MY30.nc` | The seasonal pattern for Mars Year 30 drives background dust. |

The [dust recovery notebook](../../notebooks/01_mars_dust_recovery.ipynb) starts with air at rest at 170 K.
It uses a reference dry pressure of 705 Pa and a soil temperature that varies with latitude.
The model first builds up airborne dust. The experiment then generates its own target temperatures.

The Mars package uses `package/src/celestials/planets/mars/ames_inputs` to include these files in the wheel.
To verify the source files on macOS, run `shasum -a 256 -c SHA256SUMS` from this directory.

## Source notice

Copyright © 2023 United States Government as represented by the Administrator of the National Aeronautics and Space Administration. All Rights Reserved.

See the [NASA Open Source Agreement 1.3](NOSA.pdf) and [upstream notices and disclaimers](https://github.com/nasa/AmesGCM/blob/ba47cada5f9eb89c75c4f10d06dbae6e7f9ecb26/README.md#notices).
