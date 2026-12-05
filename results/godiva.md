Godiva (HEU-MET-FAST-001), r = 8.7407 cm. OpenMC 0.16.0, endfb-viii.0-hdf5. 100000 particles x 150 batches (50 inactive). 30 energy groups.

Benchmark k = 1.0000 ± 0.0010; OpenMC continuous energy k = 0.99986 ± 0.00024 (-14 pcm vs benchmark)

| Scattering | mcnt k | OpenMC MG k | mcnt − OpenMC MG | MG − CE |
|---|---|---|---|---|
| P0 (isotropic) | 1.10586 ± 0.00025 | 1.10603 ± 0.00025 | -15 ± 32 pcm | +10619 pcm |
| transport-corrected P0 | 1.00038 ± 0.00023 | 1.00101 ± 0.00022 | -63 ± 32 pcm | +116 pcm |
| P1 ¹ | 1.03257 ± 0.00025 | 1.01217 ± 0.00023 | +2015 ± 33 pcm | +1232 pcm |

¹ 50 of the 900 P1 transfers have |mubar| > 1/3 (max 1.00); mcnt clips them to ±1/3, OpenMC uses the exact moments, so this row is not a like-for-like code check.
