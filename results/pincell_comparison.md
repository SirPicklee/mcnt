C5G7 UO2 pin cell, 50000 particles x 220 batches (40 inactive). OpenMC 0.16.0

| Quantity | mcnt | OpenMC | Δ |
|---|---|---|---|
| k | 1.32561 ± 0.00034 | 1.32597 ± 0.00025 | -27 ± 32 pcm |
| thermal flux ratio (moderator/fuel) | 1.1724 | 1.1719 | +0.04 % |

Region flux, relative difference mcnt vs OpenMC [%] (± 1σ):

| Group | fuel | moderator |
|---|---|---|
| 1 | +0.04 ± 0.07 | -0.01 ± 0.08 |
| 2 | -0.04 ± 0.05 | -0.08 ± 0.05 |
| 3 | +0.03 ± 0.06 | +0.02 ± 0.05 |
| 4 | +0.00 ± 0.07 | -0.03 ± 0.06 |
| 5 | +0.04 ± 0.09 | +0.09 ± 0.08 |
| 6 | +0.02 ± 0.08 | +0.09 ± 0.07 |
| 7 | -0.09 ± 0.08 | -0.05 ± 0.08 |

Mesh tally, 50 x 50 cells x 7 groups = 17500 values:

| Metric | Value | Expected if the codes agree |
|---|---|---|
| mean z = Δ/σ | -0.025 | ≈ 0 |
| std of z | 0.984 | ≈ 1 |
| share of cells with abs(z) < 2 | 95.9 % | ≈ 95 % |
| largest abs(Δ), thermal flux | 1.16 % | statistical noise |
| RMS Δ, fission rate per fuel cell | 0.21 % | statistical noise |
