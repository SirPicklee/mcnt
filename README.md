# mcnt — Multigroup Monte Carlo Neutron Transport

A readable, verified Monte Carlo code for the **k-eigenvalue problem** of neutron transport, written in Python and accelerated with Numba. It goes from analytic one-group spheres to the full **2-D C5G7 MOX reactor core benchmark**. Every capability is checked against an independent reference: analytic solutions, the production code **OpenMC**, a real critical experiment and the official NEA benchmark solution.

![C5G7 core](results/c5g7_core.png)

## Headline results

| Problem | Reference | mcnt | Difference |
|---|---|---|---|
| Analytic one-group critical spheres (Sood et al., LA-13511) | k = 1 | 0.99993 / 1.00019 | −7 / +19 pcm |
| Linearly anisotropic (P1) critical spheres | k = 1 | 0.99962 / 1.00002 | −38 / +2 pcm |
| C5G7 UO₂ pin cell vs **OpenMC** | 1.32597 ± 0.00025 | 1.32561 ± 0.00034 | −27 ± 32 pcm |
| 17,500 mesh-tally fluxes vs OpenMC | — | z-scores: mean −0.03, std 0.98 | statistical noise only |
| **Godiva** critical experiment (HEU-MET-FAST-001) | 1.0000 ± 0.0010 | 1.00038 ± 0.00023 | +38 pcm |
| **2-D C5G7 MOX core** (NEA, MCNP reference) | 1.18655 | 1.18650 ± 0.00015 | **−4 pcm** |
| C5G7 max pin / assembly powers | 2.498 / 492.8 / 211.7 / 139.8 | 2.494 / 492.6 / 211.7 / 139.9 | all within 0.2 % |

## Features

- **Physics:** multigroup cross sections with full group-to-group scattering matrices; isotropic or linearly anisotropic (P1) scattering; transport-corrected P0; analog or survival-biasing transport with Russian roulette
- **Geometry:** infinite medium; bare sphere; pin cell with any number of coaxial cylinders and reflective sides; square lattice of pin cells with reflective or vacuum outer boundaries
- **Eigenvalue solver:** power iteration, expected-value fission banking, three k estimators (collision, absorption, track length), Shannon entropy of the fission source
- **Tallies:** region and group flux and fission rate; 2-D track-length mesh tallies; pin powers
- **Performance:** history-based kernel compiled with Numba and run on all CPU cores. A given seed gives bit-identical results for any number of threads.
- **Tests:** 34 `pytest` tests: analytic benchmarks, conservation laws, sampling moments, geometry consistency and reproducibility

## Theory in short

For a neutron in group *g* and material *m*, the distance to the next collision is sampled as

$$d = -\frac{\ln \xi}{\Sigma_{t,m,g}}, \qquad \xi \sim U(0,1)$$

If a surface is closer than *d*, the neutron stops at the surface. There it leaks (vacuum boundary), is mirrored (reflective boundary) or enters the next region. At each collision, the expected number of fission sites is $w\,\nu\Sigma_f/(\Sigma_t\,k_{n-1})$, which keeps the population stable from one generation to the next. The neutron then scatters with probability $\Sigma_s/\Sigma_t$. The new group comes from the scattering matrix row, and the cosine of the scattering angle from

$$f(\mu) = \tfrac{1}{2}\left(1 + 3\bar\mu_{g\to g'}\,\mu\right)$$

where $\bar\mu = \Sigma_{s1}/\Sigma_{s0}$ is zero for isotropic scattering. With survival biasing, the neutron is never absorbed: its weight is multiplied by $\Sigma_s/\Sigma_t$ instead, and Russian roulette is played below a weight cutoff.

| k estimator | Score |
|---|---|
| collision | $\sum w\,\nu\Sigma_f/\Sigma_t$ at each collision |
| absorption | $w\,\nu\Sigma_f/\Sigma_a$ at each absorption |
| track length | $\sum w\,d\,\nu\Sigma_f$ along each flight |

## Verification and validation

### 1. Analytic benchmarks

The one-group problems are from Sood, Forster & Parsons, *Analytical Benchmark Test Set for Criticality Code Verification*, LA-13511 (1999). Each bare sphere at its published critical radius must give k = 1.

| Case | Reference k | mcnt k | 1σ | Δ [pcm] | Δ/σ |
|---|---|---|---|---|---|
| 2-group infinite medium (matrix eigenvalue) | 1.166667 | 1.16672 | 0.00032 | +5 | +0.16 |
| PUa-1-0-IN (k∞) | 2.612903 | 2.61311 | 0.00047 | +8 | +0.45 |
| PUb-1-0-SP, R = 6.082547 cm | 1 | 0.99993 | 0.00023 | −7 | −0.31 |
| Ua-1-0-SP, R = 7.428998 cm | 1 | 1.00019 | 0.00025 | +19 | +0.77 |
| UD2Oa-1-1-SP (P1), R = 18.30563 cm | 1 | 0.99962 | 0.00021 | −38 | −1.83 |
| UD2Ob-1-1-SP (P1), R = 18.30563 cm | 1 | 1.00002 | 0.00021 | +2 | +0.08 |
| C5G7 UO₂, homogeneous reflective cell (k∞) | 0.738230 | 0.73829 | 0.00015 | +9 | +0.44 |

The P1 benchmarks really do test the anisotropic sampling: with the P1 moment switched off, the UD2Ob sphere moves to k ≈ 1.034, far outside the statistical uncertainty. This is one of the tests in the suite. UD2Oa at −1.8σ is the largest deviation among the seven cases, which is within what chance alone produces in a set of this size.

![verification](results/verification.png)

### 2. C5G7 pin cell vs OpenMC

The same pin cell and the same 7-group data (C5G7 UO₂ fuel and water, pitch 1.26 cm, pin radius 0.54 cm) were run in mcnt and in OpenMC 0.16 (multigroup mode), with 50,000 particles × 220 batches.

| Quantity | mcnt | OpenMC | Δ |
|---|---|---|---|
| k | 1.32561 ± 0.00034 | 1.32597 ± 0.00025 | −27 ± 32 pcm |
| Thermal flux ratio, moderator/fuel | 1.1724 | 1.1719 | +0.04 % |
| 14 region × group fluxes | — | — | all within 0.1 % and 2σ |

The 50 × 50 mesh tally gives 17,500 flux values. Compared cell by cell, the differences behave exactly like noise: the z-scores have mean −0.025 and standard deviation 0.984, and 95.9 % of the cells lie within 2σ. The fission rate per fuel cell differs by 0.21 % RMS.

![pin cell maps](results/pincell_maps.png)
![mesh comparison](results/pincell_mesh_comparison.png)

The maps show the **thermal flux depression** in the fuel: the centre sees 25 % less thermal flux than the cell corner. As a result, the fission rate at the edge of the pellet is about 8 % higher than at its centre (spatial self-shielding).

### 3. Godiva: a real critical experiment

Godiva (ICSBEP HEU-MET-FAST-001) is a bare sphere of highly enriched uranium, r = 8.7407 cm. OpenMC first runs it in continuous energy with ENDF/B-VIII.0 data. The same run tallies 30-group cross sections and P0/P1 scattering matrices, which mcnt and OpenMC (multigroup) then both use.

| Scattering treatment | mcnt k | OpenMC MG k | mcnt − OpenMC | MG − CE |
|---|---|---|---|---|
| P0 (isotropic) | 1.10586 ± 0.00025 | 1.10603 ± 0.00025 | −15 ± 32 pcm | +10,619 pcm |
| Transport-corrected P0 | 1.00038 ± 0.00023 | 1.00101 ± 0.00022 | −63 ± 32 pcm ¹ | +116 pcm |
| P1 ² | 1.03257 ± 0.00025 | 1.01217 ± 0.00023 | — | +1,232 pcm |

OpenMC continuous energy: k = 0.99986 ± 0.00024, −14 pcm from the experiment.

¹ Two further independent runs gave +65 ± 44 and −13 ± 38 pcm. The weighted mean of all three is −17 ± 21 pcm, so there is no systematic difference.
² In the fast groups, the mean scattering cosine reaches 0.88. For transfers with |μ̄| > 1/3 the linear kernel goes negative and cannot be sampled analogically, so mcnt clips μ̄ to ±1/3 there (49 % of all scattering). This row is therefore not a like-for-like comparison.

Godiva illustrates the physics: in a fast spectrum, scattering is so forward-peaked that the isotropic model overestimates k by 10.6 %. Even an exact P1 expansion is off by 1.2 %. The transport correction brings the 30-group result to within 116 pcm of continuous energy.

![Godiva](results/godiva.png)

### 4. The 2-D C5G7 MOX core benchmark

This is the OECD/NEA quarter-core benchmark (NEA/NSC/DOC(2003)16). It consists of two UO₂ and two MOX assemblies of 17 × 17 pins with a water reflector: 51 × 51 cells, 1056 fuel pins, three MOX enrichments, guide tubes and fission chambers. The run used 200,000 particles × 300 batches (100 inactive), 40 million active histories, and took 1 minute on 16 threads.

| Quantity | mcnt | Reference (MCNP) | Δ |
|---|---|---|---|
| k_eff | 1.18650 ± 0.00015 | 1.18655 | −4 pcm (−0.35σ) |
| Maximum pin power | 2.494 ± 0.007 | 2.498 ± 0.004 | −0.18 % |
| Minimum pin power | 0.232 ± 0.002 | 0.232 ± 0.001 | −0.13 % |
| Inner UO₂ assembly | 492.59 ± 0.17 | 492.8 ± 0.5 | −0.04 % |
| MOX assembly | 211.74 ± 0.07 | 211.7 ± 0.4 | +0.02 % |
| Outer UO₂ assembly | 139.94 ± 0.11 | 139.8 ± 0.3 | +0.10 % |

Pin powers are normalised to a mean of 1 over the fuel pins. The RMS statistical error per pin is 0.52 %. The power peaks in the inner UO₂ assembly, a few pins from the reflective corner, and is lowest near the far corner of the outer UO₂ assembly. A shorter test run (5 million histories, 50 inactive batches) showed a 0.2–0.5 % tilt between the two UO₂ assemblies, which disappeared in this run. In a core this large, the global power shape converges slowly, so production runs need many inactive batches.

### 5. Variance reduction: an honest negative result

Each case below was run with 5 independent seeds in analog mode and in survival-biasing mode. FOM = 1/(σ²·t), with σ taken from the spread between seeds.

| Case | k analog | k survival | Δ/σ | FOM(k) gain |
|---|---|---|---|---|
| PUb sphere | 0.99979 ± 0.00031 | 0.99978 ± 0.00041 | −0.02 | ×0.47 |
| UD2Ob sphere (P1) | 0.99953 ± 0.00055 | 0.99968 ± 0.00044 | +0.20 | ×0.98 |
| C5G7 pin cell | 1.32610 ± 0.00069 | 1.32649 ± 0.00061 | +0.42 | ×1.00 |
| Godiva (TC-P0) | 1.00166 ± 0.00038 | 1.00088 ± 0.00031 | −1.60 | ×1.15 |

Survival biasing is unbiased in every case. But it gives **no gain for k** in these systems: the FOM ratios are all consistent with 1, given about ±35 % uncertainty with 5 seeds. In the small, leakage-dominated Pu sphere it costs more than it saves, since histories become longer (1.4 → 2.0 collisions) without becoming more informative. The thermal-flux mesh tally gains ×1.34. The same runs also check the batch-based σ that mcnt reports against the true spread between seeds: their ratio is 0.65–1.24, within the uncertainty of the test.

![variance reduction](results/variance_reduction.png)

### 6. Parallel scaling

The C5G7 pin cell, 50,000 particles × 40 batches, on 16 logical cores. k is bit-identical for every thread count.

| Threads | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Speed-up | ×1.00 | ×1.87 | ×3.59 | ×5.87 | ×7.78 |
| Efficiency | 100 % | 94 % | 90 % | 73 % | 49 % |

Beyond 8 threads the gain flattens, which is consistent with hyper-threads sharing physical cores. The test is also short (1.6 s at 16 threads), so fixed costs weigh more.

![scaling](results/scaling.png)

## Usage

```bash
pip install -r requirements.txt
python -m pytest                              # 34 tests, ~20 s
python benchmarks/run_benchmarks.py           # analytic benchmarks
python benchmarks/pincell_maps.py             # pin cell flux and power maps
python benchmarks/c5g7_core.py                # full C5G7 core (~1 min on 16 threads)
python benchmarks/variance_reduction.py       # analog vs survival biasing
python benchmarks/scaling.py                  # parallel speed-up
```

The OpenMC comparisons need OpenMC (Linux or WSL). Godiva also needs a continuous-energy library, with `OPENMC_CROSS_SECTIONS` pointing to it:

```bash
conda create -n openmc-env -c conda-forge openmc numba matplotlib pytest
python benchmarks/openmc_pincell.py   &&  python benchmarks/compare_openmc.py
python benchmarks/godiva_openmc.py    &&  python benchmarks/godiva_compare.py
```

```python
from mcnt import run_eigenvalue
from mcnt.library import c5g7_core

materials, core = c5g7_core()
res = run_eigenvalue(materials, core, n_particles=200_000, n_batches=300,
                     n_inactive=100, seed=1)
print(res.summary())
```

## Layout

```
mcnt/
  materials.py    multigroup data, P1 moments, transport correction
  geometry.py     infinite medium, sphere, pin cell, lattice
  transport.py    Numba kernel: tracking, collisions, tallies
  eigenvalue.py   power iteration, threads, statistics
  analytic.py     deterministic k-infinity reference
  library.py      benchmark data and the C5G7 core builder
  c5g7_data.py    C5G7 7-group cross sections
benchmarks/       one script per study; results/ holds tables and figures
tests/            pytest suite
```

## Limitations

- Geometries are 2-D (infinite in z), with one material set per region. There is no general CSG yet.
- The P1 kernel can only be sampled when |μ̄| ≤ 1/3. Strongly forward-peaked data should use the transport correction.
- (n,2n) reactions are treated as single scattering events, the same way in mcnt and in the OpenMC multigroup runs.
- Uncertainties come from batch statistics. Inter-generation correlation can make them optimistic in large, loosely coupled systems.

## Data and references

- A. Sood, R. A. Forster, D. K. Parsons, *Analytical Benchmark Test Set for Criticality Code Verification*, LA-13511, LANL (1999)
- *Benchmark on Deterministic Transport Calculations Without Spatial Homogenisation (C5G7 MOX)*, NEA/NSC/DOC(2003)16, OECD/NEA (2003). The cross sections and pin layouts are taken from OpenMOC's transcription (MIT CRPG).
- ICSBEP Handbook, HEU-MET-FAST-001 (Godiva)
- P. K. Romano et al., *OpenMC: A state-of-the-art Monte Carlo code for research and development*, Ann. Nucl. Energy 82 (2015) 90–97
- D. A. Brown et al., *ENDF/B-VIII.0*, Nucl. Data Sheets 148 (2018) 1–142

## Version history

| Version | Added |
|---|---|
| 0.1 | Multigroup MC, power iteration, three k estimators, Shannon entropy, analytic benchmarks |
| 0.2 | Pin cell geometry, region tallies, OpenMC comparison |
| 0.3 | 2-D mesh tallies, cell-by-cell comparison with OpenMC |
| 0.4 | P1 anisotropic scattering, Sood P1 benchmarks |
| 0.5 | Godiva: OpenMC-generated 30-group data, transport correction |
| 0.6 | Survival biasing and Russian roulette, figure-of-merit study |
| 0.7 | Multi-threading with reproducible random streams |
| 0.8 | Lattice geometry and the full 2-D C5G7 MOX core benchmark |
