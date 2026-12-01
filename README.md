# Teukolsky resonance coefficients for EMRIs in Kerr

This repository contains the code used in

> E. Levati, L. S. Keeble, and A. Cárdenas-Avendaño, *A Systematic Study of Resonance-Driven Flux Modifications in Extreme-Mass-Ratio Inspirals*, [arXiv:2609.25392](https://arxiv.org/abs/2609.25392) (2026).


`TeukResCoeffs.py` computes the phase-dependent fluxes of energy $`E`$, axial angular momentum $`L_z`$ and Carter constant $`Q`$ for a point particle on a resonant bound geodesic in Kerr spacetime. The calculation follows the resonant-flux formalism of [Flanagan, Hughes, and Ruangsri (2014)](https://doi.org/10.1103/PhysRevD.89.084028) and uses frequency-domain Teukolsky amplitudes from `pybhpt` [v1.1.1](https://zenodo.org/records/24181089) to compute the resonance coefficients defined in the paper.


## Repository contents

| Path | Contents |
|---|---|
| `TeukResCoeffs.py` | The code. Run it from the command line with a CSV file of orbits as input (Section 3). |
| `Orbit.csv` | Input file for the worked example: the 3:2 resonance with $`a = 0.9`$, $`e = 0.3`$, $`\theta_{\min} = 70^\circ`$ (Fig. 1 and Table III of the paper). |
| `Example.ipynb` | A worked example for the orbit in `Orbit.csv`. It runs the code, finds the resonant $`p`$, explains the definition of the resonance coefficients (Eq. 42), checks the convergence of the mode sums (Eq. B1), checks the number of cycles of the coefficients in $`\chi_0`$ and $`q_{\theta 0}`$ (Eqs. 45–46), plots the map $`q_{\theta 0}(\chi_0)`$, and computes the harmonic content of the resonance coefficients. |
| `LICENSE` | The text of the GNU General Public License, version 3 (Section 8). |

---

## 1. What the code computes

For one orbit, specified by the black-hole spin $`a`$, the eccentricity $`e`$, the inclination, and a resonance $`\beta_\theta:\beta_r`$, the code:

1. **Finds the resonant orbit.** It solves for the semi-latus rectum $`p`$ at which $`\Omega_\theta/\Omega_r = \beta_\theta/\beta_r`$. It scans $`p`$ upward from just above the prograde equatorial ISCO radius to `p_max`.
2. **Builds each resonant family.** For each $`(\ell, m, N)`$, the Teukolsky modes $`(k_j, n_j) = (k_0 + j\beta_r,\; n_0 - j\beta_\theta)`$ with $`|j| \le j_{\max}`$ (Eq. 28) all have the same frequency $`\omega_{mN} = m\Omega_\phi + N\Omega_r/\beta_r`$ (Eq. 26). The code solves the Teukolsky equation for each mode at the horizon and at infinity, then adds their amplitudes coherently. Cross terms between modes $`j \ne j'`$ depend on the phase through $`e^{i s(j,j') q_{\theta 0}}`$ (Eqs. 33 and 44). The family with $`m = N = 0`$ is skipped.
3. **Sums the coherent flux** $`J(\chi_0)`$ for each region (infinity `I` and horizon `H`) and their total `tot`, for $`J \in \{\dot E, \dot L_z, \dot Q\}`$. It evaluates the flux on a uniform grid of the relative radial–polar phase $`\chi_0 \in [0, 2\pi)`$ (Eq. 4) and on a uniform grid of the Mino-time polar phase $`q_{\theta 0} \in [0, 2\pi)`$ (Eq. 14).
4. **Truncates the mode sums** (Appendix B), then records how $`\mathcal{C}^{\max}_i`$ converges with each cutoff (Section 4).
5. **Checks amplitude precision.** It identifies amplitudes whose pybhpt precision estimate is poor and tests whether they affect the result (Section 4).
6. **Computes the resonance coefficients** (Eq. 42)

   ```math
   \mathcal{C}_i(\chi_0) = \frac{J_i(\chi_0) - J_i^{\rm NR}}{J_i^{\rm NR}},
   ```

   where $`J_i^{\rm NR}`$ is the non-resonant flux, obtained by omitting the interference terms between degenerate modes; it equals the flux averaged uniformly over $`q_{\theta 0}`$ (Eq. 42). The code also reports the maximum $`\mathcal{C}^{\max}_i = \max_{\chi_0} |\mathcal{C}_i|`$.


---

## 2. Requirements

| Package | Version used for the paper |
|---|---|
| Python | 3.12.13 |
| [pybhpt](https://github.com/znasipak/pybhpt) | 1.1.1 |
| numpy | 2.2.0 |
| scipy | 1.18.0 |
| matplotlib | 3.11.0 |
| joblib | 1.5.3 |

Run the setup commands in the directory containing `TeukResCoeffs.py`, `Orbit.csv`, and `Example.ipynb`. Once the GitHub repository is public, you can get a copy with these commands.

```bash
git clone https://github.com/RelAstroWFU/EMRI-TeukResCoeffs.git
cd EMRI-TeukResCoeffs
```

### Option A: pip in a virtual environment

With Python 3.12 installed, create and activate a virtual environment on macOS or Linux.

```bash
python3.12 -m venv resonance-env
source resonance-env/bin/activate
python -m pip install --upgrade pip
python -m pip install pybhpt numpy scipy matplotlib joblib
```

### Option B: conda

```bash
conda create -n resonance python=3.12 pip
conda activate resonance
python -m pip install pybhpt numpy scipy matplotlib joblib
```

Check the installation from the activated environment.

```bash
python -c "import TeukResCoeffs; print('ok')"
```

---

## 3. How to run

### Notebook

Install and launch Jupyter Notebook from the same environment used for the scientific dependencies.

```bash
python -m pip install notebook
python -m notebook Example.ipynb
```

Run the cells in order. The notebook reads `Orbit.csv`, runs the code, and then walks through the resonant orbit, the definition of the resonance coefficients, the convergence of the mode sums, the periodicity of the coefficients, and their harmonic content. If a completed run already exists in `example/3to2_ecc_0p3_theta_70/`, set `RUN_CODE = False` to reuse it.

### Command line

```bash
python TeukResCoeffs.py --input Orbit.csv
```

Both workflows use `Orbit.csv`, which sets `target_fractional_accuracy = 1e-5` and `nworkers = 16`. Edit `nworkers` in `Orbit.csv` to suit your machine.

### 3.1 Example

For a custom input, save a CSV file with one orbit per row. For example, create `runs.csv` with these rows.

```csv
run_name,a,ecc,theta_min_deg,beta_theta,beta_r,nworkers
res32_a0.9_e0.3,0.9,0.3,70,3,2,32
res21_a0.9_e0.3,0.9,0.3,70,2,1,32
```

```bash
python TeukResCoeffs.py --input runs.csv
```

The code processes the rows one after another. Each row writes its results to `<output_dir>/<run_name>/` (`results/<run_name>/` by default).

### 3.2 Input columns

**The code ignores columns it does not recognise and uses that parameter's default.**

**Required**

| Column | Meaning |
|---|---|
| `a` | Dimensionless Kerr spin $`a/M`$. Use a non-negative value: whether the orbit is prograde or retrograde is set by the sign of the inclination input, not by the sign of $`a`$. |
| `ecc` | Orbital eccentricity $`e`$. |
| `beta_theta`, `beta_r` | Resonance $`\beta_\theta:\beta_r`$, meaning $`\Omega_\theta/\Omega_r = \beta_\theta/\beta_r`$. The two integers must be positive and coprime (for example 3 and 2 for the 3:2 resonance). |
| **exactly one of:** | |
| `theta_min_deg` | Minimum polar angle reached by the orbit, in degrees. The inclination parameter is $`x_I = \sin\theta_{\min}`$. A negative value gives a retrograde orbit. |
| `theta_min` | The same angle in radians. |
| `xI` | Inclination parameter $`x_I \in [-1, 1]`$ directly. For example, `theta_min_deg = 70` is equivalent to `xI = 0.93969`. |

The semi-latus rectum $`p`$ is not an input. The code determines it from the resonance condition.

**Optional (with defaults)**

| Column | Default | Meaning |
|---|---|---|
| `run_name` | `resonance` | Name of the output subfolder. **Two rows with the same `run_name` overwrite each other's results.** |
| `output_dir` | `results` | Parent folder for all outputs. |
| `nworkers` | `1` | Number of parallel worker processes (joblib). |
| `target_fractional_accuracy` | `1e-5` | The tolerance $`r_{\rm tol}`$ of the shell criterion, Eq. (B1), used to truncate the mode sum (Section 4). |
| `jmax` | `10` | Starting cutoff for $`\lvert j\rvert`$, the number of degenerate modes kept on each side within a family. The search for the converged cutoff starts here. |
| `jmax_limit` | `30` | Largest $`\lvert j\rvert`$ cutoff allowed. If the $`j`$ sum has not converged by this value, the run fails. |
| `j_consecutive` | `2` | Number of consecutive outermost $`j`$ shells that must each fall below the tolerance. |
| `Nmax_limit` | `1000` | Largest $`\lvert N\rvert`$ cutoff allowed. |
| `N_consecutive` | `5` | Number of consecutive outermost $`\lvert N\rvert`$ shells that must each fall below the tolerance. |
| `ell_limit` | `100` | Largest $`\ell`$ allowed. |
| `ell_consecutive` | `2` | Number of consecutive outermost $`\ell`$ shells that must each fall below the tolerance. |
| `p_max` | `30.0` | Upper end of the $`p`$ range searched for the resonance. Increase it if the code reports that it could not bracket the resonance. |
| `nsamples_geo` | `1024` | Number of samples pybhpt uses to represent the geodesic. This is only the starting value: the code increases it automatically if needed (Section 4). |
| `nphase` | `4096` | Number of points in the uniform $`\chi_0`$ and $`q_{\theta 0}`$ output grids on $`[0, 2\pi)`$. |
| `precision_threshold` | `1e-3` | An amplitude whose pybhpt precision estimate exceeds this value is recorded as a "bad amplitude" and tested (Section 4). |

The following constants are fixed in the source code rather than set in the CSV: the resonance tolerance on $`\Omega_\theta/\Omega_r`$ (`1e-10`), the cutoff below which a non-zero frequency is treated as zero (`1e-10`), the significance threshold for bad amplitudes (`1e-5`), and the schedule of geodesic resolutions used for retries (2048, 4096, 8192, 16384).

---

## 4. What happens during a run

**Truncation of the mode sum.** Let a "shell" be the contribution to the flux from a single value of the cutoff index: one value of $`|j|`$, one value of $`|N|`$, or one value of $`\ell`$. The code measures each shell's size by the shell residual $`r_S = \max_{\chi_0}|\Delta J_S| / \max_{\chi_0}|J|`$ of Eq. (B1). It evaluates this for all nine curves (regions I, H and tot, times $`E`$, $`L_z`$ and $`Q`$). An axis is converged when the outermost `*_consecutive` shells all have $`r_S < r_{\rm tol}`$, where $`r_{\rm tol}`$ is `target_fractional_accuracy`, and the shells are decreasing in size. The search proceeds as follows. For $`\ell_{\max} = 2, 3, \dots`$, it first converges $`j_{\max}`$ and then $`N_{\max}`$. If $`N_{\max}`$ changed, it rechecks $`j_{\max}`$. It then tests whether the last $`\ell`$ shells have converged and stops as soon as they have. Every $`m`$ with $`-\ell \le m \le \ell`$ is always included.

**Convergence of the coefficients.** Once the converged cutoffs $`(\ell_{\max}, N_{\max}, j_{\max})`$ are known, the code varies one cutoff at a time, from its smallest value up to the converged value, holding the other two fixed at their converged values. At each step it records $`\mathcal{C}^{\max}_J`$ for all nine curves:

- **$`N`$ sweep:** families with $`|N| \le N_{\rm cut}`$, for $`N_{\rm cut} = 0, \dots, N_{\max}`$.
- **$`\ell`$ sweep:** families with $`2 \le \ell \le \ell_{\rm cut}`$, for $`\ell_{\rm cut} = 2, \dots, \ell_{\max}`$.
- **$`j`$ sweep:** degenerate modes with $`|j| \le j_{\rm cut}`$ in every family, for $`j_{\rm cut} = 0, \dots, j_{\max}`$.

**Amplitude precision** (Eqs. B2–B3). pybhpt returns a precision estimate for every Teukolsky amplitude. Every amplitude whose estimate exceeds `precision_threshold`, or is not finite, is recorded. After convergence, the code removes each such amplitude from the sum, one at a time, and computes the resulting change in the coherent flux, $`\max|\Delta J| / \max|J|`$. It then removes all of them together and computes the same quantity. If any of these changes is at least $`10^{-5}`$, the code restarts the entire computation with the next larger `nsamples_geo` (2048, 4096, 8192, 16384). If changes of that size remain at 16384, the run fails.

**Progress messages** are printed to standard output, with prefixes such as `[adaptive j]`, `[adaptive N]`, `[adaptive ell]` and `[precision postprocess]`. The resonant semi-latus rectum is printed on a line of the form `ISCO=…, p_bracket=[…], p_res=…`. At the end of a run the code prints the converged cutoffs and $`\mathcal{C}^{\max}`$ for the total fluxes.

---

## 5. Output files

All outputs for a row are written to `<output_dir>/<run_name>/`. Throughout, `I` = flux to infinity, `H` = flux through the horizon, and `tot` = `I` + `H`. `E`, `Lz` and `Q` denote $`\dot E`$, $`\dot L_z`$ and $`\dot Q`$.

| File | Contents |
|---|---|
| `coefficients_summary.txt` | The maximum resonance coefficient $`\mathcal{C}^{\max}_J`$ for each region and quantity (dimensionless, 9 rows). |
| `coefficients_chi0.csv` | $`\mathcal{C}_J(\chi_0)`$ on the uniform $`\chi_0`$ grid. Columns: `chi0, I_E, I_Lz, I_Q, H_E, H_Lz, H_Q, tot_E, tot_Lz, tot_Q`. |
| `coefficients_qtheta0.csv` | The same quantity on the uniform $`q_{\theta 0}`$ grid (first column `qtheta0`). |
| `coherent_flux_chi0.csv` | The coherent flux $`J(\chi_0)`$, including all diagonal and cross terms. Columns: `chi0, I_E_flux, …, tot_Q_flux`. |
| `coherent_flux_qtheta0.csv` | The same quantity on the uniform $`q_{\theta 0}`$ grid. |
| `flux_fourier_coefficients_qtheta0.csv` | Complex Fourier coefficients $`F_s`$ of the coherent flux in $`q_{\theta 0}`$, for harmonics $`s \ge 0`$. Columns: `s, I_E_Re, I_E_Im, …, tot_Q_Re, tot_Q_Im`. |
| `coefficients_chi0.png`, `coefficients_qtheta0.png` | Plots of the total (`tot`) coefficients $`\mathcal{C}_E`$, $`\mathcal{C}_{L_z}`$ and $`\mathcal{C}_Q`$ against the phase. |
| `coefficient_convergence.csv` | The three sweeps of Section 4. Columns: `axis` (`j`, `N` or `ell`), `index` (the value of the swept cutoff), `ell_max`, `Nmax` and `jmax` (the cutoffs used for that point), and `Cmax_I_E, …, Cmax_tot_Q` (the nine values of $`\mathcal{C}^{\max}`$). |
| `coefficient_convergence.png` | Plot of `coefficient_convergence.csv` for the total flux. There is one column for each swept cutoff. The top row shows $`\mathcal{C}^{\max}`$ for $`E`$, $`L_z`$ and $`Q`$. The bottom row shows the relative difference $`\lvert\mathcal{C}^{\max} - \mathcal{C}^{\max}_{\rm final}\rvert/\mathcal{C}^{\max}_{\rm final}`$ on a logarithmic scale, where $`\mathcal{C}^{\max}_{\rm final}`$ is the value at the converged cutoff. |
| `truncation_convergence.csv` | Every convergence test performed during the search. Each row has `axis` (`j`, `N` or `ell`), the cutoff tested (`index`), the current `ell_max`, `Nmax` and `jmax`, the fractional size of the outermost shell for each of the nine curves (`frac_*`), and whether the test passed. `inf` means that fewer shells than `*_consecutive` existed at that point. |
| `mode_truncation_error.log` | Estimate of the error from truncating the mode sum. For each axis (`j`, `N`, `ell`) and curve it lists the size of the last retained shell (`abs_flux_tail`), that size relative to the flux (`frac_flux_tail`), and the change in $`\mathcal{C}^{\max}`$ when that shell is omitted (`coefficient_shift`). `combined_conservative` is the sum of the three axes.|
| `bad_amplitudes.log` | One line per amplitude whose precision estimate is poor: `region` (`Up` = pybhpt's amplitude for the flux to infinity, `In` = its amplitude for the flux through the horizon), $`\ell, m, N, k, n`$, the precision estimate, $`\lvert Z\rvert`$, the change in the flux when the amplitude is removed, and `PASS`/`FLAG`. The final block gives the result of removing all of them together. Note that pybhpt's `Up`/`In` labels are not the superscripts on $`Z`$ in Eqs. (16)–(21) of the paper. |
| `computation_failure.log` | Written when the calculation or output step raises an error after the run directory has been created. It contains the exception, the configuration, and the traceback. |

Check the terminal output for input errors that occur before the run directory is created.

**Units.** The resonance coefficients are dimensionless. The fluxes and $`F_s`$ use geometric units $`G = c = M = 1`$.

---

## 6. Data from the paper

The bundled CSV contains the authors’ peak-to-trough flux variations from the four comparison tables. [CSV data](data/peak_to_trough_flux_variations.csv) · [Data documentation](data/README.md)

---

## 7. Citation

If you use this code or the data, please cite the paper and record the software release or commit used in your analysis.

```bibtex
@article{Levati:2026resflux,
  author        = {Levati, Edoardo and Keeble, Lennox S. and C{\'a}rdenas-Avenda{\~n}o, Alejandro},
  title         = {A Systematic Study of Resonance-Driven Flux Modifications in Extreme-Mass-Ratio Inspirals},
  eprint        = {2609.25392},
  archivePrefix = {arXiv},
  primaryClass  = {gr-qc},
  year          = {2026}
  
}

@software{Levati:2026TeukResCoeffs,
  author    = {Levati, Edoardo and Keeble, Lennox S. and C{\'a}rdenas-Avenda{\~n}o, Alejandro},
  title     = {{TeukResCoeffs: compute phase-dependent gravitational-wave fluxes and resonance coefficients for extreme-mass-ratio inspirals around Kerr black holes}},
  year      = {2026}
}
```


## 8. License

Copyright (C) 2026 Edoardo Levati, Lennox S. Keeble, and Alejandro Cárdenas-Avendaño.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version (SPDX: `GPL-3.0-or-later`). It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See `LICENSE` for the full text.

## 9. Contact

Edoardo Levati (levae25@wfu.edu), Department of Physics, Wake Forest University. Once the repository is public, you can also open a [GitHub issue](https://github.com/RelAstroWFU/EMRI-TeukResCoeffs/issues).
