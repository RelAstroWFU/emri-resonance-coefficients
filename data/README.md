# Peak-to-trough variations of resonant fluxes

E. Levati, L. S. Keeble, and A. Cárdenas-Avendaño computed the variations in the four comparison tables of *A Systematic Study of Resonance-Driven Flux Modifications in Extreme-Mass-Ratio Inspirals*. The tables use orbital configurations studied by [Flanagan, Hughes, and Ruangsri (2014)](https://doi.org/10.1103/PhysRevD.89.084028)

## File layout

The file is UTF-8, comma-delimited, with one header row and 16 data rows. Each row describes one orbit and gives nine dimensionless peak-to-trough flux variations, $\Delta_i^\sigma$, over the relative orbital phase. The variations are stored as fractions in scientific notation. Multiply by 100 to express them as percentages.

All four tables use black-hole spin $a=0.90$. Within each table, the rows follow the original resonance order of 3:1, 2:1, 3:2, and 4:3.

| `source_table` (LaTeX label) | `ecc` | `xI` | `theta_min_deg` |
|---|---:|---:|---:|
| `tab:fhr_comparison_1` | 0.3 | 0.34202 | 20 |
| `tab:fhr_comparison_2` | 0.3 | 0.93969 | 70 |
| `tab:fhr_comparison_3` | 0.7 | 0.34202 | 20 |
| `tab:fhr_comparison_4` | 0.7 | 0.93969 | 70 |

## Columns

| Column | Meaning |
|---|---|
| `source_table` | Label of the source table. Together with `beta_theta` and `beta_r`, this identifies a unique row. |
| `a` | Dimensionless spin of the primary black hole. |
| `ecc` | Orbital eccentricity $e$. |
| `xI` | Dimensionless inclination parameter $x_I$, rounded as in the tables. |
| `theta_min_deg` | Minimum polar angle in degrees in the convention of Flanagan, Hughes, and Ruangsri. For these prograde orbits, $x_I=\sin\theta_{\min}$. |
| `beta_theta`, `beta_r` | Polar and radial resonance integers, respectively, with $\Omega_\theta/\Omega_r=\beta_\theta/\beta_r$. |
| `p_over_M` | Resonant semi-latus rectum $p/M$ in units of the black-hole mass. |
| `delta_H_E`, `delta_H_Lz`, `delta_H_Q` | Variations in the fluxes through the horizon for energy, axial angular momentum, and Carter constant, respectively. |
| `delta_I_E`, `delta_I_Lz`, `delta_I_Q` | Variations in the fluxes to infinity for the same three quantities. |
| `delta_tot_E`, `delta_tot_Lz`, `delta_tot_Q` | Variations in the total fluxes. For each quantity the horizon and infinity fluxes are added before the peak-to-trough variation is measured. |

## Read one orbit in Python

Run this example from the directory containing the CSV. It reads the 3:2 orbit at $e=0.3$ and $\theta_{\min}=70^\circ$ and converts its total energy-flux variation to a percentage.

```python
import csv

with open("peak_to_trough_flux_variations.csv", encoding="utf-8", newline="") as f:
    orbit = next(
        row for row in csv.DictReader(f)
        if row["source_table"] == "tab:fhr_comparison_2"
        and (int(row["beta_theta"]), int(row["beta_r"])) == (3, 2)
    )

print(orbit["p_over_M"])                           # 5.34138
print(f"{100 * float(orbit['delta_tot_E']):.3f}%")  # 0.045%
```
