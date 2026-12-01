from __future__ import annotations
import argparse
import csv
import math
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from joblib import Parallel, delayed
plt.rcParams.update({
    "font.size": 18,
    "axes.labelsize": 18,
    "legend.fontsize": 18,
})
n_lines = 6
cmap = matplotlib.colormaps["plasma"]
colors = cmap(np.linspace(0, 1, n_lines))
from pybhpt.geo import KerrGeodesic, kerr_fundamental_frequencies
from pybhpt.teuk import TeukolskyMode
from scipy.optimize import brentq

Array = npt.NDArray[np.float64]
ComplexArray = npt.NDArray[np.complex128]
FLUX_REGIONS = ("I", "H")
FLUX_QUANTITIES = ("E", "Lz", "Q")
PHASE_INTERPOLATION_SAMPLES = 16385
RESONANCE_TOLERANCE = 1.0e-10
FREQUENCY_CUTOFF = 1.0e-10
PRECISION_THRESHOLD = 1.0e-3
RELEVANCE_TOLERANCE = 1.0e-5
GEO_RETRY_NSAMPLES = (2048, 4096, 8192, 16384)


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def paper_x(theta_min: float) -> float:
    return float(np.sin(theta_min))


def kerr_equatorial_isco_radius(a: float, x: float) -> float:
    if abs(a) > 1.0:
        raise ValueError("Dimensionless Kerr spin must satisfy |a| <= 1")

    a_abs = abs(float(a))
    z1 = 1.0 + np.cbrt(1.0 - a_abs * a_abs) * (
        np.cbrt(1.0 + a_abs) + np.cbrt(1.0 - a_abs)
    )
    z2 = math.sqrt(3.0 * a_abs * a_abs + z1 * z1)
    root = math.sqrt(max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)))

    orientation = 1.0 if a * x >= 0.0 else -1.0
    return float(3.0 + z2 - orientation * root)


def solve_resonant_p(
    a: float,
    e: float,
    theta_min: float,
    beta_theta: int,
    beta_r: int,
    *,
    p_max: float = 30.0,
    bracket_scan_points: int = 512,
    xtol: float = 5.0e-14,
) -> float:
    if beta_theta <= 0 or beta_r <= 0 or math.gcd(beta_theta, beta_r) != 1:
        raise ValueError("beta_theta and beta_r must be positive and coprime")
    if p_max <= 0.0:
        raise ValueError("p_max must be positive")
    if bracket_scan_points < 16:
        raise ValueError("bracket_scan_points must be at least 16")

    x = paper_x(theta_min)
    target = beta_theta / beta_r
    p_isco = kerr_equatorial_isco_radius(abs(a), 1.0)
    p_min = p_isco * (1.0 + 1.0e-6)

    if p_max <= p_min:
        raise ValueError(
            f"p_max={p_max:g} must exceed the automatic ISCO-based "
            f"lower search bound p_min={p_min:.12g}"
        )

    def residual(p: float) -> float:
        omega_r, omega_theta, _ = kerr_fundamental_frequencies(a, p, e, x)
        omega_r = float(omega_r)
        omega_theta = float(omega_theta)
        if not np.isfinite(omega_r) or not np.isfinite(omega_theta) or omega_r <= 0.0:
            raise ValueError("Invalid or unstable bound-orbit frequency")
        return float(omega_theta / omega_r - target)

    p_grid = np.linspace(p_min, float(p_max), bracket_scan_points)
    valid_points: list[tuple[float, float]] = []

    for p_trial in p_grid:
        try:
            f_trial = residual(float(p_trial))
        except Exception:
            continue
        if np.isfinite(f_trial):
            valid_points.append((float(p_trial), float(f_trial)))

    if not valid_points:
        raise RuntimeError(
            "Could not evaluate any valid bound-orbit frequencies between "
            f"the ISCO-based lower bound {p_min:.6g} and p_max={p_max:.6g}."
        )

    for p_trial, f_trial in valid_points:
        if abs(f_trial) <= 1.0e-14:
            return p_trial

    for (p_left, f_left), (p_right, f_right) in zip(valid_points[:-1], valid_points[1:]):
        if f_left * f_right < 0.0:
            root = float(brentq(residual, p_left, p_right, xtol=xtol))
            print(
                f"ISCO={p_isco:.12g}, "
                f"p_bracket=[{p_left:.12g}, {p_right:.12g}], "
                f"p_res={root:.12g}",
                flush=True,
            )
            return root

    f_first = valid_points[0][1]
    f_last = valid_points[-1][1]
    raise RuntimeError(
        "No resonance was bracketed automatically. "
        f"Scanned valid p from {valid_points[0][0]:.6g} to "
        f"{valid_points[-1][0]:.6g} (p_max={p_max:.6g}); "
        f"residual changed from {f_first:.6e} to {f_last:.6e}. "
        "Increase p_max if the requested resonance lies farther out."
    )


def _extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    if b == 0:
        return abs(a), 1 if a >= 0 else -1, 0
    g, x1, y1 = _extended_gcd(b, a % b)
    return g, y1, x1 - (a // b) * y1


def degenerate_pairs(
    beta_theta: int,
    beta_r: int,
    N: int,
    j_values: Iterable[int],
) -> list[tuple[int, int]]:
    g, u, v = _extended_gcd(beta_theta, beta_r)
    if N % g:
        raise ValueError("No integer (k,n) pairs exist for the requested N")

    k0 = u * (N // g)
    n0 = v * (N // g)

    shift = int(round(-k0 / beta_r))
    k0 += beta_r * shift
    n0 -= beta_theta * shift

    return [
        (k0 + beta_r * int(j), n0 - beta_theta * int(j))
        for j in j_values
    ]


def chi0_to_qtheta0(
    geo: KerrGeodesic,
    chi0: float | npt.ArrayLike,
    *,
    interpolation_samples: int = 16385,
) -> float | Array:
    if interpolation_samples < 1025:
        raise ValueError("interpolation_samples should be at least 1025")

    scalar = np.ndim(chi0) == 0
    target_input = np.atleast_1d(np.asarray(chi0, dtype=float))
    upsilon_theta = float(geo.minofrequencies[2])
    lambda_period = 2.0 * math.pi / upsilon_theta

    lambda_grid = np.linspace(0.0, lambda_period, interpolation_samples)
    chi_grid = np.unwrap(np.asarray(geo.psi_polar(lambda_grid), dtype=float))

    target = np.mod(target_input, 2.0 * math.pi)
    at_right_endpoint = np.isclose(target, 0.0, atol=1.0e-14) & (target_input > 0.0)
    target = np.where(at_right_endpoint, 2.0 * math.pi, target)

    lambda_argument = np.interp(target, chi_grid, lambda_grid)
    qtheta0 = -upsilon_theta * lambda_argument
    return float(qtheta0[0]) if scalar else qtheta0


def qtheta0_average_weights(geo: KerrGeodesic, chi0: npt.ArrayLike) -> Array:
    z_plus, z_minus = map(float, geo.polarroots)
    chi = np.asarray(chi0, dtype=float)
    weights = 1.0 / np.sqrt(z_plus * z_plus - (z_minus * np.cos(chi)) ** 2)
    return np.asarray(weights / np.sum(weights), dtype=float)


def _phase_average(values: Array, weights: npt.ArrayLike | None) -> float:
    if weights is None:
        return float(np.mean(values))
    w = np.asarray(weights, dtype=float)
    if w.shape != values.shape:
        raise ValueError("weights must have the same shape as the flux samples")
    return float(np.sum(w * values))


def fractional_variation(
    flux: npt.ArrayLike, weights: npt.ArrayLike | None = None
) -> float:
    values = np.asarray(flux, dtype=float)
    if values.ndim != 1:
        raise ValueError("flux must be one-dimensional")
    if not np.all(np.isfinite(values)):
        raise ValueError("Cannot compute variation from non-finite flux values")

    mean = _phase_average(values, weights)
    if mean == 0.0:
        return float("nan")
    return float(np.max(np.abs(values - mean))) / abs(mean)


def empty_flux_sum(nphase: int) -> dict[str, dict[str, Array]]:
    return {
        region: {
            quantity: np.zeros(nphase, dtype=np.float64)
            for quantity in FLUX_QUANTITIES
        }
        for region in FLUX_REGIONS
    }


def add_flux_inplace(
    destination: dict[str, dict[str, Array]],
    source: dict[str, dict[str, Array]],
) -> None:
    for region in FLUX_REGIONS:
        for quantity in FLUX_QUANTITIES:
            destination[region][quantity] += np.asarray(source[region][quantity], dtype=float)


def subtract_fluxes(
    left: dict[str, dict[str, Array]],
    right: dict[str, dict[str, Array]],
) -> dict[str, dict[str, Array]]:
    return {
        region: {
            quantity: np.asarray(left[region][quantity], dtype=float)
            - np.asarray(right[region][quantity], dtype=float)
            for quantity in FLUX_QUANTITIES
        }
        for region in FLUX_REGIONS
    }


def family_fourier_coefficients(
    k: npt.ArrayLike,
    amplitudes: npt.ArrayLike,
    M: npt.ArrayLike,
    *,
    c: float,
    m: int,
    omega: float,
) -> dict[str, dict[int, complex]]:
    kvals = np.asarray(k, dtype=np.int64)
    z = np.asarray(amplitudes, dtype=np.complex128)
    mvals = np.asarray(M, dtype=float)
    if not (kvals.ndim == z.ndim == mvals.ndim == 1):
        raise ValueError("k, amplitudes, and M must be one-dimensional")
    if not (len(kvals) == len(z) == len(mvals)):
        raise ValueError("k, amplitudes, and M must have equal length")

    out: dict[str, dict[int, complex]] = {q: {} for q in FLUX_QUANTITIES}
    for i in range(len(z)):
        for j in range(len(z)):
            s = int(kvals[i] - kvals[j])
            product = z[i] * np.conjugate(z[j])
            evalue = c * product
            out["E"][s] = out["E"].get(s, 0.0j) + evalue
            out["Lz"][s] = out["Lz"].get(s, 0.0j) + (m / omega) * evalue
            qvalue = (c / omega) * (mvals[i] + mvals[j]) * product
            out["Q"][s] = out["Q"].get(s, 0.0j) + qvalue
    return out


def evaluate_fourier_series(
    coefficients: dict[int, complex], qtheta0: npt.ArrayLike
) -> Array:
    q = np.asarray(qtheta0, dtype=float)
    values = np.zeros(q.shape, dtype=np.complex128)
    for s, coefficient in coefficients.items():
        values += coefficient * np.exp(1j * s * q)
    return np.asarray(values.real, dtype=float)


def total_fourier_series(
    family_results: Sequence["FamilyResult"],
) -> dict[str, dict[str, dict[int, complex]]]:
    solved = [
        fr.family for fr in family_results
        if fr.status == "solved" and fr.family is not None
    ]
    if not solved:
        raise ValueError("No solved families to build the qtheta0 Fourier series")
    D = max(int(np.ptp(np.asarray(fam.k, dtype=np.int64))) for fam in solved)
    size = 2 * D + 1
    sums = {
        region: {q: np.zeros(size, dtype=np.complex128) for q in FLUX_QUANTITIES}
        for region in FLUX_REGIONS
    }

    def _bin(index: npt.NDArray[np.int64], values: ComplexArray) -> ComplexArray:
        return (
            np.bincount(index, weights=values.real, minlength=size)
            + 1j * np.bincount(index, weights=values.imag, minlength=size)
        )

    for fam in solved:
        k = np.asarray(fam.k, dtype=np.int64)
        index = (k[:, None] - k[None, :]).ravel() + D
        mvals = np.asarray(fam.M_mkn, dtype=float)
        msum = (mvals[:, None] + mvals[None, :]).ravel()
        for region, z, c in (
            ("I", fam.z_up, fam.c_infinity),
            ("H", fam.z_in, fam.c_horizon),
        ):
            zz = np.asarray(z, dtype=np.complex128)
            product = np.outer(zz, np.conjugate(zz)).ravel()
            evalue = c * product
            sums[region]["E"] += _bin(index, evalue)
            sums[region]["Lz"] += _bin(index, (fam.m / fam.omega) * evalue)
            sums[region]["Q"] += _bin(index, (c / fam.omega) * msum * product)

    return {
        region: {
            q: {i - D: complex(v) for i, v in enumerate(sums[region][q]) if v != 0.0}
            for q in FLUX_QUANTITIES
        }
        for region in FLUX_REGIONS
    }


def coherent_flux_on_qtheta0_grid(
    family_results: Sequence["FamilyResult"], nphase: int
) -> tuple[
    Array,
    dict[str, dict[str, Array]],
    dict[str, dict[str, dict[int, complex]]],
]:
    qtheta0 = np.linspace(0.0, 2.0 * np.pi, nphase, endpoint=False, dtype=np.float64)
    series = total_fourier_series(family_results)
    series["tot"] = {
        q: {
            s: series["I"][q].get(s, 0j) + series["H"][q].get(s, 0j)
            for s in set(series["I"][q]) | set(series["H"][q])
        }
        for q in FLUX_QUANTITIES
    }
    flux = {
        region: {
            q: evaluate_fourier_series(series[region][q], qtheta0)
            for q in FLUX_QUANTITIES
        }
        for region in FLUX_REGIONS
    }
    flux["tot"] = {q: flux["I"][q] + flux["H"][q] for q in FLUX_QUANTITIES}
    return qtheta0, flux, series


# -----------------------------------------------------------------------------
# Results and diagnostics
# -----------------------------------------------------------------------------

class StationaryDCFamilyError(RuntimeError):
    pass


class NearZeroNonDCFrequencyError(RuntimeError):
    def __init__(self, *, ell: int, m: int, N: int, omega: float, frequency_cutoff: float) -> None:
        self.ell = int(ell)
        self.m = int(m)
        self.N = int(N)
        self.omega = float(omega)
        self.frequency_cutoff = float(frequency_cutoff)
        super().__init__(
            "Non-DC family lies below frequency cutoff: "
            f"(ell,m,N)=({ell},{m},{N}), omega={omega:.16e}, "
            f"cutoff={frequency_cutoff:.3e}"
        )


@dataclass(frozen=True)
class FamilyIssue:
    ell: int
    m: int
    N: int
    status: str
    omega: float | None = None
    message: str | None = None


@dataclass(frozen=True)
class AmplitudePrecisionIssue:
    ell: int
    m: int
    N: int
    k: int
    n: int
    region: str
    precision: float
    amplitude: float
    relative_amplitude: float
    significant: bool
    action: str
    relevance_delta: float = float("nan")
    initial_precision: float = float("nan")
    nsamples_used: int = 0


@dataclass(frozen=True)
class FamilyResult:
    ell: int
    m: int
    N: int
    status: str
    flux: dict[str, dict[str, Array]] | None = None
    omega: float | None = None
    message: str | None = None
    precision_issues: tuple[AmplitudePrecisionIssue, ...] = ()
    retry_notes: tuple[str, ...] = ()
    family: "ResonantModeFamily | None" = None
    qtheta0: Array | None = None


@dataclass(frozen=True)
class TruncationEstimate:
    axis: str
    region: str
    quantity: str
    absolute_flux_tail: float
    fractional_flux_tail: float
    coefficient_shift: float


@dataclass(frozen=True)
class ResonanceDiagnostics:
    requested_families: int
    solved_families: int
    dc_families_skipped: int
    non_dc_families_dropped: int
    failed_families: int
    dropped_non_dc: tuple[FamilyIssue, ...]
    failures: tuple[FamilyIssue, ...]
    ell_max: int
    Nmax: int
    j_min: int
    j_max: int
    frequency_cutoff: float
    resonance_tolerance: float
    nsamples_geo: int
    nworkers: int
    frequency_sector: str
    included_families: int
    excluded_conjugate_families: int
    significant_questionable_up: int
    irrelevant_questionable_up: int
    significant_questionable_in: int
    irrelevant_questionable_in: int
    precision_issues: tuple[AmplitudePrecisionIssue, ...]

    @property
    def all_non_dc_families_solved(self) -> bool:
        return self.non_dc_families_dropped == 0 and self.failed_families == 0


@dataclass(frozen=True)
class ResonanceResult:
    coefficients: dict[str, Array]
    coherent_flux: dict[str, dict[str, Array]]
    chi0: Array
    resonant_p: float
    diagnostics: ResonanceDiagnostics
    truncation_estimates: tuple[TruncationEstimate, ...] = ()
    family_results: tuple[FamilyResult, ...] = ()
    combined_bad_delta: float = 0.0
    combined_bad_flag: bool = False
    average_weights: Array | None = None
    qtheta0: Array | None = None
    coherent_flux_qtheta0: dict[str, dict[str, Array]] | None = None
    flux_fourier_qtheta0: dict[str, dict[str, dict[int, complex]]] | None = None
    coefficient_convergence: tuple["CoefficientConvergenceRecord", ...] = ()


# -----------------------------------------------------------------------------
# One resonant family: all degenerate amplitudes are solved and summed
# -----------------------------------------------------------------------------

def teukolsky_horizon_amplitude(
    a: float,
    m: int,
    omega: float,
    eigenvalue: float,
) -> float:
    aw = a * omega
    return float(
        ((eigenvalue + 2.0) ** 2 + 4.0 * m * aw - (2.0 * aw) ** 2)
        * (eigenvalue**2 + 36.0 * m * aw - (6.0 * aw) ** 2)
        + (2.0 * eigenvalue + 3.0) * (96.0 * aw**2 - 48.0 * m * aw)
        + (12.0 * omega) ** 2 * (1.0 - a * a)
    )


def teukolsky_horizon_alpha(
    a: float,
    ell: int,
    m: int,
    omega: float,
    eigenvalue: float,
) -> float:
    r_plus = 1.0 + np.sqrt(1.0 - a * a)
    p_m = omega - m * a / (2.0 * r_plus)
    epsilon = (r_plus - 1.0) / (4.0 * r_plus)

    A_lm = teukolsky_horizon_amplitude(a, m, omega, eigenvalue)

    return float(
        256.0
        * (2.0 * r_plus) ** 5
        * p_m
        * (p_m * p_m + 4.0 * epsilon * epsilon)
        * (p_m * p_m + 16.0 * epsilon * epsilon)
        * omega**3
        / A_lm
    )


@dataclass(frozen=True)
class ResonantModeFamily:
    ell: int
    m: int
    N: int
    k: npt.NDArray[np.int64]
    n: npt.NDArray[np.int64]
    omega: float
    z_up: ComplexArray
    z_in: ComplexArray
    precision_up: Array
    precision_in: Array
    M_mkn: Array
    c_infinity: float
    c_horizon: float
    precision_issues: tuple[AmplitudePrecisionIssue, ...]

    @classmethod
    def solve(
        cls,
        geo: KerrGeodesic,
        ell: int,
        m: int,
        N: int,
        beta_theta: int,
        beta_r: int,
        *,
        j_min: int,
        j_max: int,
        resonance_tolerance: float,
        frequency_cutoff: float,
        precision_threshold: float,
        nsamples_geo: int = 1024,
    ) -> "ResonantModeFamily":
        omega_r, omega_theta, omega_phi = map(float, geo.frequencies)
        ratio_error = omega_theta / omega_r - beta_theta / beta_r
        if abs(ratio_error) > resonance_tolerance:
            raise ValueError(
                "Orbit is not sufficiently resonant: "
                f"Omega_theta/Omega_r-beta_theta/beta_r={ratio_error:.3e}"
            )

        omega_res = omega_r / beta_r
        omega = m * omega_phi + N * omega_res

        if m == 0 and N == 0:
            raise StationaryDCFamilyError(
                f"Stationary DC family: (ell,m,N)=({ell},0,0)"
            )
        if abs(omega) < frequency_cutoff:
            raise NearZeroNonDCFrequencyError(
                ell=ell,
                m=m,
                N=N,
                omega=omega,
                frequency_cutoff=frequency_cutoff,
            )

        pairs = degenerate_pairs(beta_theta, beta_r, N, range(j_min, j_max + 1))
        if not pairs:
            raise ValueError("The resonant family contains no j modes")
        k_values: list[int] = []
        n_values: list[int] = []
        z_up: list[complex] = []
        z_in: list[complex] = []
        mode_omegas: list[float] = []

        solved_modes: list[TeukolskyMode] = []
        precision_up_values: list[float] = []
        precision_in_values: list[float] = []

        if not (precision_threshold > 0.0):
            raise ValueError("precision_threshold must be positive")

        for k, n in pairs:
            mode = TeukolskyMode(-2, ell, m, k, n, geo, auto_solve=False)
            mode.solve(geo)

            k_values.append(k)
            n_values.append(n)
            z_up.append(complex(mode.amplitude("Up")))
            z_in.append(complex(mode.amplitude("In")))
            mode_omegas.append(float(mode.frequency))
            solved_modes.append(mode)
            precision_up_values.append(float(mode.precision("Up")))
            precision_in_values.append(float(mode.precision("In")))

        z_up_abs = np.abs(np.asarray(z_up, dtype=np.complex128))
        z_in_abs = np.abs(np.asarray(z_in, dtype=np.complex128))
        maximum_up_amplitude = float(np.max(z_up_abs, initial=0.0))
        maximum_in_amplitude = float(np.max(z_in_abs, initial=0.0))

        best_horizon_mode: TeukolskyMode | None = None
        best_horizon_amplitude = 0.0j
        precision_issues: list[AmplitudePrecisionIssue] = []

        for index, (k, n) in enumerate(pairs):
            amp_up = z_up[index]
            amp_in = z_in[index]
            precision_up = precision_up_values[index]
            precision_in = precision_in_values[index]

            up_has_poor_precision = (
                not np.isfinite(precision_up)
                or precision_up > precision_threshold
            )
            in_has_poor_precision = (
                not np.isfinite(precision_in)
                or precision_in > precision_threshold
            )

            if up_has_poor_precision:
                relative_up = (
                    abs(amp_up) / maximum_up_amplitude
                    if maximum_up_amplitude > 0.0 else 0.0
                )
                precision_issues.append(
                    AmplitudePrecisionIssue(
                        ell=ell, m=m, N=N, k=k, n=n, region="Up",
                        precision=precision_up, amplitude=abs(amp_up),
                        relative_amplitude=relative_up,
                        significant=False,
                        action="unassessed_bad_precision",
                        initial_precision=precision_up,
                        nsamples_used=int(nsamples_geo),
                    )
                )

            if in_has_poor_precision:
                relative_in = (
                    abs(amp_in) / maximum_in_amplitude
                    if maximum_in_amplitude > 0.0 else 0.0
                )
                precision_issues.append(
                    AmplitudePrecisionIssue(
                        ell=ell, m=m, N=N, k=k, n=n, region="In",
                        precision=precision_in, amplitude=abs(amp_in),
                        relative_amplitude=relative_in,
                        significant=False,
                        action="unassessed_bad_precision",
                        initial_precision=precision_in,
                        nsamples_used=int(nsamples_geo),
                    )
                )

            if abs(amp_in) > abs(best_horizon_amplitude):
                best_horizon_amplitude = amp_in
                best_horizon_mode = solved_modes[index]

        k_array = np.asarray(k_values, dtype=np.int64)
        n_array = np.asarray(n_values, dtype=np.int64)
        z_up_array = np.asarray(z_up, dtype=np.complex128)
        z_in_array = np.asarray(z_in, dtype=np.complex128)
        mode_omega_array = np.asarray(mode_omegas, dtype=float)

        scale = max(abs(omega), 1.0)
        spread = float(np.ptp(mode_omega_array))
        max_error = float(np.max(np.abs(mode_omega_array - omega)))
        if spread > resonance_tolerance * scale or max_error > resonance_tolerance * scale:
            raise RuntimeError(
                "Degenerate frequencies disagree: "
                f"(ell,m,N)=({ell},{m},{N}), spread={spread:.3e}, "
                f"max_error={max_error:.3e}"
            )

        c_infinity = 1.0 / (4.0 * math.pi * omega * omega)

        if best_horizon_mode is None or abs(best_horizon_amplitude) == 0.0:
            c_horizon = 0.0
        else:
            alpha_lmN = teukolsky_horizon_alpha(
                geo.a,
                ell,
                m,
                omega,
                float(best_horizon_mode.eigenvalue),
            )
            c_horizon = alpha_lmN / (4.0 * np.pi * omega**2)

        c_r, c_theta, c_phi = map(float, geo.carterfrequencies)
        M_mkn = m * c_phi + k_array * c_theta + n_array * c_r

        upsilon_theta = float(geo.minofrequencies[2])
        L_values = M_mkn - k_array * upsilon_theta
        L_scale = max(1.0, float(np.max(np.abs(L_values))))
        if float(np.ptp(L_values)) > 5.0e-8 * L_scale:
            raise RuntimeError(
                "M_mkn-k*Upsilon_theta is not constant within family "
                f"(ell,m,N)=({ell},{m},{N})"
            )

        return cls(
            ell=ell,
            m=m,
            N=N,
            k=k_array,
            n=n_array,
            omega=float(omega),
            z_up=z_up_array,
            z_in=z_in_array,
            precision_up=np.asarray(precision_up_values, dtype=float),
            precision_in=np.asarray(precision_in_values, dtype=float),
            M_mkn=np.asarray(M_mkn, dtype=float),
            c_infinity=float(c_infinity),
            c_horizon=float(c_horizon),
            precision_issues=tuple(precision_issues),
        )

    def _evaluate_region_from_amplitudes(
        self,
        qtheta0: npt.ArrayLike,
        amplitudes: ComplexArray,
        region: str,
    ) -> dict[str, Array]:
        if region == "Up":
            c = self.c_infinity
        elif region == "In":
            c = self.c_horizon
        else:
            raise ValueError(f"Unknown amplitude region: {region}")

        series = family_fourier_coefficients(
            self.k, amplitudes, self.M_mkn, c=c, m=self.m, omega=self.omega
        )
        return {
            quantity: evaluate_fourier_series(series[quantity], qtheta0)
            for quantity in FLUX_QUANTITIES
        }

    def evaluate_qtheta0(self, qtheta0: npt.ArrayLike) -> dict[str, dict[str, Array]]:
        return {
            "I": self._evaluate_region_from_amplitudes(qtheta0, self.z_up, "Up"),
            "H": self._evaluate_region_from_amplitudes(qtheta0, self.z_in, "In"),
        }


# -----------------------------------------------------------------------------
# Resonant family-level parallel implementation
# Each (ell, m, N) job constructs its own geodesic and phase map.
# -----------------------------------------------------------------------------

def _solve_one_family_original(args: tuple[Any, ...]) -> FamilyResult:
    (
        ell, m, N, a, p, ecc, theta_min, beta_theta, beta_r, chi0,
        j_min, j_max, resonance_tolerance, frequency_cutoff,
        precision_threshold, nsamples_geo,
    ) = args

    try:
        geo = KerrGeodesic(
            a, p, ecc, paper_x(theta_min), nsamples=int(nsamples_geo),
        )
        family = ResonantModeFamily.solve(
            geo,
            ell=ell, m=m, N=N,
            beta_theta=beta_theta, beta_r=beta_r,
            j_min=j_min, j_max=j_max,
            resonance_tolerance=resonance_tolerance,
            frequency_cutoff=frequency_cutoff,
            precision_threshold=precision_threshold,
            nsamples_geo=int(nsamples_geo),
        )

        qtheta0 = np.asarray(
            chi0_to_qtheta0(
                geo, chi0,
                interpolation_samples=PHASE_INTERPOLATION_SAMPLES,
            ),
            dtype=np.float64,
        )

        issues = tuple(
            replace(
                issue,
                significant=False,
                action="unassessed_bad_precision",
                relevance_delta=float("nan"),
                initial_precision=issue.precision,
                nsamples_used=int(nsamples_geo),
            )
            for issue in family.precision_issues
        )
        family = replace(family, precision_issues=issues)

        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            flux = family.evaluate_qtheta0(qtheta0)

        for region in FLUX_REGIONS:
            for quantity in FLUX_QUANTITIES:
                values = np.asarray(flux[region][quantity], dtype=float)
                if not np.all(np.isfinite(values)):
                    raise FloatingPointError(
                        f"Non-finite {region}/{quantity} flux for "
                        f"(ell,m,N)=({ell},{m},{N})"
                    )

        return FamilyResult(
            ell=ell, m=m, N=N, status="solved",
            flux=flux, omega=family.omega,
            precision_issues=family.precision_issues,
            family=family,
            qtheta0=qtheta0,
        )

    except StationaryDCFamilyError as exc:
        return FamilyResult(
            ell=ell, m=m, N=N, status="dc_skipped", message=str(exc),
        )
    except NearZeroNonDCFrequencyError as exc:
        return FamilyResult(
            ell=ell, m=m, N=N, status="near_zero_non_dc_skipped",
            omega=exc.omega, message=str(exc),
        )
    except Exception as exc:
        return FamilyResult(
            ell=ell, m=m, N=N, status="failed",
            message=f"{type(exc).__name__}: {exc}",
        )



# -----------------------------------------------------------------------------
# Truncation, CSV output, plots
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class TruncationRecord:
    axis: str
    index: int
    ell_max: int
    Nmax: int
    jmax: int
    ratio_I_E: float
    ratio_I_Lz: float
    ratio_I_Q: float
    ratio_H_E: float
    ratio_H_Lz: float
    ratio_H_Q: float
    ratio_tot_E: float
    ratio_tot_Lz: float
    ratio_tot_Q: float
    passed: bool


COEFFICIENT_COLUMNS = tuple(
    f"{region}_{quantity}"
    for region in ("I", "H", "tot")
    for quantity in FLUX_QUANTITIES
)


@dataclass(frozen=True)
class CoefficientConvergenceRecord:
    axis: str
    index: int
    ell_max: int
    Nmax: int
    jmax: int
    coefficients: tuple[float, ...]


def _coefficients_from_flux(
    flux: dict[str, dict[str, Array]],
    weights: npt.ArrayLike | None,
) -> tuple[float, ...]:
    values: list[float] = []
    for region in ("I", "H", "tot"):
        for quantity in FLUX_QUANTITIES:
            if region == "tot":
                curve = (
                    np.asarray(flux["I"][quantity], dtype=float)
                    + np.asarray(flux["H"][quantity], dtype=float)
                )
            else:
                curve = np.asarray(flux[region][quantity], dtype=float)
            try:
                values.append(fractional_variation(curve, weights))
            except ValueError:
                values.append(float("nan"))
    return tuple(values)


def _j_truncated_fluxes(
    family_results: Sequence[FamilyResult],
    jmax: int,
    beta_r: int,
    qtheta0: Array,
) -> list[dict[str, dict[str, Array]]]:
    solved = [
        fr.family for fr in family_results
        if fr.status == "solved" and fr.family is not None
    ]
    if not solved:
        raise ValueError("No solved families for the j sweep")
    nmodes = 2 * int(jmax) + 1
    nlev = int(jmax) + 1
    D = 2 * int(jmax) * int(beta_r)
    size = 2 * D + 1
    jabs = np.abs(np.arange(nmodes, dtype=np.int64) - int(jmax))
    level = np.maximum.outer(jabs, jabs).ravel()

    acc = {
        region: {q: np.zeros(nlev * size, dtype=np.complex128) for q in FLUX_QUANTITIES}
        for region in FLUX_REGIONS
    }

    def _bin(index: npt.NDArray[np.int64], values: ComplexArray) -> ComplexArray:
        return (
            np.bincount(index, weights=values.real, minlength=nlev * size)
            + 1j * np.bincount(index, weights=values.imag, minlength=nlev * size)
        )

    for fam in solved:
        k = np.asarray(fam.k, dtype=np.int64)
        if len(k) != nmodes or np.any(np.diff(k) != int(beta_r)):
            raise RuntimeError(
                f"Family (ell,m,N)=({fam.ell},{fam.m},{fam.N}) does not hold the "
                f"modes j=-{jmax}..{jmax} in order (k step must be beta_r={beta_r})"
            )
        index = level * size + (k[:, None] - k[None, :]).ravel() + D
        mvals = np.asarray(fam.M_mkn, dtype=float)
        msum = (mvals[:, None] + mvals[None, :]).ravel()
        for region, z, c in (
            ("I", fam.z_up, fam.c_infinity),
            ("H", fam.z_in, fam.c_horizon),
        ):
            zz = np.asarray(z, dtype=np.complex128)
            product = np.outer(zz, np.conjugate(zz)).ravel()
            evalue = c * product
            acc[region]["E"] += _bin(index, evalue)
            acc[region]["Lz"] += _bin(index, (fam.m / fam.omega) * evalue)
            acc[region]["Q"] += _bin(index, (c / fam.omega) * msum * product)

    s = np.arange(-D, D + 1, dtype=float)
    phase = np.exp(1j * s[:, None] * np.asarray(qtheta0, dtype=float)[None, :])
    curves = {
        region: {
            q: np.real(np.cumsum(acc[region][q].reshape(nlev, size), axis=0) @ phase)
            for q in FLUX_QUANTITIES
        }
        for region in FLUX_REGIONS
    }
    return [
        {
            region: {q: np.asarray(curves[region][q][lev], dtype=float) for q in FLUX_QUANTITIES}
            for region in FLUX_REGIONS
        }
        for lev in range(nlev)
    ]


def _flux_norms(flux: dict[str, dict[str, Array]]) -> Array:
    values: list[float] = []
    for region in ("I", "H", "tot"):
        for quantity in FLUX_QUANTITIES:
            if region == "tot":
                curve = (
                    np.asarray(flux["I"][quantity], dtype=float)
                    + np.asarray(flux["H"][quantity], dtype=float)
                )
            else:
                curve = np.asarray(flux[region][quantity], dtype=float)
            values.append(float(np.max(np.abs(curve), initial=0.0)))
    return np.asarray(values, dtype=float)


def _flux_ratios(
    shell: dict[str, dict[str, Array]],
    total: dict[str, dict[str, Array]],
) -> Array:
    shell_norm = _flux_norms(shell)
    total_norm = _flux_norms(total)
    ratios = np.empty(9, dtype=float)
    for i, (num, den) in enumerate(zip(shell_norm, total_norm)):
        if den > 0.0:
            ratios[i] = num / den
        elif num == 0.0:
            ratios[i] = 0.0
        else:
            ratios[i] = np.inf
    return ratios


def _tail_passes(
    shell_fluxes: Sequence[dict[str, dict[str, Array]]],
    total_flux: dict[str, dict[str, Array]],
    *,
    tolerance: float,
    consecutive: int,
) -> tuple[bool, Array]:
    if len(shell_fluxes) < consecutive:
        return False, np.full(9, np.inf)
    tail = list(shell_fluxes[-consecutive:])
    ratios = np.vstack([_flux_ratios(shell, total_flux) for shell in tail])
    below = bool(np.all(ratios < tolerance))

    first = _flux_norms(tail[0])
    last = _flux_norms(tail[-1])
    ref = _flux_norms(total_flux)
    negligible = np.maximum(first, last) <= tolerance * np.maximum(ref, 1.0e-300)
    decreasing = bool(np.all((first > last) | negligible))
    return below and decreasing, ratios[-1]


def _sum_fluxes(
    fluxes: Iterable[dict[str, dict[str, Array]]],
    nphase: int,
) -> dict[str, dict[str, Array]]:
    total = empty_flux_sum(nphase)
    for flux in fluxes:
        add_flux_inplace(total, flux)
    return total


def _make_truncation_record(
    *, axis: str, index: int, ell_max: int, Nmax: int, jmax: int,
    ratios: Array, passed: bool,
) -> TruncationRecord:
    return TruncationRecord(
        axis=axis, index=index, ell_max=ell_max, Nmax=Nmax, jmax=jmax,
        ratio_I_E=float(ratios[0]), ratio_I_Lz=float(ratios[1]),
        ratio_I_Q=float(ratios[2]), ratio_H_E=float(ratios[3]),
        ratio_H_Lz=float(ratios[4]), ratio_H_Q=float(ratios[5]),
        ratio_tot_E=float(ratios[6]), ratio_tot_Lz=float(ratios[7]),
        ratio_tot_Q=float(ratios[8]), passed=passed,
    )


def adaptive_resonance_coeffs(
    a: float,
    ecc: float,
    theta_min: float,
    beta_theta: int,
    beta_r: int,
    *,
    jmax: int,
    target_fractional_accuracy: float = 1.0e-5,
    ell_limit: int = 100,
    Nmax_limit: int = 1000,
    jmax_limit: int = 30,
    ell_consecutive: int = 2,
    N_consecutive: int = 5,
    j_consecutive: int = 2,
    p_max: float = 30.0,
    nworkers: int = 64,
    nsamples_geo: int = 1024,
    nphase: int = 4096,
    precision_threshold: float = PRECISION_THRESHOLD,
) -> tuple[ResonanceResult, list[TruncationRecord]]:
    if jmax < 1:
        raise ValueError("jmax must be at least 1 so a j-tail difference is defined")
    if jmax_limit < jmax:
        raise ValueError("jmax_limit must be >= the starting jmax")
    if not (0.0 < target_fractional_accuracy < 1.0):
        raise ValueError("target_fractional_accuracy must lie between 0 and 1")
    if precision_threshold <= 0.0:
        raise ValueError("precision_threshold must be positive")
    if ell_limit < 3:
        raise ValueError("ell_limit must be at least 3")
    if Nmax_limit < N_consecutive - 1:
        raise ValueError("Nmax_limit is too small for the requested N buffer")
    if min(ell_consecutive, N_consecutive, j_consecutive) < 1:
        raise ValueError("consecutive-shell counts must be positive")
    if jmax_limit < j_consecutive:
        raise ValueError("jmax_limit is too small for the requested j buffer")
    if nworkers < 1:
        raise ValueError("nworkers must be at least 1")

    chi0 = np.linspace(0.0, 2.0 * np.pi, nphase, endpoint=False, dtype=np.float64)
    p = solve_resonant_p(a, ecc, theta_min, beta_theta, beta_r, p_max=p_max)

    cell_cache: dict[tuple[int, int, int], dict[str, dict[str, Array]]] = {}
    family_cache: dict[tuple[int, int, int, int], FamilyResult] = {}
    records: list[TruncationRecord] = []

    def _raise_failed_family(result: FamilyResult) -> None:
        if result.status == "failed":
            notes = "; ".join(result.retry_notes)
            raise RuntimeError(
                "Resonant family solve failed; refusing to continue with an "
                "incomplete mode sum: "
                f"(ell,m,N)=({result.ell},{result.m},{result.N}): {result.message}. "
                f"Retry history: {notes}"
            )

    def ensure_cells(cells: Iterable[tuple[int, int]], j_cut: int) -> None:
        requested = sorted(set(cells))
        missing_cells = [
            (ell, N) for ell, N in requested if (ell, N, j_cut) not in cell_cache
        ]
        if not missing_cells:
            return

        jobs: list[tuple[Any, ...]] = []
        keys: list[tuple[int, int, int, int]] = []
        for ell, N in missing_cells:
            for m in range(-ell, ell + 1):
                key = (ell, m, N, j_cut)
                if key in family_cache:
                    continue
                keys.append(key)
                jobs.append((
                    ell, m, N, float(a), float(p), float(ecc), float(theta_min),
                    int(beta_theta), int(beta_r), chi0, -int(j_cut), int(j_cut),
                    float(RESONANCE_TOLERANCE), float(FREQUENCY_CUTOFF),
                    float(precision_threshold), int(nsamples_geo),
                ))

        if jobs:
            results = Parallel(n_jobs=min(nworkers, len(jobs)), verbose=0)(
                delayed(_solve_one_family_original)(job) for job in jobs
            )
            for key, result in zip(keys, results):
                _raise_failed_family(result)
                family_cache[key] = result

        for ell, N in missing_cells:
            flux = empty_flux_sum(nphase)
            for m in range(-ell, ell + 1):
                result = family_cache[(ell, m, N, j_cut)]
                _raise_failed_family(result)
                if result.status == "solved":
                    if result.flux is None:
                        raise RuntimeError(
                            f"Solved family ({ell},{m},{N}) returned no flux"
                        )
                    add_flux_inplace(flux, result.flux)
                elif result.status in {"dc_skipped", "near_zero_non_dc_skipped"}:
                    continue
                else:
                    raise RuntimeError(f"Unknown family status: {result.status}")
            cell_cache[(ell, N, j_cut)] = flux

    def current_total(
        ell_max: int, Nmax: int, j_cut: int
    ) -> dict[str, dict[str, Array]]:
        cells = [
            (ell, N)
            for ell in range(2, ell_max + 1)
            for N in range(-Nmax, Nmax + 1)
        ]
        ensure_cells(cells, j_cut)
        return _sum_fluxes(
            (cell_cache[(ell, N, j_cut)] for ell, N in cells), nphase
        )

    def N_shell(
        ell_max: int, absN: int, j_cut: int
    ) -> dict[str, dict[str, Array]]:
        Ns = [0] if absN == 0 else [-absN, absN]
        cells = [(ell, N) for ell in range(2, ell_max + 1) for N in Ns]
        ensure_cells(cells, j_cut)
        return _sum_fluxes(
            (cell_cache[(ell, N, j_cut)] for ell, N in cells), nphase
        )

    def ell_shell(
        ell: int, Nmax: int, j_cut: int
    ) -> dict[str, dict[str, Array]]:
        cells = [(ell, N) for N in range(-Nmax, Nmax + 1)]
        ensure_cells(cells, j_cut)
        return _sum_fluxes(
            (cell_cache[(ell, N, j_cut)] for ell, N in cells), nphase
        )

    def j_shell(
        ell_max: int, Nmax: int, j_cut: int
    ) -> dict[str, dict[str, Array]]:
        if j_cut < 1:
            raise ValueError("j shell requires j_cut >= 1")
        outer = current_total(ell_max, Nmax, j_cut)
        inner = current_total(ell_max, Nmax, j_cut - 1)
        return subtract_fluxes(outer, inner)

    def test_j(ell_max: int, Nmax: int, candidate_j: int) -> tuple[bool, Array]:
        start_j = max(1, candidate_j - j_consecutive + 1)
        shells = [j_shell(ell_max, Nmax, q) for q in range(start_j, candidate_j + 1)]
        total = current_total(ell_max, Nmax, candidate_j)
        passed, ratios = _tail_passes(
            shells, total,
            tolerance=target_fractional_accuracy,
            consecutive=j_consecutive,
        )
        records.append(_make_truncation_record(
            axis="j", index=candidate_j, ell_max=ell_max, Nmax=Nmax,
            jmax=candidate_j, ratios=ratios, passed=passed,
        ))
        print(
            f"[adaptive j] ell_max={ell_max:2d} Nmax={Nmax:3d} "
            f"jmax={candidate_j:3d} max_ratio={np.max(ratios):.3e} "
            f"pass={passed}", flush=True,
        )
        return passed, ratios

    def converge_j(ell_max: int, Nmax: int, start_j: int) -> int:
        candidate_j = max(start_j, j_consecutive)
        while True:
            passed, ratios = test_j(ell_max, Nmax, candidate_j)
            if passed:
                return candidate_j
            if candidate_j >= jmax_limit:
                raise RuntimeError(
                    f"j convergence not reached by jmax_limit={jmax_limit} "
                    f"for ell_max={ell_max}, Nmax={Nmax}; last max fractional "
                    f"shell ratio={np.max(ratios):.3e}."
                )
            candidate_j += 1

    def test_N(ell_max: int, candidate_Nmax: int, j_cut: int) -> tuple[bool, Array]:
        startN = max(0, candidate_Nmax - N_consecutive + 1)
        shells = [N_shell(ell_max, q, j_cut) for q in range(startN, candidate_Nmax + 1)]
        total = current_total(ell_max, candidate_Nmax, j_cut)
        passed, ratios = _tail_passes(
            shells, total,
            tolerance=target_fractional_accuracy,
            consecutive=N_consecutive,
        )
        records.append(_make_truncation_record(
            axis="N", index=candidate_Nmax, ell_max=ell_max,
            Nmax=candidate_Nmax, jmax=j_cut, ratios=ratios, passed=passed,
        ))
        if passed:
            print(
                f"[adaptive N] ell_max={ell_max:2d} Nmax={candidate_Nmax:3d} "
                f"jmax={j_cut:3d} max_ratio={np.max(ratios):.3e} pass=True",
                flush=True,
            )
        return passed, ratios

    def converge_N(ell_max: int, start_Nmax: int, j_cut: int) -> int:
        candidate = start_Nmax
        while True:
            passed, ratios = test_N(ell_max, candidate, j_cut)
            if passed:
                return candidate
            if candidate >= Nmax_limit:
                raise RuntimeError(
                    f"N convergence not reached by Nmax_limit={Nmax_limit} "
                    f"for ell_max={ell_max}, jmax={j_cut}; last max fractional "
                    f"shell ratio={np.max(ratios):.3e}."
                )

            families_per_absN = 2 * sum(2 * l + 1 for l in range(2, ell_max + 1))
            N_batch = max(1, math.ceil(nworkers / max(1, families_per_absN)))
            batch_end = min(Nmax_limit, candidate + N_batch)
            batch_absNs = list(range(candidate + 1, batch_end + 1))
            ensure_cells(
                (
                    (l, signed_N)
                    for q in batch_absNs
                    for l in range(2, ell_max + 1)
                    for signed_N in (-q, q)
                ),
                j_cut,
            )
            for trial in batch_absNs:
                passed, ratios = test_N(ell_max, trial, j_cut)
                if passed:
                    return trial
            candidate = batch_end

    Nmax = 0
    current_jmax = int(jmax)
    converged_ell: int | None = None

    for ell in range(2, ell_limit + 1):
        while True:
            before_j = current_jmax
            current_jmax = converge_j(ell, Nmax, current_jmax)

            before_N = Nmax
            Nmax = converge_N(ell, Nmax, current_jmax)

            if Nmax != before_N:
                rechecked_j = converge_j(ell, Nmax, current_jmax)
                if rechecked_j != current_jmax:
                    current_jmax = rechecked_j
                    continue
            if current_jmax == before_j or Nmax == before_N:
                break

        total = current_total(ell, Nmax, current_jmax)
        ell_tail_start = max(2, ell - ell_consecutive + 1)
        ell_tail = [
            ell_shell(l, Nmax, current_jmax)
            for l in range(ell_tail_start, ell + 1)
        ]
        ell_pass, ell_ratio = _tail_passes(
            ell_tail, total,
            tolerance=target_fractional_accuracy,
            consecutive=ell_consecutive,
        )
        records.append(_make_truncation_record(
            axis="ell", index=ell, ell_max=ell, Nmax=Nmax,
            jmax=current_jmax, ratios=ell_ratio, passed=ell_pass,
        ))
        print(
            f"[adaptive ell] ell_max={ell:2d} Nmax={Nmax:3d} "
            f"jmax={current_jmax:3d} max_ratio={np.max(ell_ratio):.3e} "
            f"pass={ell_pass}", flush=True,
        )
        if ell_pass:
            converged_ell = ell
            break

    if converged_ell is None:
        raise RuntimeError(
            f"ell convergence not reached by ell_limit={ell_limit}. "
            "Increase ell_limit or relax target_fractional_accuracy."
        )

    flux_sum = current_total(converged_ell, Nmax, current_jmax)
    selected_results = [
        family_cache[(ell, m, N, current_jmax)]
        for ell in range(2, converged_ell + 1)
        for m in range(-ell, ell + 1)
        for N in range(-Nmax, Nmax + 1)
    ]
    for result in selected_results:
        _raise_failed_family(result)

    solved_count = sum(r.status == "solved" for r in selected_results)
    dc_count = sum(r.status == "dc_skipped" for r in selected_results)
    dropped = [
        FamilyIssue(r.ell, r.m, r.N, r.status, r.omega, r.message)
        for r in selected_results if r.status == "near_zero_non_dc_skipped"
    ]
    precision_issues = [issue for r in selected_results for issue in r.precision_issues]

    diagnostics = ResonanceDiagnostics(
        requested_families=len(selected_results), solved_families=solved_count,
        dc_families_skipped=dc_count, non_dc_families_dropped=len(dropped),
        failed_families=0, dropped_non_dc=tuple(dropped), failures=(),
        ell_max=converged_ell, Nmax=Nmax,
        j_min=-current_jmax, j_max=current_jmax,
        frequency_cutoff=FREQUENCY_CUTOFF,
        resonance_tolerance=RESONANCE_TOLERANCE, nsamples_geo=nsamples_geo,
        nworkers=nworkers, frequency_sector="all", included_families=solved_count,
        excluded_conjugate_families=0,
        significant_questionable_up=sum(
            i.region == "Up" and i.significant for i in precision_issues
        ),
        irrelevant_questionable_up=sum(
            i.region == "Up" and not i.significant for i in precision_issues
        ),
        significant_questionable_in=sum(
            i.region == "In" and i.significant for i in precision_issues
        ),
        irrelevant_questionable_in=sum(
            i.region == "In" and not i.significant for i in precision_issues
        ),
        precision_issues=tuple(precision_issues),
    )

    E_inf, Lz_inf, Q_inf = (
        flux_sum["I"]["E"], flux_sum["I"]["Lz"], flux_sum["I"]["Q"]
    )
    E_hor, Lz_hor, Q_hor = (
        flux_sum["H"]["E"], flux_sum["H"]["Lz"], flux_sum["H"]["Q"]
    )
    coherent_flux = {
        "I": {"E": E_inf, "Lz": Lz_inf, "Q": Q_inf},
        "H": {"E": E_hor, "Lz": Lz_hor, "Q": Q_hor},
        "tot": {
            "E": E_inf + E_hor,
            "Lz": Lz_inf + Lz_hor,
            "Q": Q_inf + Q_hor,
        },
    }
    average_weights = qtheta0_average_weights(
        KerrGeodesic(a, p, ecc, paper_x(theta_min), nsamples=int(nsamples_geo)), chi0,
    )
    coefficients = {
        region: np.asarray([
            fractional_variation(coherent_flux[region][q], average_weights)
            for q in FLUX_QUANTITIES
        ]) for region in ("I", "H", "tot")
    }

    coefficient_convergence: list[CoefficientConvergenceRecord] = []

    running = empty_flux_sum(nphase)
    for absN in range(0, Nmax + 1):
        for ell in range(2, converged_ell + 1):
            for N in ([0] if absN == 0 else [-absN, absN]):
                add_flux_inplace(running, cell_cache[(ell, N, current_jmax)])
        coefficient_convergence.append(CoefficientConvergenceRecord(
            axis="N", index=absN, ell_max=converged_ell, Nmax=absN,
            jmax=current_jmax,
            coefficients=_coefficients_from_flux(running, average_weights),
        ))

    running = empty_flux_sum(nphase)
    for ell in range(2, converged_ell + 1):
        for N in range(-Nmax, Nmax + 1):
            add_flux_inplace(running, cell_cache[(ell, N, current_jmax)])
        coefficient_convergence.append(CoefficientConvergenceRecord(
            axis="ell", index=ell, ell_max=ell, Nmax=Nmax, jmax=current_jmax,
            coefficients=_coefficients_from_flux(running, average_weights),
        ))

    solved_qtheta0 = [
        r.qtheta0 for r in selected_results
        if r.status == "solved" and r.qtheta0 is not None
    ]
    qtheta0_chi0 = np.asarray(solved_qtheta0[0], dtype=float)
    qtheta0_spread = max(
        float(np.max(np.abs(np.asarray(q, dtype=float) - qtheta0_chi0)))
        for q in solved_qtheta0
    )
    if qtheta0_spread > 1.0e-12:
        raise RuntimeError(
            f"Solved families disagree on qtheta0(chi0) by {qtheta0_spread:.3e}"
        )
    for jcut, flux_j in enumerate(_j_truncated_fluxes(
        selected_results, current_jmax, beta_r, qtheta0_chi0,
    )):
        coefficient_convergence.append(CoefficientConvergenceRecord(
            axis="j", index=jcut, ell_max=converged_ell, Nmax=Nmax, jmax=jcut,
            coefficients=_coefficients_from_flux(flux_j, average_weights),
        ))

    final_shells = {
        "j": j_shell(converged_ell, Nmax, current_jmax),
        "N": N_shell(converged_ell, Nmax, current_jmax),
        "ell": ell_shell(converged_ell, Nmax, current_jmax),
    }
    truncation_estimates = _build_truncation_estimates(
        coherent_flux, final_shells, average_weights,
    )
    qtheta0, coherent_flux_qtheta0, flux_fourier_qtheta0 = coherent_flux_on_qtheta0_grid(
        selected_results, nphase,
    )

    result = ResonanceResult(
        coefficients=coefficients,
        coherent_flux=coherent_flux,
        chi0=chi0,
        resonant_p=p,
        diagnostics=diagnostics,
        truncation_estimates=truncation_estimates,
        family_results=tuple(selected_results),
        average_weights=average_weights,
        qtheta0=qtheta0,
        coherent_flux_qtheta0=coherent_flux_qtheta0,
        flux_fourier_qtheta0=flux_fourier_qtheta0,
        coefficient_convergence=tuple(coefficient_convergence),
    )
    return result, records

def _global_delta_from_flux_changes(
    reference: dict[str, dict[str, Array]],
    changes: dict[str, dict[str, Array]],
) -> float:
    zero = np.zeros_like(np.asarray(reference["I"]["E"], dtype=float))
    deltas: list[float] = []
    for quantity in FLUX_QUANTITIES:
        dI = np.asarray(changes.get("I", {}).get(quantity, zero), dtype=float)
        dH = np.asarray(changes.get("H", {}).get(quantity, zero), dtype=float)
        for region, delta_curve in (("I", dI), ("H", dH), ("tot", dI + dH)):
            if not np.any(delta_curve):
                continue
            ref = np.asarray(reference[region][quantity], dtype=float)
            denominator = float(np.max(np.abs(ref), initial=0.0))
            numerator = float(np.max(np.abs(delta_curve), initial=0.0))
            if denominator > 0.0:
                deltas.append(numerator / denominator)
            elif numerator == 0.0:
                deltas.append(0.0)
            else:
                deltas.append(float("inf"))
    return float(max(deltas, default=0.0))


def _family_region_exclusion_change(
    family: ResonantModeFamily,
    qtheta0: npt.ArrayLike,
    amp_region: str,
    excluded_indices: Sequence[int],
) -> dict[str, Array]:
    q = np.asarray(qtheta0, dtype=float)
    if amp_region == "Up":
        z = np.asarray(family.z_up, dtype=np.complex128)
        c = float(family.c_infinity)
    elif amp_region == "In":
        z = np.asarray(family.z_in, dtype=np.complex128)
        c = float(family.c_horizon)
    else:
        raise ValueError(f"Unknown amplitude region: {amp_region}")

    excluded = sorted(set(int(i) for i in excluded_indices))
    if not excluded:
        return {quantity: np.zeros_like(q, dtype=float) for quantity in FLUX_QUANTITIES}
    if excluded[0] < 0 or excluded[-1] >= len(z):
        raise IndexError("Excluded amplitude index lies outside the resonant family")

    removed = {
        quantity: np.zeros(q.shape, dtype=np.complex128)
        for quantity in FLUX_QUANTITIES
    }
    excluded_set = set(excluded)
    kvals = np.asarray(family.k, dtype=np.int64)
    mvals = np.asarray(family.M_mkn, dtype=float)
    omega = float(family.omega)

    for i in excluded:
        for j in range(len(z)):
            product = z[i] * np.conjugate(z[j])
            phase = np.exp(1j * int(kvals[i] - kvals[j]) * q)
            evalue = c * product
            removed["E"] += evalue * phase
            removed["Lz"] += (family.m / omega) * evalue * phase
            removed["Q"] += (c / omega) * (mvals[i] + mvals[j]) * product * phase

        for j in range(len(z)):
            if j in excluded_set:
                continue
            product = z[j] * np.conjugate(z[i])
            phase = np.exp(1j * int(kvals[j] - kvals[i]) * q)
            evalue = c * product
            removed["E"] += evalue * phase
            removed["Lz"] += (family.m / omega) * evalue * phase
            removed["Q"] += (c / omega) * (mvals[j] + mvals[i]) * product * phase

    return {
        quantity: -np.asarray(removed[quantity].real, dtype=float)
        for quantity in FLUX_QUANTITIES
    }


def _locate_issue_family_and_index(
    family_lookup: dict[tuple[int, int, int], FamilyResult],
    issue: AmplitudePrecisionIssue,
) -> tuple[FamilyResult, int]:
    key = (issue.ell, issue.m, issue.N)
    family_result = family_lookup.get(key)
    if family_result is None or family_result.status != "solved" or family_result.family is None:
        raise RuntimeError(
            f"Could not locate converged family (ell,m,N)=({issue.ell},{issue.m},{issue.N})"
        )
    family = family_result.family
    matches = np.where((family.k == issue.k) & (family.n == issue.n))[0]
    if len(matches) != 1:
        raise RuntimeError(
            f"Could not uniquely locate bad amplitude "
            f"(ell,m,N,k,n,region)=({issue.ell},{issue.m},{issue.N},"
            f"{issue.k},{issue.n},{issue.region})"
        )
    return family_result, int(matches[0])


def _assess_one_bad_amplitude(
    family: ResonantModeFamily,
    qtheta0: Array,
    issue: AmplitudePrecisionIssue,
    mode_index: int,
    reference_flux: dict[str, dict[str, Array]],
    relevance_tolerance: float,
) -> AmplitudePrecisionIssue:
    region_change = _family_region_exclusion_change(
        family, qtheta0, issue.region, [mode_index]
    )
    flux_region = "I" if issue.region == "Up" else "H"
    delta = _global_delta_from_flux_changes(
        reference_flux, {flux_region: region_change}
    )
    flagged = bool(delta >= relevance_tolerance)
    return replace(
        issue,
        significant=flagged,
        action="FLAG" if flagged else "PASS",
        relevance_delta=delta,
    )


def assess_bad_amplitudes_global(
    result: ResonanceResult,
    *,
    relevance_tolerance: float = RELEVANCE_TOLERANCE,
    nworkers: int | None = None,
) -> ResonanceResult:
    if not (0.0 < relevance_tolerance < 1.0):
        raise ValueError("relevance_tolerance must lie between 0 and 1")
    if nworkers is None:
        nworkers = result.diagnostics.nworkers
    if nworkers < 1:
        raise ValueError("nworkers must be at least 1")

    issues = list(result.diagnostics.precision_issues)
    if not issues:
        diagnostics = replace(
            result.diagnostics,
            significant_questionable_up=0,
            irrelevant_questionable_up=0,
            significant_questionable_in=0,
            irrelevant_questionable_in=0,
        )
        return replace(
            result,
            diagnostics=diagnostics,
            combined_bad_delta=0.0,
            combined_bad_flag=False,
        )

    family_lookup = {
        (fr.ell, fr.m, fr.N): fr
        for fr in result.family_results
        if fr.status == "solved" and fr.family is not None
    }

    individual_jobs: list[
        tuple[ResonantModeFamily, Array, AmplitudePrecisionIssue, int]
    ] = []
    grouped: dict[tuple[int, int, int, str], set[int]] = {}
    for issue in issues:
        family_result, mode_index = _locate_issue_family_and_index(family_lookup, issue)
        family = family_result.family
        assert family is not None
        if family_result.qtheta0 is None:
            raise RuntimeError(
                f"Solved family ({family.ell},{family.m},{family.N}) has no stored qtheta0"
            )

        individual_jobs.append((
            family, family_result.qtheta0, issue, mode_index,
        ))
        grouped.setdefault(
            (issue.ell, issue.m, issue.N, issue.region), set()
        ).add(mode_index)

    individual_workers = min(nworkers, len(individual_jobs))
    print(
        f"[precision postprocess] testing {len(issues)} bad amplitudes individually "
        f"with {individual_workers} worker(s)",
        flush=True,
    )
    updated: list[AmplitudePrecisionIssue] = []
    progress_step = max(100, len(issues) // 20) if len(issues) >= 100 else 0
    individual_batch_size = max(64, 4 * individual_workers)

    with Parallel(n_jobs=individual_workers, verbose=0) as parallel:
        for start in range(0, len(individual_jobs), individual_batch_size):
            batch = individual_jobs[start:start + individual_batch_size]
            assessed = parallel(
                delayed(_assess_one_bad_amplitude)(
                    family, qtheta0, issue, mode_index,
                    result.coherent_flux, relevance_tolerance,
                )
                for family, qtheta0, issue, mode_index in batch
            )
            for issue in assessed:
                updated.append(issue)
                count = len(updated)
                if progress_step and (count % progress_step == 0 or count == len(issues)):
                    print(
                        f"[precision postprocess] individual tests {count}/{len(issues)}",
                        flush=True,
                    )

    combined_changes = {
        region: {
            quantity: np.zeros_like(
                np.asarray(result.coherent_flux[region][quantity], dtype=float)
            )
            for quantity in FLUX_QUANTITIES
        }
        for region in ("I", "H")
    }

    combined_jobs: list[tuple[str, ResonantModeFamily, Array, list[int]]] = []
    for (ell, m, N, amp_region), indices in grouped.items():
        family_result = family_lookup[(ell, m, N)]
        family = family_result.family
        assert family is not None
        if family_result.qtheta0 is None:
            raise RuntimeError(
                f"Solved family ({ell},{m},{N}) has no stored qtheta0"
            )
        combined_jobs.append((
            amp_region, family, family_result.qtheta0, sorted(indices),
        ))

    combined_workers = min(nworkers, len(combined_jobs))
    print(
        f"[precision postprocess] combined exclusion across {len(grouped)} "
        f"affected family/region groups with {combined_workers} worker(s)",
        flush=True,
    )
    combined_batch_size = max(1, 4 * combined_workers)
    combined_progress_step = max(100, len(combined_jobs) // 20) if len(combined_jobs) >= 100 else 0
    with Parallel(n_jobs=combined_workers, verbose=0) as parallel:
        for start in range(0, len(combined_jobs), combined_batch_size):
            batch = combined_jobs[start:start + combined_batch_size]
            changes = parallel(
                delayed(_family_region_exclusion_change)(
                    family, qtheta0, amp_region, indices,
                )
                for amp_region, family, qtheta0, indices in batch
            )
            for count, ((amp_region, _, _, _), change) in enumerate(
                zip(batch, changes), start + 1,
            ):
                flux_region = "I" if amp_region == "Up" else "H"
                for quantity in FLUX_QUANTITIES:
                    combined_changes[flux_region][quantity] += change[quantity]
                if combined_progress_step and (
                    count % combined_progress_step == 0 or count == len(combined_jobs)
                ):
                    print(
                        f"[precision postprocess] combined tests {count}/{len(combined_jobs)}",
                        flush=True,
                    )

    combined_delta = _global_delta_from_flux_changes(
        result.coherent_flux, combined_changes
    )
    combined_flag = bool(combined_delta >= relevance_tolerance)

    diagnostics = replace(
        result.diagnostics,
        significant_questionable_up=sum(i.region == "Up" and i.significant for i in updated),
        irrelevant_questionable_up=sum(i.region == "Up" and not i.significant for i in updated),
        significant_questionable_in=sum(i.region == "In" and i.significant for i in updated),
        irrelevant_questionable_in=sum(i.region == "In" and not i.significant for i in updated),
        precision_issues=tuple(updated),
    )
    return replace(
        result,
        diagnostics=diagnostics,
        combined_bad_delta=float(combined_delta),
        combined_bad_flag=combined_flag,
    )


def _build_truncation_estimates(
    coherent_flux: dict[str, dict[str, Array]],
    shell_fluxes: dict[str, dict[str, dict[str, Array]]],
    average_weights: npt.ArrayLike | None = None,
) -> tuple[TruncationEstimate, ...]:
    estimates: list[TruncationEstimate] = []
    per_axis: dict[tuple[str, str, str], TruncationEstimate] = {}

    for axis, shell in shell_fluxes.items():
        shell_with_total = {
            "I": shell["I"],
            "H": shell["H"],
            "tot": {
                q: np.asarray(shell["I"][q], dtype=float)
                + np.asarray(shell["H"][q], dtype=float)
                for q in FLUX_QUANTITIES
            },
        }
        for region in ("I", "H", "tot"):
            for quantity in FLUX_QUANTITIES:
                total_curve = np.asarray(coherent_flux[region][quantity], dtype=float)
                tail_curve = np.asarray(shell_with_total[region][quantity], dtype=float)
                abs_tail = float(np.max(np.abs(tail_curve), initial=0.0))
                reference = float(np.max(np.abs(total_curve), initial=0.0))
                if reference > 0.0:
                    frac_tail = abs_tail / reference
                elif abs_tail == 0.0:
                    frac_tail = 0.0
                else:
                    frac_tail = float("inf")
                try:
                    coefficient_shift = abs(
                        fractional_variation(total_curve, average_weights)
                        - fractional_variation(total_curve - tail_curve, average_weights)
                    )
                except (ValueError, ZeroDivisionError):
                    coefficient_shift = float("nan")
                item = TruncationEstimate(
                    axis=axis, region=region, quantity=quantity,
                    absolute_flux_tail=abs_tail,
                    fractional_flux_tail=float(frac_tail),
                    coefficient_shift=float(coefficient_shift),
                )
                estimates.append(item)
                per_axis[(axis, region, quantity)] = item

    for region in ("I", "H", "tot"):
        for quantity in FLUX_QUANTITIES:
            parts = [per_axis[(axis, region, quantity)] for axis in ("j", "N", "ell")]
            estimates.append(TruncationEstimate(
                axis="combined_conservative",
                region=region,
                quantity=quantity,
                absolute_flux_tail=float(sum(x.absolute_flux_tail for x in parts)),
                fractional_flux_tail=float(sum(x.fractional_flux_tail for x in parts)),
                coefficient_shift=float(sum(x.coefficient_shift for x in parts)),
            ))
    return tuple(estimates)


def save_mode_truncation_error_log(
    result: ResonanceResult,
    filename: str | Path,
    *,
    target_fractional_accuracy: float,
) -> None:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = result.diagnostics
    with path.open("w") as f:
        f.write("Mode-truncation error estimate\n")
        f.write("=" * 96 + "\n")
        f.write(
            "These are deterministic tail estimates, not statistical standard errors.\n"
        )
        f.write(
            "For each axis, abs_flux_tail=max_chi0 |last retained shell| and "
            "frac_flux_tail=abs_flux_tail/max_chi0|final flux|.\n"
        )
        f.write(
            "coefficient_shift is the absolute change in the reported maximum resonance "
            "coefficient, max_chi0 |C(chi0)| (dimensionless, Eq. 42), when that last shell is omitted.\n"
        )
        f.write(
            "<J> in C is the uniform-qtheta0 (Mino-phase) average, i.e. the "
            "non-resonant flux J^NR of Eq. 42 (no interference terms).\n"
        )
        f.write(
            "combined_conservative is the sum of j, N, ell tail estimates; shell "
            "overlap means it may double-count corner contributions.\n\n"
        )
        f.write(
            f"Converged rectangle: ell_max={d.ell_max}, Nmax={d.Nmax}, "
            f"j=[{d.j_min},{d.j_max}]\n"
        )
        f.write(f"Target fractional accuracy: {target_fractional_accuracy:.6e}\n\n")
        f.write(
            "axis region quantity abs_flux_tail frac_flux_tail coefficient_shift\n"
        )
        f.write("-" * 96 + "\n")
        for item in result.truncation_estimates:
            f.write(
                f"{item.axis:>21s} {item.region:>3s} {item.quantity:>3s} "
                f"{item.absolute_flux_tail:.16e} {item.fractional_flux_tail:.16e} "
                f"{item.coefficient_shift:.16e}\n"
            )


def save_truncation_convergence_csv(
    records: Sequence[TruncationRecord], filename: str | Path
) -> None:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "axis", "index", "ell_max", "Nmax", "jmax",
            "frac_I_E", "frac_I_Lz", "frac_I_Q",
            "frac_H_E", "frac_H_Lz", "frac_H_Q",
            "frac_tot_E", "frac_tot_Lz", "frac_tot_Q", "passed",
        ])
        for r in records:
            writer.writerow([
                r.axis, r.index, r.ell_max, r.Nmax, r.jmax,
                r.ratio_I_E, r.ratio_I_Lz, r.ratio_I_Q,
                r.ratio_H_E, r.ratio_H_Lz, r.ratio_H_Q,
                r.ratio_tot_E, r.ratio_tot_Lz, r.ratio_tot_Q, r.passed,
            ])


def fractional_variation_curve(
    flux: npt.ArrayLike, weights: npt.ArrayLike | None = None
) -> Array:
    values = np.asarray(flux, dtype=float)

    if values.ndim != 1:
        raise ValueError("flux must be a one-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("Cannot compute a variation curve from non-finite values")

    mean = _phase_average(values, weights)

    if mean == 0.0:
        raise ZeroDivisionError("The phase-averaged flux is zero")

    return np.asarray(
        (values - mean) / mean,
        dtype=float,
    )


def _phase_grid_and_flux(
    result: ResonanceResult, phase: str
) -> tuple[Array, dict[str, dict[str, Array]], Array | None]:
    if phase == "chi0":
        return result.chi0, result.coherent_flux, result.average_weights
    if phase == "qtheta0":
        if result.qtheta0 is None or result.coherent_flux_qtheta0 is None:
            raise ValueError("Result carries no qtheta0 curves")
        return result.qtheta0, result.coherent_flux_qtheta0, None
    raise ValueError(f"Unknown phase: {phase}")


def coefficient_variation_curves(
    result: ResonanceResult, phase: str = "chi0",
) -> dict[str, dict[str, Array]]:
    _, flux, weights = _phase_grid_and_flux(result, phase)
    return {
        region: {
            quantity: fractional_variation_curve(flux[region][quantity], weights)
            for quantity in FLUX_QUANTITIES
        }
        for region in ("I", "H", "tot")
    }

def save_coherent_flux_chi0_csv(
    result: ResonanceResult,
    filename: str | Path,
    phase: str = "chi0",
) -> None:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid, flux, _ = _phase_grid_and_flux(result, phase)
    columns = [grid]
    header = [phase]
    for region in ("I", "H", "tot"):
        for quantity in FLUX_QUANTITIES:
            columns.append(np.asarray(flux[region][quantity], dtype=float))
            header.append(f"{region}_{quantity}_flux")
    np.savetxt(
        path, np.column_stack(columns), delimiter=",",
        header=",".join(header), comments="",
    )


def save_coefficients_chi0_csv(
    result: ResonanceResult,
    filename: str | Path,
    phase: str = "chi0",
) -> dict[str, dict[str, Array]]:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    curves = coefficient_variation_curves(result, phase)
    grid, _, _ = _phase_grid_and_flux(result, phase)
    columns = [grid]
    header = [phase]
    for region in ("I", "H", "tot"):
        for quantity in FLUX_QUANTITIES:
            columns.append(curves[region][quantity])
            header.append(f"{region}_{quantity}")
    np.savetxt(
        path, np.column_stack(columns), delimiter=",",
        header=",".join(header), comments="",
    )
    return curves


def save_flux_fourier_coefficients_qtheta0_csv(
    result: ResonanceResult,
    filename: str | Path,
) -> None:
    series = result.flux_fourier_qtheta0
    if series is None:
        raise ValueError("Result carries no qtheta0 Fourier coefficients")
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    s_values = sorted({
        s for region in ("I", "H", "tot") for q in FLUX_QUANTITIES
        for s in series[region][q] if s >= 0
    })
    columns: list[npt.ArrayLike] = [np.asarray(s_values, dtype=float)]
    header = ["s"]
    for region in ("I", "H", "tot"):
        for quantity in FLUX_QUANTITIES:
            values = np.asarray(
                [series[region][quantity].get(s, 0j) for s in s_values],
                dtype=np.complex128,
            )
            columns += [values.real, values.imag]
            header += [f"{region}_{quantity}_Re", f"{region}_{quantity}_Im"]
    np.savetxt(
        path, np.column_stack(columns), delimiter=",",
        header=",".join(header), comments="", fmt="%.17e",
    )


def save_coefficients_plot(
    output_directory: str | Path,
    chi0: npt.ArrayLike,
    coefficients_chi0: dict[str, dict[str, Array]],
    *,
    a: float,
    ecc: float,
    theta_min_deg: float,
    beta_theta: int,
    beta_r: int,
    phase: str = "chi0",
) -> None:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    xlabels = {"chi0": r"$\chi_0$", "qtheta0": r"$q_{\theta 0}$"}

    coeff_E = coefficients_chi0["tot"]["E"]
    coeff_Lz = coefficients_chi0["tot"]["Lz"]
    coeff_Q = coefficients_chi0["tot"]["Q"]

    plt.figure(figsize=(10, 6))
    plt.plot(
        chi0, coeff_E, color=colors[0], linewidth=2, linestyle="-",
        label=r"$\mathcal{E}$",
    )
    plt.plot(
        chi0, coeff_Lz, color=colors[2], linewidth=2, linestyle="--",
        label=r"$\mathcal{L}_z$",
    )
    plt.plot(
        chi0, coeff_Q, color=colors[4], linewidth=2, linestyle="-.",
        label=r"$\mathcal{Q}$",
    )

    plt.xlabel(xlabels[phase])
    plt.ylabel(r"$\mathcal{C}$")
    plt.title(
        rf"{beta_theta}:{beta_r} resonance"
        rf"$\quad a={a},\quad"
        rf"e={ecc},\quad"
        rf"\theta_{{\min}}={theta_min_deg:.0f}^\circ$"
    )
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_directory / f"coefficients_{phase}.png", dpi=200)
    plt.close()


def save_coefficient_convergence_csv(
    result: ResonanceResult, filename: str | Path,
) -> None:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["axis", "index", "ell_max", "Nmax", "jmax"]
            + [f"Cmax_{c}" for c in COEFFICIENT_COLUMNS]
        )
        for r in result.coefficient_convergence:
            writer.writerow(
                [r.axis, r.index, r.ell_max, r.Nmax, r.jmax]
                + [f"{v:.16e}" for v in r.coefficients]
            )


def save_coefficient_convergence_plot(
    output_directory: str | Path,
    result: ResonanceResult,
    *,
    a: float,
    ecc: float,
    theta_min_deg: float,
    beta_theta: int,
    beta_r: int,
) -> None:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    d = result.diagnostics
    columns = (
        ("j", r"$j_{\max}$", rf"$\ell_{{\max}}={d.ell_max},\ N_{{\max}}={d.Nmax}$"),
        ("N", r"$N_{\max}$", rf"$\ell_{{\max}}={d.ell_max},\ j_{{\max}}={d.j_max}$"),
        ("ell", r"$\ell_{\max}$", rf"$N_{{\max}}={d.Nmax},\ j_{{\max}}={d.j_max}$"),
    )
    styles = (
        ("E", colors[0], "-", r"$\mathcal{E}$"),
        ("Lz", colors[2], "--", r"$\mathcal{L}_z$"),
        ("Q", colors[4], "-.", r"$\mathcal{Q}$"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(20, 10), sharex="col")
    for col, (axis, xlabel, held) in enumerate(columns):
        recs = sorted(
            (r for r in result.coefficient_convergence if r.axis == axis),
            key=lambda r: r.index,
        )
        x = np.asarray([r.index for r in recs], dtype=float)
        top, bottom = axes[0, col], axes[1, col]
        for quantity, color, linestyle, label in styles:
            iq = COEFFICIENT_COLUMNS.index(f"tot_{quantity}")
            y = np.asarray([r.coefficients[iq] for r in recs], dtype=float)
            top.plot(
                x, y, color=color, linestyle=linestyle, linewidth=2,
                marker="o", markersize=3, label=label,
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.abs(y[:-1] - y[-1]) / abs(y[-1])
            rel = np.where(rel > 0.0, rel, np.nan)
            bottom.semilogy(
                x[:-1], rel, color=color, linestyle=linestyle, linewidth=2,
                marker="o", markersize=3, label=label,
            )
        top.set_title(held, fontsize=16)
        bottom.set_xlabel(xlabel)
        for ax in (top, bottom):
            ax.grid(True, which="both", alpha=0.3)
    axes[0, 0].set_ylabel(r"$\mathcal{C}^{\max}$")
    axes[1, 0].set_ylabel(
        r"$|\mathcal{C}^{\max}-\mathcal{C}^{\max}_{\rm final}|"
        r"/\mathcal{C}^{\max}_{\rm final}$"
    )
    axes[0, 0].legend()
    fig.suptitle(
        rf"{beta_theta}:{beta_r} resonance"
        rf"$\quad a={a},\quad"
        rf"e={ecc},\quad"
        rf"\theta_{{\min}}={theta_min_deg:.0f}^\circ$"
    )
    fig.tight_layout()
    fig.savefig(output_directory / "coefficient_convergence.png", dpi=200)
    plt.close(fig)


def save_bad_amplitudes_log(
    result: ResonanceResult,
    filename: str | Path,
    *,
    precision_threshold: float = PRECISION_THRESHOLD,
    relevance_tolerance: float = RELEVANCE_TOLERANCE,
) -> None:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    issues = sorted(
        result.diagnostics.precision_issues,
        key=lambda i: (i.ell, i.m, i.N, i.region, i.k, i.n),
    )

    with path.open("w") as f:
        f.write("Bad amplitude post-convergence significance assessment\n")
        f.write("=" * 112 + "\n")
        f.write(f"nsamples_geo = {result.diagnostics.nsamples_geo}\n")
        f.write(f"precision_threshold = {precision_threshold:.6e}\n")
        f.write(f"significance_threshold = {relevance_tolerance:.6e}\n")
        f.write(f"number_bad_amplitudes = {len(issues)}\n\n")
        f.write(
            "region ell m N k n precision abs_amplitude delta_significance FLAG\n"
        )
        f.write("-" * 112 + "\n")
        for issue in issues:
            flag = "FLAG" if issue.significant else "PASS"
            f.write(
                f"{issue.region:>2s} {issue.ell:3d} {issue.m:3d} {issue.N:6d} "
                f"{issue.k:5d} {issue.n:7d} {issue.precision:.8e} "
                f"{issue.amplitude:.8e} {issue.relevance_delta:.8e} {flag}\n"
            )

        f.write("\nALL_BAD_AMPLITUDES_EXCLUDED\n")
        f.write("-" * 112 + "\n")
        f.write(f"delta_significance = {result.combined_bad_delta:.8e}\n")
        f.write(f"FLAG = {'FLAG' if result.combined_bad_flag else 'PASS'}\n")


# -----------------------------------------------------------------------------
# CSV parsing and command-line interface
# -----------------------------------------------------------------------------

def _get(row: dict[str, str], key: str, default: Any = None) -> Any:
    value = row.get(key, default)
    return default if value is None or str(value).strip() == "" else value


def _common_config(row: dict[str, str]) -> dict[str, Any]:
    if "frequency_sector" in row:
        sector = str(_get(row, "frequency_sector", "all")).strip().lower()
        if sector != "all":
            raise ValueError(
                "Only frequency_sector='all' is supported; remove the column "
                "or set it to 'all'."
            )
    if "hard_precision_cutoff" in row and str(row.get("hard_precision_cutoff", "")).strip():
        raise ValueError(
            "The input column hard_precision_cutoff is not supported; remove it "
            "from the input CSV."
        )
    if "precision_tolerance" in row and str(row.get("precision_tolerance", "")).strip():
        raise ValueError(
            "The input column precision_tolerance is not supported; rename it to "
            "precision_threshold."
        )

    has_theta_deg = (
        "theta_min_deg" in row and str(row.get("theta_min_deg", "")).strip() != ""
    )
    has_theta = (
        "theta_min" in row and str(row.get("theta_min", "")).strip() != ""
    )
    has_xi = "xI" in row and str(row.get("xI", "")).strip() != ""
    if int(has_theta_deg) + int(has_theta) + int(has_xi) != 1:
        raise ValueError(
            "Specify exactly one inclination input: theta_min_deg (degrees), "
            "theta_min (radians), or xI."
        )
    if has_xi:
        xI = float(_get(row, "xI"))
        if not np.isfinite(xI) or not (-1.0 <= xI <= 1.0):
            raise ValueError("xI must be finite and lie in [-1, 1]")
        theta_min = float(np.arcsin(xI))
        theta_min_deg = float(np.rad2deg(theta_min))
    elif has_theta_deg:
        theta_min_deg = float(_get(row, "theta_min_deg"))
        theta_min = float(np.deg2rad(theta_min_deg))
        xI = paper_x(theta_min)
    else:
        theta_min = float(_get(row, "theta_min"))
        theta_min_deg = float(np.rad2deg(theta_min))
        xI = paper_x(theta_min)

    return {
        "a": float(_get(row, "a")),
        "ecc": float(_get(row, "ecc")),
        "theta_min_deg": theta_min_deg,
        "theta_min": theta_min,
        "xI": xI,
        "beta_theta": int(_get(row, "beta_theta")),
        "beta_r": int(_get(row, "beta_r")),
        "p_max": float(_get(row, "p_max", 30.0)),
        "jmax": int(_get(row, "jmax", 10)),
        "jmax_limit": int(_get(row, "jmax_limit", 30)),
        "j_consecutive": int(_get(row, "j_consecutive", 2)),
        "target_fractional_accuracy": float(
            _get(row, "target_fractional_accuracy", 1.0e-5)
        ),
        "ell_limit": int(_get(row, "ell_limit", 100)),
        "Nmax_limit": int(_get(row, "Nmax_limit", 1000)),
        "ell_consecutive": int(_get(row, "ell_consecutive", 2)),
        "N_consecutive": int(_get(row, "N_consecutive", 5)),
        "nworkers": int(_get(row, "nworkers", 1)),
        "nsamples_geo": int(_get(row, "nsamples_geo", 1024)),
        "nphase": int(_get(row, "nphase", 4096)),
        "precision_threshold": float(_get(row, "precision_threshold", PRECISION_THRESHOLD)),
        "output_dir": Path(str(_get(row, "output_dir", "results"))),
        "run_name": str(_get(row, "run_name", "resonance")),
    }


def _write_failure_log(path: Path, cfg: dict[str, Any], exc: BaseException) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("Resonance computation failure\n")
        f.write("=" * 96 + "\n")
        f.write(f"Exception: {type(exc).__name__}: {exc}\n\n")
        f.write("Configuration\n")
        f.write("-" * 96 + "\n")
        for key in sorted(cfg):
            f.write(f"{key}: {cfg[key]}\n")
        f.write("\nTraceback\n")
        f.write("-" * 96 + "\n")
        f.write(traceback.format_exc())


def run_resonance_csv(input_csv: str | Path) -> None:
    with Path(input_csv).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Input CSV contains no data rows")

    for index, row in enumerate(rows, 1):
        cfg = _common_config(row)
        run_name = cfg["run_name"]
        outdir: Path = cfg["output_dir"] / run_name
        outdir.mkdir(parents=True, exist_ok=True)

        initial_nsamples = int(cfg["nsamples_geo"])
        geo_schedule = [initial_nsamples] + [
            n for n in GEO_RETRY_NSAMPLES if n > initial_nsamples
        ]
        final_result: ResonanceResult | None = None
        final_records: list[TruncationRecord] | None = None

        try:
            for attempt_index, current_nsamples in enumerate(geo_schedule):
                if attempt_index == 0:
                    print(
                        f"[full run] starting adaptive convergence with "
                        f"nsamples_geo={current_nsamples}",
                        flush=True,
                    )
                else:
                    print(
                        f"[full precision retry] restarting ALL computations from the "
                        f"beginning with nsamples_geo={current_nsamples}",
                        flush=True,
                    )

                result, convergence_records = adaptive_resonance_coeffs(
                    a=cfg["a"], ecc=cfg["ecc"], theta_min=cfg["theta_min"],
                    beta_theta=cfg["beta_theta"], beta_r=cfg["beta_r"],
                    jmax=cfg["jmax"],
                    target_fractional_accuracy=cfg["target_fractional_accuracy"],
                    ell_limit=cfg["ell_limit"], Nmax_limit=cfg["Nmax_limit"],
                    jmax_limit=cfg["jmax_limit"],
                    ell_consecutive=cfg["ell_consecutive"],
                    N_consecutive=cfg["N_consecutive"],
                    j_consecutive=cfg["j_consecutive"],
                    p_max=cfg["p_max"], nworkers=cfg["nworkers"],
                    nsamples_geo=current_nsamples, nphase=cfg["nphase"],
                    precision_threshold=cfg["precision_threshold"],
                )

                result = assess_bad_amplitudes_global(
                    result, relevance_tolerance=RELEVANCE_TOLERANCE,
                    nworkers=cfg["nworkers"],
                )
                issues = list(result.diagnostics.precision_issues)
                individual_flags = sum(i.significant for i in issues)
                any_flag = individual_flags > 0 or result.combined_bad_flag

                save_bad_amplitudes_log(
                    result, outdir / "bad_amplitudes.log",
                    precision_threshold=cfg["precision_threshold"],
                    relevance_tolerance=RELEVANCE_TOLERANCE,
                )
                save_truncation_convergence_csv(
                    convergence_records, outdir / "truncation_convergence.csv"
                )

                print(
                    f"[precision postprocess] nsamples_geo={current_nsamples} "
                    f"bad_amplitudes={len(issues)} individual_flags={individual_flags} "
                    f"combined_delta={result.combined_bad_delta:.3e} "
                    f"combined_flag={result.combined_bad_flag}",
                    flush=True,
                )

                if not any_flag:
                    final_result = result
                    final_records = convergence_records
                    break

                flagged = [i for i in issues if i.significant]
                examples = "; ".join(
                    f"{i.region}:(ell,m,N,k,n)=({i.ell},{i.m},{i.N},{i.k},{i.n}),"
                    f"p={i.precision:.3e},delta={i.relevance_delta:.3e}"
                    for i in flagged[:10]
                )

                if attempt_index + 1 >= len(geo_schedule):
                    raise RuntimeError(
                        "Precision significance flags remain after the maximum full-run "
                        f"geodesic resolution nsamples_geo={current_nsamples}. "
                        f"individual_flags={individual_flags}, "
                        f"combined_flag={result.combined_bad_flag}, "
                        f"combined_delta={result.combined_bad_delta:.6e}. "
                        f"Flagged amplitudes: {examples}"
                    )

            if final_result is None or final_records is None:
                raise RuntimeError("Internal full-run precision retry schedule exhausted")

            result = final_result
            convergence_records = final_records
            print(
                f"Converged truncation: ell_max={result.diagnostics.ell_max}, "
                f"Nmax={result.diagnostics.Nmax}, "
                f"j=[{result.diagnostics.j_min},{result.diagnostics.j_max}], "
                f"target={cfg['target_fractional_accuracy']:.3e}, "
                f"nsamples_geo={result.diagnostics.nsamples_geo}"
            )
            print(
                f"E = {result.coefficients['tot'][0]:7.2e}  "
                f"Lz = {result.coefficients['tot'][1]:7.2e}  "
                f"Q = {result.coefficients['tot'][2]:7.2e}\n"
            )

            with (outdir / "coefficients_summary.txt").open("w") as f:
                f.write("region quantity coefficient\n")
                for region in ("I", "H", "tot"):
                    for iq, quantity in enumerate(FLUX_QUANTITIES):
                        f.write(
                            f"{region} {quantity} {result.coefficients[region][iq]:.16e}\n"
                        )

            save_mode_truncation_error_log(
                result, outdir / "mode_truncation_error.log",
                target_fractional_accuracy=cfg["target_fractional_accuracy"],
            )
            for phase, grid in (("chi0", result.chi0), ("qtheta0", result.qtheta0)):
                save_coherent_flux_chi0_csv(
                    result, outdir / f"coherent_flux_{phase}.csv", phase=phase
                )
                variation_curves = save_coefficients_chi0_csv(
                    result, outdir / f"coefficients_{phase}.csv", phase=phase
                )
                save_coefficients_plot(
                    outdir, grid, variation_curves,
                    a=cfg["a"], ecc=cfg["ecc"], theta_min_deg=cfg["theta_min_deg"],
                    beta_theta=cfg["beta_theta"], beta_r=cfg["beta_r"],
                    phase=phase,
                )
            save_flux_fourier_coefficients_qtheta0_csv(
                result, outdir / "flux_fourier_coefficients_qtheta0.csv"
            )
            save_coefficient_convergence_csv(
                result, outdir / "coefficient_convergence.csv"
            )
            save_coefficient_convergence_plot(
                outdir, result,
                a=cfg["a"], ecc=cfg["ecc"], theta_min_deg=cfg["theta_min_deg"],
                beta_theta=cfg["beta_theta"], beta_r=cfg["beta_r"],
            )

            failure_path = outdir / "computation_failure.log"
            if failure_path.exists():
                failure_path.unlink()

        except Exception as exc:
            print(
                f"FAILED run {run_name}: {type(exc).__name__}: {exc}",
                flush=True,
            )
            _write_failure_log(outdir / "computation_failure.log", cfg, exc)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute resonant flux coefficients from CSV with internal adaptive "
            "convergence in jmax, Nmax, and ell_max (all-frequency only)."
        )
    )
    parser.add_argument("--input", required=True, help="Input CSV file")
    args = parser.parse_args()
    run_resonance_csv(args.input)


if __name__ == "__main__":
    main()
