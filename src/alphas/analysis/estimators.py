"""Monte Carlo error estimators and their diagnostics for the ensemble browser.

Everything here is vectorized numpy on histories shaped (configurations,) or (configurations, columns).

Production errors are the GradientFlowRGToolkit's SlowModeTieredBartlett with error_of_error (each variance times
F(n, tau) = E[true/estimated variance], which corrects the bias and the scatter of the estimate), configured as in the
production analysis (nf4.ipynb): tiers ((256, 64),), fallback lag 32, relative tolerance 0.25, slow share and time
and the error-of-error table calibrated on the data at hand (see calibrate). The toolkit is imported from the path in
data/app-config.json ("toolkit") or ALPHAS_TOOLKIT; without it the production column is not available and the other
estimators are still computed.

Estimators (variance of the mean of each column):
- naive: sample variance / n;
- Gamma method (U. Wolff, Comput. Phys. Commun. 156 (2004) 143): automatic window with S = 1.5, as in the toolkit's
  wolff_integrated_times; error of tau from Wolff's eq. (42);
- Bartlett (modified Bartlett spectral variance, the toolkit's eqns 2-8) at any lag, and the production tier lag;
- over-lugsail batch means (Vats & Flegal, Biometrika 109 (2022) 735, eq. 7; r = 3, c = 1/2), as the toolkit's
  LugsailBatchMeans, with a positive leading bias for positive autocorrelation;
- MSER truncation (White 1997), as used for the thermalization cuts on December 14.

The production variance is computed as the toolkit computes it (Bartlett at the tier lag, divided by the slow-mode
deficit, times F(n, tau)), with the deficit from the toolkit's analytic expectation of the Bartlett quadratic form
(O(n) per tau) instead of its Cholesky route (O(n^3)); the two agree to rounding (checked against estimate_numeric).
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

WINDOW_S = 1.5
TIERS = ((256, 64),)
FALLBACK_LAG = 32
RELATIVE_TOLERANCE = 0.25
CALIBRATION_TIMES = (4.0, 6.0, 8.0)
EXCLUDED_BETAS = (9.5,)  # excluded from every production stage, calibrations included


def _columns(x) -> np.ndarray:
    x = np.asarray(x, float)
    return x[:, None] if x.ndim == 1 else x


def lag_for(n: int) -> int:
    """The production tier lag for a history of n configurations."""
    lag = FALLBACK_LAG
    for size, tier_lag in TIERS:
        if n >= size:
            lag = tier_lag
    return min(lag, max(n - 1, 0))


def lag_products(x, max_lag: int) -> np.ndarray:
    """A_k = sum_i z_i z_{i+k}, k = 0..max_lag, of the mean-subtracted columns (FFT; shape (max_lag+1, columns))."""
    z = _columns(x)
    z = z - z.mean(0)
    n = z.shape[0]
    size = 1 << (2*n - 1).bit_length()
    spectrum = np.fft.rfft(z, size, axis=0)
    return np.fft.irfft(spectrum*np.conj(spectrum), size, axis=0)[:max_lag + 1]


def autocorrelation(x, max_lag: int | None = None) -> np.ndarray:
    """Normalized autocorrelation rho(k) with the 1/(n-k) autocovariance (the toolkit's convention)."""
    z = _columns(x)
    n = z.shape[0]
    max_lag = n//2 if max_lag is None else min(max_lag, n - 1)
    a = lag_products(z, max_lag)/(n - np.arange(max_lag + 1))[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        return a/a[0]


@dataclass(frozen=True)
class Gamma:
    tau: np.ndarray        # integrated autocorrelation time at the chosen window (configurations)
    tau_error: np.ndarray  # Wolff eq. (42)
    window: np.ndarray     # chosen window W
    variance: np.ndarray   # 2 tau gamma(0) / n
    rho: np.ndarray        # rho(k), k = 0..n//2
    tau_curve: np.ndarray  # tau(W) for every W


def gamma_method(x, window: float = WINDOW_S) -> Gamma:
    """Wolff's automatic window, as the toolkit's wolff_integrated_times (floor 1/2), with errors."""
    z = _columns(x)
    n, p = z.shape
    half = max(n//2, 2)
    rho = autocorrelation(z, half - 1)
    lags = np.arange(1, half)
    taus, windows = np.full(p, 0.5), np.zeros(p, int)
    curve = 0.5 + np.vstack([np.zeros((1, p)), np.cumsum(np.nan_to_num(rho[1:half]), 0)])
    for j in range(p):
        if not np.isfinite(rho[0, j]):
            continue
        tau = curve[1:, j]
        with np.errstate(divide='ignore', invalid='ignore'):
            scale = np.where(tau > 0.5, window/np.log((2*tau + 1)/(2*tau - 1)), 1e-9)
            criterion = np.exp(-lags/scale) - scale/np.sqrt(lags*n)
        hit = np.flatnonzero(criterion < 0)
        k = hit[0] if hit.size else len(tau) - 1
        taus[j], windows[j] = max(tau[k], 0.5), k + 1
    gamma0 = z.var(0)
    return Gamma(taus, taus*np.sqrt((4*windows + 2)/n), windows, 2*taus*gamma0/n, rho, curve)


def bartlett_variance(x, lags) -> np.ndarray:
    """The toolkit's Bartlett variance of the mean (bartlett.py eqns 2-8) for every lag in ``lags``
    (shape (len(lags), columns))."""
    z = _columns(x)
    n = z.shape[0]
    lags = np.atleast_1d(np.asarray(lags, int))
    top = int(lags.max())
    a = lag_products(z, top)
    out = np.empty((len(lags), z.shape[1]))
    for i, m in enumerate(lags):
        k = np.arange(1, m + 1)
        w = 1.0 - k/(m + 1.0)
        correction = ((n - 1.0) - 2.0*np.sum(w*(n - k))/n)/n
        out[i] = (a[0] + 2.0*(w[:, None]*a[1:m + 1]).sum(0))/(n*n*correction)
    return out


def bandwidth_scan(x, max_lag: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(lags, Bartlett variance of the mean at each lag) on a log grid up to n/4."""
    n = _columns(x).shape[0]
    top = max(1, min(max_lag or n//4, n - 1))
    lags = np.unique(np.round(np.geomspace(1, top, 40)).astype(int))
    return lags, bartlett_variance(x, lags)


def batch_means_variance(x, batch: int) -> np.ndarray:
    z = _columns(x)
    count = z.shape[0]//batch
    if count < 2:
        return np.full(z.shape[1], np.nan)
    used = z[:count*batch]
    means = used.reshape(count, batch, -1).mean(1)
    return ((means - used.mean(0))**2).sum(0)/(count*(count - 1.0))


def lugsail_variance(x, batch: int, scale: int = 3, weight: float = 0.5) -> np.ndarray:
    """Over-lugsail batch means, as the toolkit's LugsailBatchMeans: batch must be a multiple of scale; both
    batch sizes use the same leading configurations."""
    z = _columns(x)
    count = z.shape[0]//batch
    if count < 2:
        return np.full(z.shape[1], np.nan)
    used = z[:count*batch]
    large, small = batch_means_variance(used, batch), batch_means_variance(used, batch//scale)
    return large/(1.0 - weight) - small*weight/(1.0 - weight)


def lugsail_batch(n: int, scale: int = 3) -> int:
    """sqrt(n) rounded to a multiple of scale (at least scale), leaving at least two batches."""
    b = max(scale, int(round(np.sqrt(n)/scale))*scale)
    while n//b < 2 and b > scale:
        b -= scale
    return b


def mser(x) -> tuple[int, np.ndarray]:
    """Marginal standard error rule: d <= n/2 minimizing sum_{i>d}(x_i - mean_{>d})^2/(n-d)^2, and the curve."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 4:
        return 0, np.array([])
    # suffix sums give every truncation in O(n)
    rs = np.cumsum(x[::-1])[::-1]
    rs2 = np.cumsum((x*x)[::-1])[::-1]
    d = np.arange(0, n//2 + 1)
    m = n - d
    curve = (rs2[d] - rs[d]**2/m)/m**2
    return int(np.argmin(curve)), curve


def half_history(x, variance) -> tuple[float, float]:
    """(difference of the two half means divided by its error, R2 = h (m1-m2)^2/2/(n v)) with v the full history's
    variance of the mean; under a correct error model E[R2] = 1."""
    x = np.asarray(x, float)
    n = len(x)
    h = n//2
    d = x[:h].mean() - x[h:2*h].mean()
    v = float(variance)
    r2 = h*d*d/2.0/(n*v) if v > 0 else np.nan
    return float(d/np.sqrt(2.0*n*v/h)) if v > 0 else np.nan, float(r2)


def block(x, size: int) -> np.ndarray:
    """Means of consecutive blocks of ``size`` (the trailing partial block dropped)."""
    x = np.asarray(x, float)
    count = len(x)//size
    return x[:count*size].reshape(count, size, *x.shape[1:]).mean(1) if count else x[:0]


def format_value(value: float, error: float, digits: int = 2) -> str:
    """value(error) with ``digits`` significant digits of the error."""
    if not np.isfinite(value):
        return 'n/a'
    if not np.isfinite(error) or error <= 0:
        return f'{value:.6g}'
    exponent = int(np.floor(np.log10(error))) - digits + 1
    decimals = max(0, -exponent)
    scaled = int(round(error/10.0**exponent))
    if decimals == 0:
        return f'{round(value, -exponent):.0f}({scaled*10**exponent:.0f})'
    return f'{value:.{decimals}f}({scaled})'


# production estimator from the toolkit

def _config() -> dict:
    path = Path(__file__).resolve().parent.parent/'data'/'app-config.json'
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=1)
def toolkit():
    """The toolkit's statistics module, or None."""
    root = os.environ.get('ALPHAS_TOOLKIT') or _config().get('toolkit')
    if root and root not in sys.path and Path(root).is_dir():
        sys.path.insert(0, root)
    try:
        return importlib.import_module('gfrgtoolkit.stages.statistics.slow_mode')
    except Exception:
        return None


@dataclass(frozen=True)
class Calibration:
    slow_share: float
    slow_time: float
    report: str
    table: object        # the toolkit's ErrorOfErrorTable (or None)
    table_report: str
    histories: int


def production_estimator(calibration: Calibration | None):
    """SlowModeTieredBartlett as in production, with this calibration; None without the toolkit."""
    module = toolkit()
    if module is None or calibration is None:
        return None
    core = importlib.import_module('gfrgtoolkit.stages.statistics.core')
    return module.SlowModeTieredBartlett(
        tiers=TIERS, fallback_lag=FALLBACK_LAG, relative_tolerance=RELATIVE_TOLERANCE,
        on_unresolved=core.UnresolvedAutocorrelationAction.Record,
        slow_share=calibration.slow_share, slow_time=calibration.slow_time,
        error_of_error=calibration.table is not None, error_of_error_table=calibration.table)


def calibrate(histories: list[np.ndarray]) -> Calibration | None:
    """Slow mode and error-of-error table from these histories (configurations, columns), as the production
    processing stage does on its own files."""
    module = toolkit()
    if module is None:
        return None
    core = importlib.import_module('gfrgtoolkit.stages.statistics.core')
    base = module.SlowModeTieredBartlett(
        tiers=TIERS, fallback_lag=FALLBACK_LAG, relative_tolerance=RELATIVE_TOLERANCE,
        on_unresolved=core.UnresolvedAutocorrelationAction.Record, error_of_error=True)
    calibration = module.calibrate_slow_mode(histories, estimator=base, window=base.window)
    method = production_estimator(Calibration(calibration.slow_share, calibration.slow_time, '', None, '', 0))
    try:
        table = module.calibrate_error_of_error(histories, method, minimum_length=base.error_of_error_minimum_length)
        table_report = table.report()
    except Exception as exc:  # too few long histories
        table, table_report = None, f'error-of-error table not calibrated: {exc}'
    return Calibration(calibration.slow_share, calibration.slow_time, calibration.report(), table, table_report,
                       calibration.history_count)


@dataclass(frozen=True)
class Production:
    variance: np.ndarray       # production variance of the mean per column
    bartlett: np.ndarray       # tier-lag Bartlett variance (before the corrections)
    deficit: np.ndarray        # slow-mode deficit d (variance divided by it)
    error_of_error: np.ndarray # F(n, tau) (variance multiplied by it); ones without a table
    tau: np.ndarray            # each column's Wolff time
    lag: int
    covariance: np.ndarray | None  # full covariance of the means (columns x columns), when asked


@lru_cache(maxsize=4096)
def deficit_table(n: int, lag: int, share: float, slow_time: float) -> np.ndarray:
    """The toolkit's deficit table (expected over exact Bartlett variance of the mean on its tau grid) from the
    toolkit's analytic expectation of the window's quadratic form, O(n) per tau; the toolkit's _deficit_table
    computes the same expectation through a Cholesky factor (O(n^3))."""
    module = toolkit()
    k = np.arange(n)
    rows = []
    for tau in module._TAU_GRID:
        gamma = module._toeplitz_covariance(n, float(tau), share, slow_time)
        exact = (gamma[0]*n + 2.0*np.sum((n - k[1:])*gamma[1:]))/n**2
        rows.append(module._expected_statistics(gamma, np.array([1]), lag)[2]/exact)
    return np.array(rows)


def bartlett_covariance(x, lag: int) -> np.ndarray:
    """The toolkit's Bartlett covariance of the means (F^T F of bartlett.py eqn 7)."""
    z = _columns(x)
    n, p = z.shape
    z = z - z.mean(0)
    b = lag + 1
    padded = np.vstack([np.zeros((b - 1, p)), z, np.zeros((b - 1, p))])
    sums = np.vstack([np.zeros((1, p)), np.cumsum(padded, 0)])
    windows = sums[b:] - sums[:-b]
    k = np.arange(1, b)
    w = 1.0 - k/b
    correction = ((n - 1.0) - 2.0*np.sum(w*(n - k))/n)/n
    return windows.T @ windows/(b*n*n*correction)


def production(x, calibration: Calibration | None, covariance: bool = False) -> Production | None:
    """SlowModeTieredBartlett.estimate_numeric of the toolkit: Bartlett at the tier lag, each column's variance
    divided by its deficit and multiplied by F(n, tau); correlations kept."""
    module = toolkit()
    if module is None or calibration is None:
        return None
    z = _columns(x)
    n = z.shape[0]
    if n < 8:
        return None
    lag = lag_for(n)
    taus = module.wolff_integrated_times(z, WINDOW_S)
    table = deficit_table(n, lag, float(calibration.slow_share), float(calibration.slow_time))
    grid = module._TAU_GRID
    deficit = np.interp(np.log(np.clip(taus, grid[0], grid[-1])), np.log(grid), table)
    eoe = (np.asarray(calibration.table.factors(n, taus), float) if calibration.table is not None
           else np.ones(z.shape[1]))
    factors = eoe/deficit
    bart = bartlett_variance(z, [lag])[0]
    cov = None
    if covariance:
        root = np.sqrt(factors)
        cov = bartlett_covariance(z, lag)*root[:, None]*root[None, :]
    return Production(bart*factors, bart, deficit, eoe, taus, lag, cov)


def slow_mode_rho(tau: float, share: float, slow_time: float, lags: np.ndarray) -> np.ndarray:
    """The production autocorrelation model (1 - f) a^k + f s^k."""
    def r(t):
        return (2*t - 1)/(2*t + 1) if t > 0.5 else 0.0
    return (1 - share)*r(tau)**lags + share*r(slow_time)**lags


def summary(x, calibration: Calibration | None = None) -> dict:
    """Every estimator for one history (1-d), as plain numbers."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    out = {'n': n, 'mean': float(x.mean()) if n else np.nan}
    if n < 8:
        return out
    g = gamma_method(x)
    lag = lag_for(n)
    b = lugsail_batch(n)
    out.update({
        'naive': float(x.var(ddof=1)/n),
        'gamma': float(g.variance[0]), 'tau': float(g.tau[0]), 'tau_error': float(g.tau_error[0]),
        'window': int(g.window[0]),
        'bartlett': float(bartlett_variance(x, [lag])[0, 0]), 'lag': lag,
        'lugsail': float(lugsail_variance(x, b)[0]), 'lugsail_batch': b,
    })
    p = production(x, calibration)
    if p is not None:
        out.update({'production': float(p.variance[0]), 'deficit': float(p.deficit[0]),
                    'error_of_error': float(p.error_of_error[0])})
    reference = out.get('production', out['bartlett'])
    out['half_pull'], out['R2'] = half_history(x, reference)
    out['mser'] = mser(x)[0]
    return out


# Error on the covariance: the fixed-b law of the Bartlett estimator (Kiefer & Vogelsang 2005; Sun 2014), as in
# the toolkit's covariance_uncertainty stage. The estimated covariance of the means is L Q L^T with L L^T the
# true one and Q = sum_k lambda_k z_k z_k^T, z_k ~ N(0, 1_d), lambda_k the eigenvalues of the centered triangular
# kernel at bandwidth ratio b = (lag + 1)/N times the IID-centering multiplier c = 1/r_Nm (bartlett.py eqn 6).

def kernel_moments(b: float) -> tuple[float, float]:
    """(sum lambda, sum lambda^2) of the continuous centered triangular kernel, without c (toolkit
    _continuous_kernel_moments: tr(PKP) = 1 - h, tr((PKP)^2) = int K^2 - 2 int g^2 + h^2)."""
    nodes, weights = np.polynomial.legendre.leggauss(3)
    cuts = sorted({0.0, b, 1 - b, 1.0}) if b < 1 else [0.0, 1.0]
    integral = 0.0
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        r = (lo + hi)/2 + (hi - lo)*nodes/2
        g = b - np.maximum(b - r, 0)**2/(2*b) - np.maximum(b - 1 + r, 0)**2/(2*b)
        integral += (hi - lo)/2*np.dot(weights, g*g)
    h = b - b*b/3
    return 1 - h, 2*b/3 - b*b/6 - 2*integral + h*h


def centering_multiplier(n: int, lag: int) -> float:
    k = np.arange(1, lag + 1)
    r = ((n - 1.0) - 2.0*np.sum((1.0 - k/(lag + 1.0))*(n - k))/n)/n
    return 1.0/r


@dataclass(frozen=True)
class FixedB:
    n: int
    lag: int
    b: float
    multiplier: float
    trace: float            # E[Q] = trace * 1: bias of the estimator relative to the true covariance
    dof: float              # equivalent degrees of freedom (sum lambda)^2 / sum lambda^2
    eigenvalues: np.ndarray # quadrature kernel eigenvalues (times c), for draws
    moment_error: float     # largest relative error of the quadrature trace / second moment


@lru_cache(maxsize=256)
def fixed_b(n: int, lag: int) -> FixedB:
    b = (lag + 1)/n
    c = centering_multiplier(n, lag)
    first, second = kernel_moments(b)
    steps = int(min(1024, max(256, np.ceil(24/b))))
    grid = (np.arange(steps) + 0.5)/steps
    kernel = np.maximum(1 - np.abs(grid[:, None] - grid[None, :])/b, 0)
    kernel = kernel - kernel.mean(0) - kernel.mean(1)[:, None] + kernel.mean()
    eig = np.linalg.eigvalsh(kernel/steps)
    eig = eig[eig > steps*np.finfo(float).eps*np.abs(eig).max()]
    error = max(abs(eig.sum()/first - 1), abs(np.sum(eig**2)/second - 1))
    return FixedB(n, lag, b, c, c*first, first*first/second, c*eig, float(error))


@lru_cache(maxsize=64)
def fixed_b_draws(n: int, lag: int, d: int, draws: int = 400, seed: int = 20261228) -> np.ndarray:
    """Draws of Q/E[Q] in d dimensions (the estimated covariance in units of the true one)."""
    law = fixed_b(n, lag)
    rng = np.random.default_rng(seed)
    out = np.empty((draws, d, d))
    root = np.sqrt(law.eigenvalues)[None, :, None]
    for start in range(0, draws, 50):
        m = min(50, draws - start)
        z = rng.normal(size=(m, len(law.eigenvalues), d))*root
        out[start:start + m] = np.einsum('rki,rkj->rij', z, z)/law.trace
    return out


def chi2_inflation(n: int, lag: int, dmax: int, draws: int = 400) -> np.ndarray:
    """E[chi^2]/d of a correlated fit whose covariance is the Bartlett estimate, d = 1 ... dmax
    (whitening makes it independent of the true covariance); entry 0 (d = 1) is also the factor for each term
    of an uncorrelated (diagonal-weight) fit."""
    q = fixed_b_draws(n, lag, dmax, draws)
    out = np.full(dmax, np.nan)
    for d in range(1, dmax + 1):
        try:
            inv = np.linalg.inv(q[:, :d, :d])
        except np.linalg.LinAlgError:
            break
        out[d - 1] = float(np.trace(inv, axis1=1, axis2=2).mean()/d)
    return out


def covariance_draws(covariance: np.ndarray, n: int, lag: int, draws: int = 400) -> np.ndarray:
    """Covariance matrices drawn from the fixed-b law around the estimate (plug-in: the estimate as the
    truth), for the spread of correlations and eigenvalues."""
    w, v = np.linalg.eigh(covariance)
    root = v*np.sqrt(np.clip(w, 0, None))
    q = fixed_b_draws(n, lag, len(covariance), draws)
    return np.einsum('ij,rjk,lk->ril', root, q, root)
