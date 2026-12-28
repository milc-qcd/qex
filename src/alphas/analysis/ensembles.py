"""Data layer of the ensemble browser: catalogue info files, flow bins and their caches.

Info files: data/<ensemble>[-b...]-info.json, written by tools/catalogue.py. Every stream (an ensemble or one of
its forks) found there is listed; nothing is hard-coded.

Flow bins (optional): the toolkit's pickled {'Ep', 'Es', 'Ec', 'Q': [flow time][configuration], 'flow_times'}
files, looked up in the folders listed under "flow" in data/app-config.json (first folder wins), for example

    {"flow": ["/path/to/lq-2026-12-28/flow", "/path/to/analysis/nf4/data"],
     "flow-logs": "/path/to/unprocessed_logs",
     "toolkit": "/path/to/GradientFlowRGToolkit/src"}

"flow-logs" (optional) is the tree of <volume>/<ensemble>/flow/wilson_<cfg>.log, used only to label each flowed
configuration with its number. A stream without a bin simply has no flow section.

Reading a bin (a pickle of nested lists, up to hundreds of MB) is slow, so each one is reduced once to a compressed
.npz in the cache folder (ALPHAS_APP_CACHE or ~/.cache/alphas-data-app): flow times on the 0.1 grid with
sqrt(8t) <= L/2, the four observables per configuration, float64. `python3 ensembles.py prepare` builds every
cache and the error calibration ahead of time.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import estimators as est

DATA_DIR = Path(__file__).resolve().parent.parent/'data'
CACHE_DIR = Path(os.environ.get('ALPHAS_APP_CACHE', Path.home()/'.cache'/'alphas-data-app'))
INFO = re.compile(r'f4l(\d+)t(\d+)b(\d+)m(\d+)_(HISQ|HYP)_pppa(-[a-z])?-info\.json')
FLOW_GRID = 10  # keep every 10th time of the 0.01 grid
FLOW_FORMAT = 2  # version of the cached flow arrays


def beta_value(code: str) -> float:
    """'700' -> 7.0, '7125' -> 7.125, '950' -> 9.5, '100' -> 10.0, '220' -> 22.0, '638' -> 6.38"""
    if len(code) == 3 and code[0] in '12':
        return float(code[:2] + '.' + code[2:])
    return float(code[0] + '.' + code[1:])


def mass_value(code: str) -> float:
    return float('0.' + code[1:])


@dataclass(frozen=True, order=True)
class Stream:
    L: int
    beta: float
    mass: float
    action: str
    fork: str        # '' for the ensemble's own stream, else '-b', '-c', ...
    T: int
    name: str        # file stem, e.g. f4l32t64b700m0005_HISQ_pppa-b
    path: str

    @property
    def ensemble(self) -> str:
        return self.name[:-len(self.fork)] if self.fork else self.name

    @property
    def volume(self) -> str:
        return f'{self.L}³×{self.T}'

    @property
    def label(self) -> str:
        return f'{self.volume}  β={self.beta:g}  m={self.mass:g}  {self.action}{self.fork}'

    @property
    def flow_bin(self) -> str:
        """flow.py's bin name (forks have no flow bins)."""
        coupling = f'{self.beta:.2f}'.replace('.', 'p') if self.beta < 10 else f'{self.beta:.1f}'.replace('.', 'p')
        if self.beta in (7.125,):
            coupling = '7p125'
        mass = {0.0: '0p00', 0.001: '0p001', 0.0025: '0p0025', 0.005: '0p005'}.get(self.mass, f'{self.mass}')
        return f'{coupling}_l{self.L}l{self.L}l{self.L}t{self.T}_{mass}_wilson.bin'


def discover(data_dir: Path = DATA_DIR) -> list[Stream]:
    streams = []
    for entry in os.scandir(data_dir):
        m = INFO.fullmatch(entry.name)
        if m:
            L, T, b, mass, action, fork = m.groups()
            streams.append(Stream(int(L), beta_value(b), mass_value(mass), action, fork or '', int(T),
                                  entry.name[:-len('-info.json')], entry.path))
    return sorted(streams)


def config() -> dict:
    try:
        return json.loads((DATA_DIR/'app-config.json').read_text())
    except (OSError, ValueError):
        return {}


def stamp(path) -> tuple:
    s = os.stat(path)
    return (str(path), s.st_size, s.st_mtime_ns)


# trajectories

NUMERIC = ('dH', 'kinetic-action', 'gauge-action', 'fermion-action', 'kinetic-action-change',
           'gauge-action-change', 'fermion-action-change', 'spatial plaquette', 'temporal plaquette',
           'Re[spatial Polyakov loop]', 'Im[spatial Polyakov loop]', 'Re[temporal Polyakov loop]',
           'Im[temporal Polyakov loop]', 'chiral condensate', 'average CG iterations (fermion)',
           'average CG iterations (hasenbusch)', 'average CG iterations (middle)', 'acceptance', 'cut',
           'trajectory-number', 'seconds-per-trajectory', 'md-solver-seconds', 'md-max-r2', 'md-solves',
           'reversed-dH', 'reversed-relative-H', 'fermion-steps', 'gauge-steps')


def load_stream(path: str) -> dict:
    """The info file as numpy columns (NaN where null) plus its metadata."""
    with open(path, 'rb') as stream:
        info = json.loads(stream.read())
    n = len(info.get('dH', []))
    columns = {}
    for key in NUMERIC:
        value = info.get(key)
        if isinstance(value, list) and len(value) == n:
            try:
                columns[key] = np.array(value, dtype=float)
            except (TypeError, ValueError):
                columns[key] = np.array([float(v) if isinstance(v, (int, float)) else np.nan for v in value])
    for key in NUMERIC:  # every column exists; NaN where the logs do not have it
        columns.setdefault(key, np.full(n, np.nan))
    factors = info.get('fermion-factor-changes')
    if isinstance(factors, list) and len(factors) == n:
        width = max((len(f) for f in factors if f), default=0)
        array = np.full((n, width), np.nan)
        for i, f in enumerate(factors):
            if f:
                array[i, :len(f)] = f
        columns['fermion-factor-changes'] = array
    meta = {k: v for k, v in info.items() if not (isinstance(v, list) and len(v) == n and n > 4)}
    meta['integrators'] = sorted({f'{a} {b} / {c} {d}' for a, b, c, d in zip(
        info.get('fermion-integrator', []), info.get('fermion-steps', []),
        info.get('gauge-integrator', []), info.get('gauge-steps', [])) if a is not None})
    return {'n': n, 'columns': columns, 'meta': meta}


# flows

def flow_folders() -> list[Path]:
    folders = config().get('flow', [])
    env = os.environ.get('ALPHAS_FLOW_DIRS')
    if env:
        folders = env.split(os.pathsep) + list(folders)
    return [Path(f) for f in folders if Path(f).is_dir()]


def find_flow_bin(stream: Stream) -> Path | None:
    if stream.fork:
        return None
    for folder in flow_folders():
        path = folder/stream.flow_bin
        if path.is_file():
            return path
    return None


def _cache_name(key: tuple, kind: str) -> Path:
    digest = hashlib.sha256(json.dumps([kind, FLOW_FORMAT, *key]).encode()).hexdigest()[:24]
    return CACHE_DIR/kind/f'{digest}.npz'


def flow_configurations(stream: Stream, count: int) -> np.ndarray | None:
    """Configuration numbers of the flowed configurations: finished flow logs above the ensemble's cut, when they
    are as many as the bin's configurations."""
    root = config().get('flow-logs')
    if not root:
        return None
    folder = Path(root)/f'{stream.L}.{stream.L}.{stream.L}.{stream.T}'/stream.name
    try:
        cut = int((folder/'cut').read_text().split()[0]) if (folder/'cut').is_file() else 0
        numbers = sorted(int(f[7:-4]) for f in os.listdir(folder/'flow') if re.fullmatch(r'wilson_\d+\.log', f))
    except OSError:
        return None
    numbers = [k for k in numbers if k > cut]
    if len(numbers) == count:
        return np.array(numbers)
    if len(numbers) == count + 1:  # the newest log copied mid-flow is skipped by the processing
        return np.array(numbers[:-1])
    return None


def build_flow_cache(stream: Stream, path: Path) -> Path:
    target = _cache_name(stamp(path), 'flow')
    if target.exists():
        return target
    with open(path, 'rb') as handle:
        raw = pickle.load(handle)
    labels = raw['flow_times']
    t = np.array([float(x) for x in labels])
    keep = np.flatnonzero((np.rint(t*100).astype(int) % FLOW_GRID == 0) & (np.sqrt(8*t) <= stream.L/2 + 1e-9))
    arrays = {key: np.asarray([raw[key][i] for i in keep], float).T for key in ('Ep', 'Es', 'Ec', 'Q')}
    numbers = flow_configurations(stream, arrays['Ep'].shape[0])
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, t=t[keep], configurations=numbers if numbers is not None else np.array([]),
                        source=np.array(str(path)), **arrays)
    os.replace(tmp, target)
    return target


def load_flow(stream: Stream) -> dict | None:
    """{'t', 'configurations', 'E': {p, s, c, sym}, 'Q', 'source'} with E[obs] shaped (configurations, times)."""
    path = find_flow_bin(stream)
    if path is None:
        return None
    with np.load(build_flow_cache(stream, path)) as z:
        ep, es, ec, q, t = z['Ep'], z['Es'], z['Ec'], z['Q'], z['t']
        numbers = z['configurations']
        source = str(z['source'])
    if ep.size == 0:
        return None
    return {'t': t, 'configurations': numbers if numbers.size else None, 'source': source,
            'E': {'plaquette': ep, 'clover': ec, 'Symanzik': 5.0/3.0*ep - 2.0/3.0*es}, 'Q': q}


def t2e(flow: dict, observable: str) -> np.ndarray:
    return flow['E'][observable]*flow['t']**2


def calibration_histories(streams: list[Stream]) -> list[np.ndarray]:
    """Per flowed ensemble (beta 9.5 excluded): t^2 E of the three production observables at t/a^2 = 4, 6, 8."""
    histories = []
    for stream in streams:
        if stream.fork or stream.beta in est.EXCLUDED_BETAS:
            continue
        flow = load_flow(stream)
        if flow is None:
            continue
        rows = [int(np.argmin(np.abs(flow['t'] - t))) for t in est.CALIBRATION_TIMES
                if t <= flow['t'][-1] + 1e-9]
        if not rows:
            continue
        histories.append(np.hstack([t2e(flow, obs)[:, rows] for obs in ('plaquette', 'Symanzik', 'clover')]))
    return histories


def calibration(streams: list[Stream]) -> est.Calibration | None:
    """The production slow-mode and error-of-error calibration on every flow bin found, cached on disk."""
    if est.toolkit() is None:
        return None
    paths = [find_flow_bin(s) for s in streams if not s.fork and s.beta not in est.EXCLUDED_BETAS]
    key = tuple(sorted(stamp(p) for p in paths if p is not None))
    if not key:
        return None
    target = _cache_name(key, 'calibration').with_suffix('.pickle')
    if target.exists():
        with open(target, 'rb') as handle:
            return pickle.load(handle)
    result = est.calibrate(calibration_histories(streams))
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target.with_suffix('.tmp'), 'wb') as handle:
        pickle.dump(result, handle)
    os.replace(target.with_suffix('.tmp'), target)
    return result


def _prepare_one(stream: Stream):
    path = find_flow_bin(stream)
    if path is not None:
        build_flow_cache(stream, path)
    return stream.name, path is not None


def prepare(workers: int = 6) -> None:
    streams = discover()
    with ProcessPoolExecutor(workers) as pool:
        for name, found in pool.map(_prepare_one, streams):
            print(f'{name}: {"flow cached" if found else "no flow bin"}', flush=True)
    result = calibration(streams)
    print(result.report if result else 'no calibration (toolkit or flows missing)')
    if result:
        print(result.table_report)


if __name__ == '__main__':
    if sys.argv[1:2] == ['prepare']:
        prepare(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    else:
        print(__doc__)
