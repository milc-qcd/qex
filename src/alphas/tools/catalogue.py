"""
Extracts HMC information from all ensembles and stores in nice little JSON files

Run in the directory that holds the <volume>/<ensemble>/ log folders; the output goes to
hmc/<ensemble>-info.json there (or to --output). Each ensemble may also have fork streams
<ensemble>-b ... -e (FORKS), catalogued as their own ensembles.

More log trees with the same layout, for example a local copy of the Big Red 200 logs, are
merged in with --root. A log present in several trees is taken from the first tree in which it
finished (the current directory first), and the thermalization cut from the first tree that has a
cut file. A fork stream without a cut file is marked as thermalization throughout.

Only <ensemble>_<n>.log files are read (not the gauge flow logs in the same folders). A log is
skipped, with a warning, if it holds the output of more than one run, if its number of
trajectories differs from the number requested, or if its per-trajectory lines do not line up;
the skipped logs and the reasons are listed under 'skipped-logs'.

Per trajectory (all lists aligned with 'dH'): the trajectory number, the action at the start and
end of the trajectory (kinetic, gauge, fermion, and each pseudofermion factor), the CG iterations by
factor, the largest final squared residual (r2) and the total time of the molecular-dynamics solves, the wall
time per trajectory, the integrator settings, the plaquette, the Polyakov loop, the chiral
condensate estimate (when measured) and, for trajectories with a reversibility check, the
energy change of the reversed trajectory. Lists hold null where a log does not print a quantity.
"""

import argparse
import ctypes
import hashlib
import locale
import json
import multiprocessing
import os
import re
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
import zlib
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext

LOCATION = 'JLab'
FLAVOR = 'f4'
SMEAR_BCS = ['HISQ_pppa', 'HYP_pppa']
FORKS = ('-b', '-c', '-d', '-e')  # fork streams of an ensemble, catalogued separately
CPATH = os.getcwd()
SCHEMA = 4  # version of the parser and of the index row layout
ALL_CUT = 10**9  # cut for a fork stream without a cut file: every trajectory is thermalization
MARKER = ' s] Total time (Init - Finalize): '

READCG = False
MEASPLAQ = False
REVERSAL = False
LAYOUT = 2  # solves per force evaluation, in order; 2 = Hasenbusch then fermion (legacy input)
SETTINGS = (None, None, None, None)  # fermion integrator, steps, gauge integrator, steps

COUPLING_CONVERT = {
    '200': '20.0',
    '180': '18.0',
    '160': '16.0',
    '140': '14.0',
    '120': '12.0',
    '100': '10.0',
    '900': '9.00',
    '850': '8.50',
    '800': '8.00',
    '750': '7.50',
    '725': '7.25',
    '7125': '7.125',
    '700': '7.00',
    '675': '6.75',
    '638': '6.38'
}
MASS_CONVERT = {
    '000'  : '0.000',
    '0005' : '0.005',
    '00025': '0.0025',
    '0001' : '0.001'
}
#DATA = {'48.48.48.96': {'850': ['000']}} #{'20.20.20.40': {'700': ['0001']}}
#"""
DATA = {
    '16.16.16.32': {
        '200': ['000'],
        '160': ['000'],
        '120': ['000'],
        '800': ['000'],
        '750': ['000', '0005', '00025', '0001'],
        '725': ['0005', '00025', '0001'],
        '7125': ['0005', '00025', '0001'],
        '700': ['000', '0005', '00025', '0001'],
        '675': ['000'],
        '650': ['000'],
        '638': ['000'],
        '625': ['000'],
        '600': ['000'],
        '400': ['000']
    },
    '20.20.20.40': {
        '200': ['000'],
        '180': ['000'],
        '160': ['000'],
        '140': ['000'],
        '120': ['000'],
        '110': ['000'],
        '100': ['000'],
        '950': ['000'],
        '900': ['000'],
        '850': ['000'],
        '800': ['000'],
        '750': ['000', '0005', '00025', '0001'],
        '725': ['0005', '00025', '0001'],
        '7125': ['0005', '00025', '0001'],
        '700': ['000', '0005', '00025', '0001'],
        '675': ['000', '0005', '00025', '0001'],
        '638': ['000', '0005', '00025', '0001']
    },
    '24.24.24.48': {
        '220': ['000'],
        '200': ['000'],
        '180': ['000'],
        '160': ['000'],
        '140': ['000'],
        '120': ['000'],
        '110': ['000'],
        '100': ['000'],
        '950': ['000'],
        '900': ['000'],
        '850': ['000'],
        '800': ['000'],
        '750': ['000', '0005', '00025', '0001'],
        '725': ['0005', '00025', '0001'],
        '7125': ['0005', '00025', '0001'],
        '700': ['000', '0005', '00025', '0001'],
        '675': ['000', '0005', '00025', '0001'],
        '638': ['000', '0005', '00025', '0001']
    },
    '32.32.32.64': {
        '200': ['000'],
	'180': ['000'],
	'160': ['000'],
	'140': ['000'],
	'120': ['000'],
        '110': ['000'],
	'100': ['000'],
        '950': ['000'],
	'900': ['000'],
	'850': ['000'],
	'800': ['000'],
	'750': ['000', '0005', '00025', '0001'],
        '725': ['0005',	'00025', '0001'],
        '7125': ['0005', '00025', '0001'],
        '700': ['000', '0005', '00025', '0001'],
        '675': ['000', '0005', '00025', '0001'],
        '638': ['000', '0005', '00025', '0001']
    },
    '36.36.36.72': {
        '140': ['000']
    },
    '40.40.40.80': {
        '200': ['000'],
	'160': ['000'],
	'180': ['000'],
	'160': ['000'],
	'140': ['000'],
	'120': ['000'],
        '110': ['000'],
	'100': ['000'],
        '950': ['000'],
	'900': ['000'],
	'850': ['000'],
	'800': ['000'],
	'750': ['000', '0005', '00025', '0001'],
        '725': ['0005',	'00025', '0001'],
        '7125': ['0005', '00025', '0001'],
        '700': ['000', '0005', '00025', '0001'],
        '675': ['000', '0005', '00025', '0001'],
        '638': ['000', '0005', '00025', '0001'],
    },
    '48.48.48.96': {
        '200': ['000'],
	'180': ['000'],
	'160': ['000'],
	'140': ['000'],
	'120': ['000'],
        '110': ['000'],
	'100': ['000'],
        '950': ['000'],
	'900': ['000'],
	'850': ['000'],
	'800': ['000'],
	#'750': ['000', '0005', '00025', '0001'],
        #'725': ['0005', '00025', '0001'],
        #'7125': ['0005', '00025', '0001'],
        #'700': ['000', '0005', '00025', '0001'],
        '675': ['000', '0005', '00025', '0001'],
        '638': ['000', '0005', '00025', '0001']
    },
    '64.64.64.128': {
        '100': ['000'],
        '110': ['000'],
        '120': ['000'],
        '140': ['000'],
        '160': ['000'],
        '180': ['000'],
        '200': ['000']
    }
}
#"""

LOCAL_DATA = {}
# Average CG iterations per trajectory, by fermion factor. Legacy input: "hasenbusch" is the
# Hasenbusch-mass determinant and "fermion" the light ratio. Factor-chain input ("fermion" ->
# "levels"): "fermion" is the factor with the lightest mass, "hasenbusch" the one with the heaviest,
# "middle" the others (absent for two factors).
HCGKEY = 'average CG iterations (hasenbusch)'
FCGKEY = 'average CG iterations (fermion)'
MCGKEY = 'average CG iterations (middle)'
SETTING_KEYS = ('fermion-integrator', 'fermion-steps', 'gauge-integrator', 'gauge-steps')
# Per-trajectory columns added in schema 4 (null where a log does not print the quantity).
EXTRA_KEYS = ('trajectory-number', 'seconds-per-trajectory', 'md-solver-seconds', 'md-max-r2',
              'md-solves', 'fermion-factor-actions-initial', 'fermion-factor-actions',
              'fermion-factor-changes', 'reversed-dH', 'reversed-relative-H')
# Per-log columns.
LOG_KEYS = ('log-number', 'unitarity-deviation-max')

SKI: float
SKF: float

SGI: float
SGF: float

SFI: float
SFF: float

def vol(volume: str) -> str:
    return ''.join(['l', volume.split('.')[0], 't', volume.split('.')[-1]])

def configuration(f: str) -> int: return int(f.split('_')[-1].replace('.log', ''))

def files(path: str, ensemble: str, names=None) -> tuple[int | None, list[str]]:
    """(cut, logs) of one log folder: the number in its cut file (None without one) and its
    <ensemble>_<n>.log names in configuration order"""
    # A name-only directory listing avoids a metadata lookup per log on Lustre.
    if names is None:
        names = os.listdir(path)
    cut = None
    cut_path = os.path.join(path, 'cut')
    if 'cut' in names:
        try:
            with open(cut_path) as cut_file:
                cut = int(cut_file.readline())
        except IsADirectoryError:
            pass
        except ValueError as exc:
            raise ValueError(f'invalid cut in {cut_path}') from exc

    pattern = re.compile(re.escape(ensemble) + r'_(\d+)\.log')
    logs = sorted((int(m[1]), name) for name in names if (m := pattern.fullmatch(name)))
    return cut, [name for _, name in logs]


def finished_file(path: str) -> bool:
    # The marker is the last line of a finished log: read only the end of the file.
    with open(path, 'rb') as stream:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell() - 4096))
        return MARKER.encode() in stream.read()


def merged_logs(paths: list[str], ensemble: str):
    """(cut, cut folder, logs): the cut from the first folder with a cut file, and one log per
    configuration number, as paths relative to paths[0]. A log in several folders is taken from
    the first folder in which it finished (from the first folder if it finished nowhere)."""
    cut = cut_from = None
    candidates = defaultdict(list)
    for path in paths:
        folder_cut, names = files(path, ensemble)
        if cut is None and folder_cut is not None:
            cut, cut_from = folder_cut, path
        for name in names:
            candidates[configuration(name)].append(os.path.join(path, name))
    logs = []
    for n in sorted(candidates):
        choice = candidates[n]
        pick = choice[0]
        if len(choice) > 1:
            pick = next((p for p in choice if finished_file(p)), choice[0])
        logs.append(os.path.relpath(pick, paths[0]) if len(paths) > 1 else os.path.basename(pick))
    return cut, cut_from, logs


def finished(content: str | list[str]) -> bool:
    if not isinstance(content, str):
        content = ''.join(content)
    return MARKER in content


def read_layout(text: str) -> None:
    """Set LAYOUT and SETTINGS from the "JSON input:" line of a log."""
    global LAYOUT, SETTINGS
    try:
        info = json.loads(text)
        fermion, gauge = info['fermion'], info['gauge']
        if 'levels' in fermion:
            levels = fermion['levels']
            # Force solves come per factor in input order; nested levels interleave them.
            LAYOUT = [min(f['masses']) for f in levels[0]['factors']] if len(levels) == 1 else None
            SETTINGS = ('/'.join(str(l['integrator']) for l in levels),
                        levels[0]['steps'] if len(levels) == 1 else '/'.join(str(l['steps']) for l in levels),
                        gauge.get('integrator'), gauge.get('steps'))
        else:
            LAYOUT = 2
            SETTINGS = (fermion.get('integrator'), fermion.get('steps'),
                        gauge.get('integrator'), gauge.get('steps'))
    except (ValueError, KeyError, TypeError, IndexError):
        LAYOUT, SETTINGS = None, (None, None, None, None)


def cg_averages(solves: list[float]) -> dict[str, float | None]:
    """average CG iterations of one trajectory's solves, by factor (see HCGKEY)"""
    def mean(values):
        return statistics.mean(values) if values else None

    if LAYOUT == 2:
        # Legacy input, two solves per force evaluation. Older QEX builds print the heavy
        # (Hasenbusch) solve first, the LQ build the light one, so the order is not fixed; the
        # heavy-mass solve is always the cheaper one.
        first, second = mean(solves[0::2]), mean(solves[1::2])
        if first is None or second is None:
            return {HCGKEY: first if second is None else second, FCGKEY: None, MCGKEY: None}
        return {HCGKEY: min(first, second), FCGKEY: max(first, second), MCGKEY: None}
    if not LAYOUT:
        return {HCGKEY: None, FCGKEY: None, MCGKEY: None}
    k = len(LAYOUT)
    by_factor = [solves[j::k] for j in range(k)]
    light = min(range(k), key=lambda j: LAYOUT[j])
    heavy = max(range(k), key=lambda j: LAYOUT[j])
    middle = [x for j in range(k) if j not in (light, heavy) for x in by_factor[j]]
    return {FCGKEY: mean(by_factor[light]), HCGKEY: mean(by_factor[heavy]) if k > 1 else None,
            MCGKEY: mean(middle)}


def simple_measurements(data: dict[str, any], line: list[str]) -> bool:
    global MEASPLAQ
    if not line: return False
    tag = line[0].replace(':', '')
    match tag:
        case 'MEASplaq':
            # A measurement before the first accept/reject is on the starting configuration
            # (the previous log's last); cold starts print none.
            if not data['dH']:
                return True
            data['spatial plaquette'].append(float(line[2]))
            data['temporal plaquette'].append(float(line[4]))
            return True
        case 'MEASploop':
            if not data['dH']:
                return True
            data['Re[spatial Polyakov loop]'].append(float(line[2]))
            data['Im[spatial Polyakov loop]'].append(float(line[3]))
            data['Re[temporal Polyakov loop]'].append(float(line[5]))
            data['Im[temporal Polyakov loop]'].append(float(line[6]))
            return True
        case 'ACC' | 'REJ':
            dH = float(line[1].replace(',', ''))
            data['dH'].append(dH)
            data['acceptance'].append(1 if tag == 'ACC' else 0)
            return True
        case _: pass
    return False

def complicated_measurements(data: dict[str, any], line: list[str]) -> None:
    global LOCAL_DATA, READCG
    global SKI, SGI, SFI
    global SKF, SGF, SFF

    if not line: return None
    tag = line[0].replace(':', '')
    match tag:
        case 'kinetic':
            actions = [float(line[i]) for i in (1, 3, 5)]
            if not READCG:
                # The window opens after the heatbath solves; the force solves follow,
                # one per factor and force evaluation, in factor order.
                LOCAL_DATA = {'solves': [], 'seconds': 0.0, 'residual': None, 'factors': 'initial'}
                SKI, SGI, SFI = actions
                READCG = True
            else:
                data['md-solves'].append(len(LOCAL_DATA['solves']))
                data['md-solver-seconds'].append(LOCAL_DATA['seconds'] if LOCAL_DATA['solves'] else None)
                data['md-max-r2'].append(LOCAL_DATA['residual'])
                initial = LOCAL_DATA.get('initial-factors')
                data['fermion-factor-actions-initial'].append(initial)
                data['fermion-factor-actions'].append(None)
                data['fermion-factor-changes'].append(None)
                LOCAL_DATA['factors'] = 'final'
                # Close at the final action, before the next heatbath solves.
                for key, value in cg_averages(LOCAL_DATA['solves']).items():
                    data[key].append(value)
                for key, value in zip(SETTING_KEYS, SETTINGS):
                    data[key].append(value)
                for name, initial, final in zip(
                    ('kinetic', 'gauge', 'fermion'), (SKI, SGI, SFI), actions
                ):
                    data[name + '-action-initial'].append(initial)
                    data[name + '-action'].append(final)
                    data[name + '-action-change'].append(final - initial)
                READCG = False
        case 'stagSolve':
            if not READCG: return None
            LOCAL_DATA['solves'].append(float(line[1]))
            try:  # stagSolve: <iterations> <seconds>s <rate>Gf/s <final residual>
                LOCAL_DATA['seconds'] += float(line[2].rstrip('s'))
                residual = float(line[4])
                if LOCAL_DATA['residual'] is None or residual > LOCAL_DATA['residual']:
                    LOCAL_DATA['residual'] = residual
            except (IndexError, ValueError):
                pass
        case 'fermion':  # "fermion factors: ..." follows each kinetic line
            if len(line) < 3 or line[1] != 'factors:' or not LOCAL_DATA:
                return None
            values = [float(x) for x in line[2:]]
            if LOCAL_DATA.get('factors') == 'initial':
                LOCAL_DATA['initial-factors'] = values
            elif LOCAL_DATA.get('factors') == 'final' and data['fermion-factor-actions']:
                initial = data['fermion-factor-actions-initial'][-1]
                data['fermion-factor-actions'][-1] = values
                if initial is not None and len(initial) == len(values):
                    data['fermion-factor-changes'][-1] = [f - i for i, f in zip(initial, values)]
            LOCAL_DATA['factors'] = None


def check_log(data) -> None:
    """ValueError unless the log holds the output of one run with the trajectories it asked for"""
    count = len(data['dH'])
    starts = data['starting-configurations']
    requested = set(data['trajectories'])  # the run header prints the number twice
    if len(starts) > 1 or len(requested) > 1:
        raise ValueError(f'output of {max(len(starts), len(requested))} runs in one log')
    if requested and requested != {count}:
        raise ValueError(f'{count} trajectories, {requested.pop()} requested')
    if data['kinetic-action'] and len(data['kinetic-action']) != count:
        raise ValueError(f'{len(data["kinetic-action"])} action pairs for {count} trajectories')
    for key in ('spatial plaquette', 'Re[spatial Polyakov loop]'):
        if data[key] and len(data[key]) != count:
            raise ValueError(f'{len(data[key])} {key} measurements for {count} trajectories')


def parse_log(contents, file_cut, last=None):
    """per-trajectory data of one finished log; last: the log's number (its last trajectory)"""
    global READCG, MEASPLAQ, REVERSAL, LOCAL_DATA, LAYOUT, SETTINGS

    if '\x00' in contents:
        raise ValueError('found null bytes')
    if not finished(contents):
        return {}

    READCG = MEASPLAQ = REVERSAL = False
    LOCAL_DATA = {}
    reversed_dh = {}  # trajectory index -> (reversed dH, relative change of H)
    condensate = []  # per measured trajectory: estimates of its sources
    unitarity = None
    LAYOUT, SETTINGS = 2, (None, None, None, None)  # logs without "JSON input" are legacy
    start_new_trajectory = True
    data = defaultdict(list)
    for line in contents.split('\n'):
        fields = line.split()
        if not fields:
            continue
        tag = fields[0].replace(':', '')
        if tag == 'JSON' and line.lstrip().startswith('JSON input: '):
            read_layout(line.split('JSON input: ', 1)[1])
            continue
        # A reversibility check integrates the trajectory backwards between these lines; its
        # action and solver lines are not part of the trajectory.
        if line.startswith('begin reversibility check'):
            REVERSAL = True
            continue
        if REVERSAL:
            if tag == 'Reversed' and fields[1] == 'dH:':
                reversed_dh[len(data['dH'])] = [float(fields[2]), None]
            elif line.startswith('(Reversed h - initial h)/(initial h):'):
                if len(data['dH']) in reversed_dh:
                    reversed_dh[len(data['dH'])][1] = float(fields[-1])
                REVERSAL = False
            continue
        if tag == 'MEASpbp' and len(fields) >= 8 and re.fullmatch(r'\(\d+\)', fields[1]):
            source = int(fields[1].strip('()'))
            if source == 0 or not condensate:
                condensate.append([])
            condensate[-1].append(float(fields[5]) + float(fields[7]))
            continue
        if 'unitary deviation avg:' in line:
            try:
                value = float(fields[-1])
                unitarity = value if unitarity is None else max(unitarity, value)
            except ValueError:
                pass
        if tag in ('stagSolve', 'kinetic', 'fermion'):
            complicated_measurements(data, fields)
        elif tag in ('ACC', 'REJ', 'MEASplaq', 'MEASploop'):
            simple_measurements(data, fields)
        if 'kinetic:' in line:
            if not start_new_trajectory:
                data['cut'].append(file_cut)
            start_new_trajectory = not start_new_trajectory
        if 'starting configuration: ' in line:
            data['starting-configurations'].append(int(fields[-1]))
        if 'number of trajectories: ' in line:
            data['trajectories'].append(int(fields[-1]))
        if 'nodes: ' in line or 'tasks-per-node: ' in line or 'threads-per-task: ' in line:
            for key in ('nodes', 'tasks-per-node', 'threads-per-task'):
                if key + ': ' not in line:
                    continue
                try:
                    value = int(fields[-1])
                except ValueError:
                    value = 1
                data[key].append(value)
        if MARKER in line:
            data['total-time'].append(float(fields[-2]))
    check_log(data)
    count = len(data['dH'])
    if count:
        # the reversed dH of the check that preceded the accept/reject decision of trajectory k
        data['reversed-dH'] = [reversed_dh[k][0] if k in reversed_dh else None for k in range(count)]
        data['reversed-relative-H'] = [reversed_dh[k][1] if k in reversed_dh else None for k in range(count)]
        means = [statistics.mean(s) for s in condensate]
        data['chiral condensate'] = means if len(means) == count else [None] * count
        seconds = data['total-time'][-1]/count if data['total-time'] else None
        data['seconds-per-trajectory'] = [seconds] * count
        data['trajectory-number'] = ([last - count + 1 + k for k in range(count)] if last is not None
                                     else [None] * count)
        for key in EXTRA_KEYS:
            if key not in data:
                data[key] = [None] * count
        data['log-number'] = [last]
        data['unitarity-deviation-max'] = [unitarity]
    return data


def signature(st):
    # ctime catches same-size rewrites with a restored mtime, ACL changes,
    # chmod and chown. Exclude atime, which our own reads can change.
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
            st.st_mode, st.st_uid, st.st_gid]


@lru_cache(maxsize=1)
def lustre_version_function():
    for soname in ('liblustreapi.so.1', 'liblustreapi.so'):
        try:
            get_version = ctypes.CDLL(soname).llapi_get_data_version
        except (OSError, AttributeError):
            continue
        get_version.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64)
        get_version.restype = ctypes.c_int
        return get_version
    return None


def lustre_data_version(fd):
    get_version = lustre_version_function()
    if get_version is not None:
        version = ctypes.c_uint64()
        # LL_DV_RD_FLUSH includes pending data writes from other clients.
        if get_version(fd, ctypes.byref(version), 1) == 0 and version.value:
            return version.value
    return None


def read_batch(args):
    path, cut, entries = args
    result = []
    for name, cached, expected_digest in entries:
        source = os.path.join(path, name)
        if cached is not None:
            previous_stat, previous_version, previous_digest = cached
            if (expected_digest in (None, previous_digest)
                    and signature(os.stat(source)) == previous_stat):
                result.append((name, cached, None, False))
                continue

        with open(source, 'rb') as stream:
            current = signature(os.fstat(stream.fileno()))
            version = lustre_data_version(stream.fileno())
            if cached is not None and current[2] == previous_stat[2]:
                # Equal size alone is inconclusive. A data version is comparable
                # only on the same inode; chmod/chown do not advance it.
                same_version = (current[:2] == previous_stat[:2] and version is not None
                                and version == previous_version)
                if same_version or current[2] == 0:
                    if expected_digest not in (None, previous_digest):
                        raise OSError(f'{source}: supplied SHA-256 conflicts with unchanged data')
                if same_version or current[2] == 0 or expected_digest == previous_digest:
                    result.append((name, [current, version, previous_digest], None, False))
                    continue
                if expected_digest is None:
                    raise OSError(f'{source}: cannot verify whether the bytes changed; '
                                  'log not read. A current writer SHA-256 in '
                                  'the log root’s SHA256SUMS can resolve this same-size change.')
            raw = stream.read()
            digest = hashlib.sha256(raw).hexdigest()
            if expected_digest is not None and digest != expected_digest:
                raise OSError(f'{source}: bytes disagree with supplied SHA-256')
            fingerprint = [current, version, digest]
            warning = False
            try:
                contents = raw.decode(locale.getpreferredencoding(False))
                contents = contents.replace('\r\n', '\n').replace('\r', '\n')
                data = parse_log(contents, int(configuration(name) <= cut), configuration(name))
            except (IndexError, ValueError) as exc:
                data = {}
                warning = str(exc) or type(exc).__name__
        result.append((name, fingerprint, data, warning))
    return result


@lru_cache(maxsize=1)
def producer():
    return {
        'catalogue_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'python': sys.version,
        'encoding': locale.getpreferredencoding(False),
    }


def cache_context(paths):
    return {
        'format': 'hmc-catalogue-index', 'schema': SCHEMA, 'producer': producer(),
        'source': [os.path.realpath(path) for path in paths],
    }


def index_name(paths, output=None) -> str:
    # The schema is part of the name: an index of an older parser is never read. An index belongs
    # to one output file (the same logs catalogued into another folder have their own index).
    key = json.dumps([SCHEMA, [os.path.realpath(path) for path in paths]]
                     + ([os.path.realpath(output)] if output is not None else []))
    return hashlib.sha256(key.encode()).hexdigest() + '.idx'


def load_index(index, context, output):
    try:
        packed = index.read_bytes()
    except FileNotFoundError:
        return {}, None
    try:
        body = zlib.decompress(packed[32:])
        if hashlib.sha256(body).digest() != packed[:32]:
            raise ValueError('index checksum mismatch')
        manifest = json.loads(body)
        # The schema versions the parser and row layout. Keep producer hashes
        # as provenance so a CLI-only edit can reuse an existing index.
        origin = manifest['context']
        if (any(origin[key] != context[key] for key in ('format', 'schema', 'source'))
                or origin['producer']['encoding'] != context['producer']['encoding']):
            raise ValueError('incompatible cache context')
        try:
            payload = output.read_bytes()
        except FileNotFoundError:  # nothing to reuse: read every log again
            return {}, None
        if hashlib.sha256(payload).hexdigest() != manifest['catalogue_sha256']:
            raise ValueError('saved catalogue checksum mismatch')
        return manifest, payload
    except (ValueError, KeyError, TypeError, zlib.error) as exc:
        raise ValueError(f'{index}: {exc}; no logs read') from exc


def publish(path, payload, *, private=False):
    # Replace only after the full payload has been written and closed.
    if not private:
        path = path.resolve()
    path.parent.mkdir(mode=0o700 if private else 0o777, parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(temp.name)
    try:
        with temp:
            if not private:
                try:
                    with path.open('r+b') as existing:
                        previous = os.fstat(existing.fileno())
                except FileNotFoundError:
                    previous = None
                if previous is None:
                    mask = os.umask(0)
                    os.umask(mask)
                    tmp.chmod((0o666 & ~mask) | 0o070)
                else:
                    if os.fstat(temp.fileno()).st_gid != previous.st_gid:
                        os.fchown(temp.fileno(), -1, previous.st_gid)
                    # Includes POSIX ACLs on Linux. Writing afterwards sets mtime.
                    shutil.copystat(path, tmp)
            temp.write(payload)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_index(index, context, rows, overlay_digest, shadowed, output_digest, cut):
    manifest = {
        'context': context, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'catalogue_sha256': output_digest, 'overlay_sha256': overlay_digest,
        'rows': rows, 'shadowed': shadowed, 'cut': cut,
    }
    body = json.dumps(manifest, separators=(',', ':')).encode()
    # The SHA-256 prefix identifies and verifies the complete uncompressed record.
    publish(index, hashlib.sha256(body).digest() + zlib.compress(body, 3), private=True)


def cached_measurements(old_rows, previous, fields, hits):
    # Rows retain their original order. Advance over deleted/changed files too
    # so every hit points to its own slice of each saved measurement array.
    starts = [0] * len(fields)
    reused = {}
    for name, (_, counts, _, _) in old_rows.items():
        values = {}
        for i, count in enumerate(counts):
            if count:
                end = starts[i] + count
                if name in hits:
                    values[fields[i]] = previous[fields[i]][starts[i]:end]
                starts[i] = end
        if name in hits:
            reused[name] = values
    return reused


def queue_snapshot():
    try:
        return subprocess.run(
            ['squeue', '--format="%.18i %.9P %.30j %.8u %.8T %.10M %.9l %.6D %R"'],
            capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def default_cache_dir():
    # Keep the same node-local index across jobs with different Slurm TMPDIRs.
    directory = Path('/tmp', f'catalogue-cache-{os.getuid()}')
    directory.mkdir(mode=0o700, exist_ok=True)
    st = directory.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
        raise PermissionError(f'Expected a private cache directory at {directory}')
    return directory


def catalogue(volume: str, coupling: str, mass: str, smear_bc: str, *, cache_dir=None, stream='',
              roots=None, output_dir=None) -> None:
    write_catalogue(volume, coupling, mass, smear_bc, None, 1, queue_snapshot(), cache_dir,
                    stream=stream, roots=roots, output_dir=output_dir)


def write_catalogue(volume, coupling, mass, smear_bc, pool, jobs, queue, cache_dir=None, hashes=None,
                    *, stream='', roots=None, output_dir=None):
    """catalogue one stream: the ensemble, or with stream (one of FORKS) one of its forks"""
    prefix = f'{FLAVOR}{vol(volume)}b{coupling}'
    ensemble = f'{prefix}m{mass}_{smear_bc}{stream}'
    paths = [p for p in (os.path.join(root, volume, ensemble) for root in (roots or [CPATH]))
             if os.path.isdir(p)]
    if not paths:
        return
    path = paths[0]
    cut, cut_from, logs = merged_logs(paths, ensemble)
    if cut is None:
        if stream:
            print(f'Warning: no thermalization cut for {ensemble}: every trajectory is marked '
                  f'as thermalization until {os.path.join(paths[-1], "cut")} gives one')
        cut = ALL_CUT if stream else 0

    # data to be collected
    data = {
        'dH':                         [],
        'kinetic-action':             [],
        'gauge-action':               [],
        'fermion-action':             [],
        'kinetic-action-initial':     [],
        'gauge-action-initial':       [],
        'fermion-action-initial':     [],
        'kinetic-action-change':      [],
        'gauge-action-change':        [],
        'fermion-action-change':      [],
        'spatial plaquette':          [],
        'temporal plaquette':         [],
        'Re[spatial Polyakov loop]':  [],
        'Im[spatial Polyakov loop]':  [],
        'Re[temporal Polyakov loop]': [],
        'Im[temporal Polyakov loop]': [],
        'chiral condensate':          [],
        FCGKEY:                       [],
        HCGKEY:                       [],
        MCGKEY:                       [],
        'fermion-integrator':         [],
        'fermion-steps':              [],
        'gauge-integrator':           [],
        'gauge-steps':                [],
        'acceptance':                 [],
        'cut':                        [],
        'per-file-cut':               [],
        'trajectories':               [],
        'nodes':                      [],
        'tasks-per-node':             [],
        'threads-per-task':           [],
        'total-time':                 [],
        **{key: [] for key in EXTRA_KEYS + LOG_KEYS},
    }

    # Small ensembles still spread across workers. Larger ones amortize IPC
    # over several files per task. map yields batches in configuration order.
    target_batches = 4 * jobs
    batch_size = max(1, min(32, (len(logs) + target_batches - 1) // target_batches))
    output = Path(output_dir or Path(CPATH, 'hmc'), ensemble + '-info.json')
    if cache_dir is None:
        cache_dir = default_cache_dir()
    if hashes is None:
        hashes = writer_hashes(CPATH)
    context = cache_context(paths)
    index = Path(cache_dir, index_name(paths, output))
    manifest, saved = load_index(index, context, output)
    old_rows = manifest.get('rows', {})
    entries = [(name, old_rows[name][0] if name in old_rows else None,
                hashes.get(os.path.normpath(os.path.join(path, name))) if hashes else None)
               for name in logs]
    batches = ((path, cut, entries[i:i + batch_size])
               for i in range(0, len(entries), batch_size))
    results = map(read_batch, batches) if pool is None else pool.map(read_batch, batches)
    records = [record for batch in results for record in batch]
    hits = {name for name, _, values, _ in records if values is None}
    skipped = {}
    for name, _, values, warning in records:
        if values is None:
            warning = old_rows[name][2]
        if warning:
            skipped[os.path.normpath(os.path.join(path, name))] = (warning if isinstance(warning, str)
                                                                    else 'unreadable')
            print('Warning: Problem reading ' + (name if len(paths) == 1
                                                 else os.path.normpath(os.path.join(path, name))))

    # Ensemble metadata from the folder of the newest log; where the logs and the cut came from.
    newest = os.path.dirname(os.path.normpath(os.path.join(path, logs[-1]))) if logs else path
    overlay = {'running': None if queue is None else prefix in queue}
    overlay['skipped-logs'] = skipped
    overlay['thermalization-cut'] = cut if cut_from else None  # None: no cut file
    overlay['cut-file'] = cut_from and os.path.join(cut_from, 'cut')
    overlay['log-sources'] = {
        p: sum(os.path.dirname(os.path.normpath(os.path.join(path, n))) == os.path.normpath(p)
               for n in logs)
        for p in paths}
    info_path = Path(newest, ensemble + '.json')
    try:
        overlay.update(json.loads(re.sub(r'(?<=:)\s*0(\d+)', r'"\g<0>"', info_path.read_text())))
    except (FileNotFoundError, ValueError):
        print('Warning: cannot read', info_path)

    overlay_digest = hashlib.sha256(json.dumps(overlay).encode()).hexdigest()
    if (manifest and len(hits) == len(logs) and list(old_rows) == logs
            and manifest['overlay_sha256'] == overlay_digest and manifest['cut'] == cut):
        if any(old_rows[name][0] != stamp for name, stamp, _, _ in records):
            for name, stamp, _, _ in records:
                old_rows[name][0] = stamp
            save_index(index, context, old_rows, overlay_digest, manifest['shadowed'],
                       manifest['catalogue_sha256'], cut)
        print(f'unchanged hmc info: {output} ({len(hits)} logs reused)')
        return

    fields = list(data)
    reused = {}
    if hits:
        previous = json.loads(saved)
        previous.update(manifest['shadowed'])
        reused = cached_measurements(old_rows, previous, fields, hits)

    rows = {}
    for name, fingerprint, values, warning in records:
        if values is None:
            values = reused.pop(name)
            _, _, warning, starts = old_rows[name]
            if 'cut' in values:
                values['cut'] = [int(configuration(name) <= cut)] * len(values['cut'])
        else:
            starts = values.pop('starting-configurations', [])
        if starts:
            values['per-file-cut'] = [int(initial <= cut) for initial in starts]
        counts = [len(values.get(key, ())) for key in fields] if values else []
        rows[name] = [fingerprint, counts, warning, starts]
        for key, column in values.items():
            data[key].extend(column)

    # Ensemble metadata can override a measurement key in the exported JSON.
    # Keep only those hidden columns in the index so removal of an override works.
    shadowed = {key: data[key] for key in data.keys() & overlay.keys()}
    data.update(overlay)
    payload = json.dumps(data, separators=(',', ':')).encode()
    if payload != saved:
        publish(output, payload)
    save_index(index, context, rows, overlay_digest, shadowed, hashlib.sha256(payload).hexdigest(), cut)
    print(f'saved hmc info: {output} ({len(hits)} reused, {len(logs) - len(hits)} read)')


def default_jobs():
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    requested = os.environ.get('SLURM_CPUS_PER_TASK')
    if requested and requested.isdecimal() and int(requested) > 0:
        return min(available, int(requested))
    return 1 if 'SLURM_JOB_ID' in os.environ else min(8, available)


def writer_hashes(root):
    manifest = Path(root, 'SHA256SUMS')
    hashes = {}
    try:
        stream = manifest.open()
    except FileNotFoundError:
        return hashes
    with stream:
        for i, line in enumerate(stream, 1):
            match = re.fullmatch(r'([0-9a-fA-F]{64}) [ *](.+)', line.rstrip('\n'))
            if not match:
                raise ValueError(f'{manifest}:{i}: expected a sha256sum record')
            name = os.path.abspath(os.path.join(root, match[2]))
            digest = match[1].lower()
            if name in hashes and hashes[name] != digest:
                raise ValueError(f'{manifest}:{i}: conflicting checksums for {name}')
            hashes[name] = digest
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip())
    parser.add_argument('-j', '--jobs', type=int, default=default_jobs(),
                        help='worker processes on this node (default %(default)s, from Slurm or CPU affinity)')
    parser.add_argument('--root', action='append', default=[], metavar='DIR',
                        help='another log tree with the same <volume>/<ensemble>/ layout, merged after '
                             'the current directory (for example the local Big Red 200 copy); repeatable')
    parser.add_argument('--output', metavar='DIR', help='where the -info.json files go (default ./hmc)')
    args = parser.parse_args()
    roots = [CPATH] + [os.path.abspath(root) for root in args.root]
    for root in roots[1:]:
        if not os.path.isdir(root):
            parser.error(f'no directory {root}')
    jobs = args.jobs
    if jobs < 1:
        parser.error('--jobs must be at least 1')
    try:
        cache_dir = default_cache_dir()
        hashes = writer_hashes(CPATH)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    queue = queue_snapshot()
    # The single-threaded CLI can fork on Unix, avoiding concurrent Python
    # imports from shared storage when starting a large worker pool.
    method = 'fork' if 'fork' in multiprocessing.get_all_start_methods() else 'spawn'
    workers = (ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context(method))
               if jobs > 1 else nullcontext(None))
    failed = False
    with workers as pool:
        for volume, couplings in DATA.items():
            for coupling, masses in couplings.items():
                for smear_bc in SMEAR_BCS:
                    for mass, stream in ((m, s) for m in masses for s in ('',) + FORKS):
                        try:
                            write_catalogue(volume, coupling, mass, smear_bc, pool, jobs, queue,
                                            cache_dir, hashes, stream=stream, roots=roots,
                                            output_dir=args.output)
                        except (OSError, ValueError) as exc:
                            failed = True
                            print(f'Error cataloguing {volume} b{coupling} m{mass} {smear_bc}{stream}: {exc}',
                                  file=sys.stderr)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
