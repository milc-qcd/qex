"""Ensemble browser: HMC health, energy conservation and reversibility, solvers and cost, observables, gradient
flow, and Monte Carlo errors with their diagnostics.

    streamlit run data_app.py

Data: ../data/*-info.json written by tools/catalogue.py (every ensemble and fork stream found there is listed).
Optional: flow bins and the GradientFlowRGToolkit (for the production error model) through ../data/app-config.json;
see ensembles.py. `python3 ensembles.py prepare` builds the flow caches and the error calibration ahead of time.

Errors. Production errors are the toolkit's SlowModeTieredBartlett with error_of_error (variance times
F(n, tau) = E[true/estimated variance]), configured as in the
production analysis and calibrated on the flow data found (beta = 9.5 excluded, as in production). HMC series are
averaged over each saved-configuration interval (the checkpoint frequency) first, so that the estimator works in
the same units (configurations) as for the flow observables. Every other estimator is shown next to it.
"""
from __future__ import annotations

import datetime
import io
import os
import re
import zipfile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.special import erfc

import charts as ch
import ensembles as ens
import estimators as est

st.set_page_config(page_title='αs ensembles', page_icon=':material/blur_on:', layout='wide',
                   initial_sidebar_state='expanded')
DARK = getattr(getattr(st.context, 'theme', None), 'type', None) == 'dark'
ch.use_theme(DARK)
T = ch.TOKENS
CG = {'light': 'average CG iterations (fermion)', 'middle': 'average CG iterations (middle)',
      'heavy': 'average CG iterations (hasenbusch)'}
GAUSS_TAIL_4 = 6.334e-5  # P(|Z| > 4)
TITLE = r'Fermilab Lattice and MILC Collaboration $\boldsymbol{\alpha_{\mathrm{s}}(M_{Z})}$ ensembles'
INTEGRATOR = {'2MN': '2nd-order Omelyan'}
NOT_FOUND = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ensemble_not_found.png')


def style() -> None:
    accent, second = T['series'][0], T['series'][2]
    st.markdown(f"""<style>
    .block-container {{padding-top: 2.4rem; max-width: 1560px;}}
    .hero {{border-radius: 18px; padding: 20px 26px 16px; margin: 0 0 18px;
            background: linear-gradient(115deg, {accent}26 0%, {second}14 55%, transparent 100%);
            border: 1px solid {accent}40;}}
    .hero .eyebrow {{font-size: .74rem; text-transform: uppercase; letter-spacing: .14em; color: {T['ink2']};}}
    .hero .title {{font-size: 2.2rem; font-weight: 750; line-height: 1.1; margin: 6px 0 10px; letter-spacing: -.02em;}}
    .hero .chips span {{display: inline-block; padding: 3px 11px; margin: 0 6px 6px 0; border-radius: 999px;
            background: {accent}1c; border: 1px solid {accent}3d; font-size: .84rem;
            font-variant-numeric: tabular-nums;}}
    .hero .meta {{font-size: .8rem; color: {T['ink2']}; margin-top: 2px;}}
    div[data-testid="stMetricValue"] {{font-variant-numeric: tabular-nums; letter-spacing: -.01em;}}
    .small {{font-size: .86rem; color: {T['ink2']};}}
    </style>""", unsafe_allow_html=True)


# charts shown on this run, for the SVG export (the script reruns top to bottom, so this list is per run)
_EXPORT: list = []
_PLACE = ['']


def show(chart, name: str | None = None, **kw):
    _EXPORT.append((_PLACE[0], chart, name))
    return st.altair_chart(chart, **kw)


def _chart_name(spec) -> str:
    """The first chart or y-axis title found in a Vega-Lite spec."""
    if isinstance(spec, dict):
        title = spec.get('title')
        if isinstance(title, str) and title:
            return title
        for channel in ('y', 'x', 'color'):
            enc = (spec.get('encoding') or {}).get(channel)
            if isinstance(enc, dict):
                axis = enc.get('axis') if isinstance(enc.get('axis'), dict) else {}
                name = enc.get('title') or axis.get('title')
                if isinstance(name, str) and name:
                    return name
        for key in ('layer', 'hconcat', 'vconcat', 'concat'):
            for part in spec.get(key) or []:
                name = _chart_name(part)
                if name:
                    return name
    return ''


_SPELL = {'Δ': 'Delta', 'χ': 'chi', 'τ': 'tau', 'ρ': 'rho', 'ν': 'nu', 'β': 'beta', 'Γ': 'Gamma', 'σ': 'sigma',
          'λ': 'lambda', '²': '2', '³': '3', '⁴': '4', '−': '-', '/': '-over-', '.': 'p', '|': ''}


def _file_part(text: str) -> str:
    """A file-name piece: Greek letters spelled out, no periods (decimals as 'p')."""
    for symbol, word in _SPELL.items():
        text = text.replace(symbol, word)
    text = re.sub(r'[^A-Za-z0-9_-]+', '-', text)
    return re.sub(r'-+', '-', text).strip('-') or 'chart'


def svg_zip(charts: list, prefix: str) -> bytes:
    """Every chart of the page as SVG (vl-convert), in the app's light or dark colors, zipped."""
    import vl_convert as vlc
    buffer = io.BytesIO()
    surface = '#191919' if DARK else '#ffffff'
    progress = st.sidebar.progress(0.0, 'Rendering SVGs …')
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for k, (place, chart, label) in enumerate(charts):
            styled = chart.configure(background=surface, font='sans-serif').configure_axis(
                labelColor=T['ink2'], titleColor=T['ink2'], gridColor=T['grid'], domainColor=T['axis'],
                tickColor=T['axis']).configure_legend(labelColor=T['ink2'], titleColor=T['ink2']).configure_view(
                stroke=None, continuousWidth=640)
            spec = styled.to_dict()
            name = '-'.join(part for part in (_file_part(prefix), _file_part(place) if place else '', f'{k + 1:02d}',
                                              _file_part(label or _chart_name(spec))) if part)
            archive.writestr(f'{name}.svg', vlc.vegalite_to_svg(spec))
            progress.progress((k + 1)/len(charts), f'Rendering SVGs … {k + 1}/{len(charts)}')
    progress.empty()
    return buffer.getvalue()


def export_panel(prefix: str) -> None:
    """Sidebar: render every chart on this page to SVG and offer them as one zip."""
    charts = list(_EXPORT)
    side = st.sidebar
    side.markdown('### Export')
    if not charts:
        side.caption('No charts on this page.')
        return
    try:
        import vl_convert  # noqa: F401
    except ImportError:
        side.caption('SVG export needs vl-convert-python (pip install vl-convert-python).')
        return
    key = f'svg_{prefix}'
    if side.button(f'Prepare {len(charts)} SVGs', key=f'prepare_{prefix}', icon=':material/image:',
                   help='Render every chart on this page (all tabs) to SVG.'):
        st.session_state[key] = (svg_zip(charts, prefix), datetime.datetime.now().strftime('%H:%M:%S'))
    if key in st.session_state:
        data, when = st.session_state[key]
        side.download_button(f'Download SVGs (zip, {when})', data, file_name=f'{_file_part(prefix)}-svg.zip',
                             mime='application/zip', key=f'download_{prefix}', icon=':material/download:')


# data access (cached)

@st.cache_data(ttl=30, show_spinner=False)
def all_streams() -> list[ens.Stream]:
    return ens.discover()


@st.cache_resource(show_spinner=False, max_entries=24)
def _stream_data(path: str, mtime: int) -> dict:
    return ens.load_stream(path)


def stream_data(stream: ens.Stream) -> dict:
    return _stream_data(stream.path, os.stat(stream.path).st_mtime_ns)


@st.cache_resource(show_spinner='Calibrating the production error model on the flow data …')
def _calibration(key: tuple):
    return ens.calibration(all_streams())


def calibration_key() -> tuple:
    paths = [ens.find_flow_bin(s) for s in all_streams() if not s.fork and s.beta not in est.EXCLUDED_BETAS]
    return tuple(sorted(ens.stamp(p) for p in paths if p is not None))


def calibration():
    return _calibration(calibration_key())


@st.cache_resource(show_spinner='Reading the flow data …', max_entries=12)
def _flow(name: str, key: tuple):
    stream = next(s for s in all_streams() if s.name == name)
    return ens.load_flow(stream)


def flow_for(stream: ens.Stream):
    path = ens.find_flow_bin(stream)
    return None if path is None else _flow(stream.name, ens.stamp(path))


@st.cache_data(show_spinner=False, max_entries=2048)
def series_stats(x: np.ndarray, every: int, key: tuple) -> dict:
    """Estimators for one production history: configuration-interval means (every trajectories) for the
    production and the other estimators; the per-trajectory Wolff time for reference."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    blocks = est.block(x, every) if every > 1 else x
    out = est.summary(blocks, _calibration(key))
    out['n_trajectories'] = len(x)
    out['every'] = every
    if len(x) >= 8:
        g = est.gamma_method(x)
        out['tau_trajectories'], out['tau_trajectories_error'] = float(g.tau[0]), float(g.tau_error[0])
    variance = out.get('production', out.get('bartlett', np.nan))
    out['error'] = float(np.sqrt(variance)) if np.isfinite(variance) else np.nan
    out['error_name'] = 'production' if 'production' in out else 'Bartlett (tier lag)'
    return out


# selection

def pick_stream() -> ens.Stream | None:
    streams = all_streams()
    if not streams:
        return None
    by_name = {s.name: s for s in streams}
    wanted = by_name.get(st.query_params.get('ensemble', ''))
    state = st.session_state
    if wanted and 'L' not in state:
        state.update(L=wanted.L, beta=wanted.beta, mass=wanted.mass, action=wanted.action,
                     fork=wanted.fork or 'main')
    side = st.sidebar
    side.markdown('### Ensemble')
    volumes = sorted({s.L for s in streams})
    if state.get('L') not in volumes:
        state['L'] = 32 if 32 in volumes else volumes[0]
    side.pills('Volume', volumes, format_func=lambda L: f'{L}³', key='L', required=True)
    pool = [s for s in streams if s.L == state['L']]
    betas = sorted({s.beta for s in pool}, reverse=True)
    if state.get('beta') not in betas:
        state['beta'] = betas[0]
    side.selectbox('β = 6/g₀²', betas, format_func=lambda b: f'{b:g}', key='beta')
    pool = [s for s in pool if s.beta == state['beta']]
    masses = sorted({s.mass for s in pool})
    if state.get('mass') not in masses:
        state['mass'] = masses[0]
    side.pills('Valence = sea mass am', masses, format_func=lambda m: f'{m:g}', key='mass', required=True)
    pool = [s for s in pool if s.mass == state['mass']]
    actions = sorted({s.action for s in pool})
    if state.get('action') not in actions:
        state['action'] = actions[0]
    if len(actions) > 1:
        side.pills('Action', actions, key='action', required=True)
    pool = [s for s in pool if s.action == state['action']]
    forks = sorted({s.fork or 'main' for s in pool}, key=lambda f: (f != 'main', f))
    if state.get('fork') not in forks:
        state['fork'] = forks[0]
    if len(forks) > 1:
        side.pills('Stream', forks, key='fork', required=True,
                   help='main: the ensemble\'s own chain; -b, -c, ...: forks, catalogued separately')
    stream = next(s for s in pool if (s.fork or 'main') == state['fork'])
    st.query_params['ensemble'] = stream.name
    return stream


def thermalization_mask(data: dict, cut: int | None) -> np.ndarray:
    c, n = data['columns'], data['n']
    file_mask = c.get('cut', np.zeros(n)) > 0
    numbers = c.get('trajectory-number')
    if cut is None or numbers is None or not np.isfinite(numbers).all():
        return file_mask
    return numbers <= cut


def x_axis(data: dict) -> np.ndarray:
    numbers = data['columns'].get('trajectory-number')
    if numbers is not None and np.isfinite(numbers).all():
        return numbers
    return np.arange(1, data['n'] + 1, dtype=float)


# pieces of the page

def hero(stream: ens.Stream, data: dict) -> None:
    meta = data['meta']
    when = datetime.datetime.fromtimestamp(os.path.getmtime(stream.path)).strftime('%Y-%m-%d %H:%M')
    sources = meta.get('log-sources') or {}
    where = ' · '.join(f'{n} logs from {os.path.basename(os.path.dirname(os.path.dirname(p)))}/'
                       f'…/{os.path.basename(p)}' for p, n in sources.items()) or 'log sources not recorded'
    fermion = meta.get('fermion') or {}
    if 'levels' in fermion:
        level = fermion['levels'][0]
        chain = ' · '.join('det ' + ('/'.join(f'{m:g}' for m in f['masses'])) for f in level['factors'])
        integ = f"{level['integrator']} × {level['steps']}"
    else:
        chain = f"Hasenbusch {meta.get('action', {}).get('hasenbusch-mass', '?')}"
        integ = f"{fermion.get('integrator', '?')} × {fermion.get('steps', '?')}"
    gauge = meta.get('gauge') or {}
    chips = [f'β = {stream.beta:g}', f'am = {stream.mass:g}', stream.action,
             'main stream' if not stream.fork else f'fork {stream.fork}', f'fermion {integ}',
             f"gauge {gauge.get('integrator', '?')} × {gauge.get('steps', '?')}", chain]
    st.markdown(f"""<div class="hero"><div class="eyebrow">N<sub>f</sub> = 4 · {stream.action} · boundary pppa</div>
      <div class="title">{stream.L}³ × {stream.T}</div>
      <div class="chips">{''.join(f'<span>{c}</span>' for c in chips)}</div>
      <div class="meta">{stream.name} · catalogued {when} · {where}</div></div>""", unsafe_allow_html=True)


def status(label: str, good: bool | None, help: str) -> None:
    if good is None:
        st.badge(label, icon=':material/help:', color='gray', help=help)
    elif good:
        st.badge(label, icon=':material/check_circle:', color='green', help=help)
    else:
        st.badge(label, icon=':material/warning:', color='orange', help=help)


def energy_metrics(data: dict, production: np.ndarray, every: int, key: tuple) -> dict:
    c = data['columns']
    dh = c['dH'][production]
    dh = dh[np.isfinite(dh)]
    out = {'n': len(dh)}
    if len(dh) < 8:
        return out
    mu, var = float(dh.mean()), float(dh.var(ddof=1))
    out.update(mu=mu, var=var, ratio=2*mu/var if var > 0 else np.nan, max=float(np.abs(dh).max()))
    blocks = max(20, min(200, len(dh)//max(every, 1)))
    out['ratio_error'] = jackknife(dh, lambda x: 2*x.mean()/x.var(ddof=1), blocks)
    out['creutz'] = series_stats(np.exp(-dh), every, key)
    out['mu_stats'] = series_stats(dh, every, key)
    acc = c.get('acceptance', np.full(data['n'], np.nan))[production]
    out['acceptance'] = float(np.nanmean(acc))
    out['acceptance_metropolis'] = float(np.minimum(1.0, np.exp(-dh)).mean())
    out['acceptance_predicted'] = float(erfc(np.sqrt(mu)/2)) if mu > 0 else np.nan
    z = (dh - mu)/np.sqrt(var)
    out['tails'] = int((np.abs(z) > 4).sum())
    out['tails_expected'] = len(dh)*GAUSS_TAIL_4
    return out


def jackknife(x: np.ndarray, f, blocks: int) -> float:
    n = len(x)//blocks*blocks
    if n < 2*blocks:
        return np.nan
    pieces = x[:n].reshape(blocks, -1)
    values = np.array([f(np.delete(pieces, i, 0).ravel()) for i in range(blocks)])
    return float(np.sqrt((blocks - 1)/blocks*((values - values.mean())**2).sum()))


def kpis(stream, data, production, energy, key, every) -> None:
    c = data['columns']
    n_prod = int(production.sum())
    cols = st.columns(6)
    cols[0].metric('Production', f'{n_prod:,} traj', f'+ {data["n"] - n_prod:,} thermalization',
                   delta_color='off', delta_arrow='off', border=True,
                   help='Trajectories after the thermalization cut, and before it.')
    if energy.get('n', 0) >= 8:
        cols[1].metric('Acceptance', f"{energy['acceptance']:.1%}",
                       f"predicted {energy['acceptance_predicted']:.1%}", delta_color='off', delta_arrow='off', border=True,
                       help='Fraction of accepted trajectories, and the prediction from ⟨ΔH⟩ for Gaussian ΔH.')
        cr = energy['creutz']
        pull = (cr['mean'] - 1)/cr['error'] if cr['error'] > 0 else np.nan
        cols[2].metric('⟨e^−ΔH⟩', est.format_value(cr['mean'], cr['error']), f'{pull:+.1f}σ from 1',
                       delta_color='off', delta_arrow='off', border=True,
                       help=f"Creutz's equality ⟨e^−ΔH⟩ = 1; error: {cr['error_name']}.")
        ratio = est.format_value(energy['ratio'], energy['ratio_error'])
        cols[3].metric('2⟨ΔH⟩ / Var ΔH', ratio if len(ratio) <= 9 else f"{energy['ratio']:.2g}",
                       f"± {energy['ratio_error']:.2g} (Gaussian: 1)", delta_color='off', delta_arrow='off', border=True,
                       help='Reversibility and area preservation give ⟨e^−ΔH⟩ = 1; for Gaussian ΔH this fixes '
                            '⟨ΔH⟩ = Var(ΔH)/2. Jackknife error over blocks.')
    plaquette = 0.5*(c['spatial plaquette'] + c['temporal plaquette'])
    sp = series_stats(plaquette[production], every, key)
    if 'tau_trajectories' in sp:
        cols[4].metric('τ_int plaquette', f"{sp['tau_trajectories']:.1f} traj",
                       (f"{sp['tau']*every:.0f} traj from {every}-traj means" if 'tau' in sp
                        else f'too few {every}-traj means'), delta_color='off', delta_arrow='off', border=True,
                       help='Wolff automatic window on the per-trajectory series, and on the means over each '
                            'saved-configuration interval (in trajectories).')
    seconds = c.get('seconds-per-trajectory')
    if seconds is not None and np.isfinite(seconds[production]).any():
        s = float(np.nanmedian(seconds[production]))
        cg = np.nanmean(c[CG['light']][production]) if CG['light'] in c else np.nan
        cols[5].metric('Wall time / traj', f'{s/60:.0f} min' if s >= 600 else f'{s/60:.1f} min',
                       f'light CG {cg:,.0f}', delta_color='off', delta_arrow='off',
                       border=True, help='Median wall time per trajectory (log total time over its trajectories).')


def statuses(stream, data, production, energy, every, key) -> None:
    meta = data['meta']
    row = st.container(horizontal=True, gap='small')
    with row:
        cut_file = meta.get('thermalization-cut')
        status('cut file' if cut_file is not None else 'no cut file', cut_file is not None,
               'Thermalization cut from the stream\'s cut file. Without one, a fork is all thermalization.')
        if energy.get('n', 0) >= 8:
            cr = energy['creutz']
            pull = abs(cr['mean'] - 1)/cr['error'] if cr['error'] > 0 else np.inf
            status(f'Creutz {pull:.1f}σ', pull < 2.5, '|⟨e^−ΔH⟩ − 1| in units of its production error.')
            r = energy['ratio']
            dev = abs(r - 1)/energy['ratio_error'] if energy['ratio_error'] > 0 else np.inf
            status(f'2⟨ΔH⟩/Var {r:.2f}', dev < 2.5, 'Consistency of the mean and variance of ΔH (1 for Gaussian ΔH).')
            status(f"{energy['tails']} ΔH beyond 4σ (exp. {energy['tails_expected']:.1f})",
                   energy['tails'] <= max(3, 3*energy['tails_expected']),
                   'Count of trajectories with |ΔH − ⟨ΔH⟩| > 4 standard deviations, against the Gaussian expectation.')
        light = data['columns'].get(CG['light'])
        if light is not None and np.isfinite(light).sum() > 40:
            d, suggested = mser_cut(data, light, every)
            cut = meta.get('thermalization-cut')
            if suggested is not None:
                status(f'MSER cut {suggested:,}', cut is None or suggested <= (cut or 0) + every,
                       'MSER (White 1997) on the light-solve CG iterations averaged per log, as for the December 14 '
                       'cuts; flagged when it would cut later than the cut file.')
        skipped = meta.get('skipped-logs') or {}
        status(f'{len(skipped)} logs skipped', len(skipped) == 0,
               'Logs the catalogue did not use (duplicated output, lost lines, null bytes); see Provenance.')
        reversed_dh = data['columns'].get('reversed-dH')
        if reversed_dh is not None and np.isfinite(reversed_dh).any():
            status(f'{int(np.isfinite(reversed_dh).sum())} reversibility checks', True,
                   'Trajectories integrated back to their start; see Energy & reversibility.')


def mser_cut(data: dict, series: np.ndarray, every: int):
    """MSER on per-log means of a series (trajectory numbers end each log): (index, last cut trajectory)."""
    numbers = x_axis(data)
    ok = np.isfinite(series)
    x, s = numbers[ok], series[ok]
    logs = np.floor((x - 1)/every).astype(int)
    edges = np.flatnonzero(np.diff(logs)) + 1
    groups = np.split(np.arange(len(x)), edges)
    means = np.array([s[g].mean() for g in groups])
    ends = np.array([x[g].max() for g in groups])
    d, _ = est.mser(means)
    return d, (int(ends[d - 1]) if d > 0 else 0)


# tabs

def header(name: str, s: dict) -> str:
    """'name · mean(error) · τ = tau(error)' as in the history titles (τ per trajectory, Wolff window)."""
    text = f'**{name}**'
    if s.get('error') and np.isfinite(s['error']):
        text += f"  ·  {est.format_value(s['mean'], s['error'])}"
    if np.isfinite(s.get('tau_trajectories', np.nan)):
        text += f"  ·  τ = {s['tau_trajectories']:.2f}({s['tau_trajectories_error']:.2f})"
    return text


def tab_overview(data, production, numbers, thermal, every, key) -> None:
    c = data['columns']
    plaquette = 0.5*(c['spatial plaquette'] + c['temporal plaquette'])
    polyakov = np.hypot(c['Re[temporal Polyakov loop]'], c['Im[temporal Polyakov loop]'])
    panels = [('plaquette', plaquette), ('light CG iterations / solve', c.get(CG['light'])),
              ('ΔH', c['dH']), ('|P| temporal', polyakov)]
    left, right = st.columns(2, gap='medium')
    for i, (name, y) in enumerate(panels):
        if y is None or not np.isfinite(y).any():
            continue
        s = series_stats(y[production], every, key) if production.any() else {}
        with (left if i % 2 == 0 else right):
            st.markdown(header(name, s))
            show(ch.history(numbers, y, thermal, title=name, mean=s.get('mean'), error=s.get('error'),
                                       zero=0.0 if name == 'ΔH' else None), width='stretch')


def tab_energy(data, production, numbers, thermal, energy, every, key) -> None:
    c = data['columns']
    if energy.get('n', 0) < 8:
        st.info('Too few production trajectories for energy diagnostics.')
        return
    acceptance_section(data, production, numbers, energy)
    a, b = st.columns([3, 2], gap='large')
    with a:
        st.markdown('#### ΔH history')
        show(ch.history(numbers, c['dH'], thermal, title='ΔH', mean=energy['mu_stats']['mean'],
                                   error=energy['mu_stats']['error'], zero=0.0), width='stretch')
    with b:
        st.markdown('#### ΔH distribution')
        show(dh_distribution(c['dH'][production], energy), width='stretch')
        st.caption('Bars: production ΔH. Lines: the Gaussian with the measured mean and variance, and the one with '
                   'mean Var/2 that ⟨e^−ΔH⟩ = 1 implies for Gaussian ΔH.')
    cols = st.columns(4)
    cols[0].metric('⟨ΔH⟩', est.format_value(energy['mu_stats']['mean'], energy['mu_stats']['error']), border=True)
    cols[1].metric('Var ΔH / 2', f"{energy['var']/2:.4g}", border=True)
    cols[2].metric('⟨min(1, e^−ΔH)⟩', f"{energy['acceptance_metropolis']:.1%}",
                   f"measured {energy['acceptance']:.1%}", delta_color='off', delta_arrow='off', border=True)
    cols[3].metric('largest |ΔH|', f"{energy['max']:.3g}", border=True)

    dh = c['dH']
    columns = st.columns(2, gap='medium')
    for column, (name, y, zero) in zip(columns, (('dH²', dh*dh, None), ('exp(−dH)', np.exp(-dh), 1.0))):
        s = series_stats(y[production], every, key)
        with column:
            st.markdown(header(name, s))
            show(ch.history(numbers, y, thermal, title=name, mean=s['mean'], error=s.get('error'),
                                       zero=zero), width='stretch')
    creutz_section(np.exp(-dh[production]), every, key)
    ds = c['kinetic-action-change'] + c['gauge-action-change'] + c['fermion-action-change']
    if np.isfinite(ds[production]).any():
        y = ds*np.exp(-dh)
        s = series_stats(y[production], every, key)
        st.markdown(header('dS exp(−dH)', s))
        show(ch.history(numbers, y, thermal, title='dS exp(−dH)', mean=s['mean'], error=s.get('error')),
                        width='stretch')
        st.caption('The change in the action weighted by the Boltzmann factor should be Gaussian '
                   '(dS = kinetic + gauge + fermion change over the trajectory).')

    st.markdown('#### Energy budget per trajectory')
    budget = energy_budget(data, production)
    if budget is not None:
        left, right = st.columns([3, 2], gap='large')
        with left:
            show(ch.bars(budget, 'term', 'sd', title='standard deviation of the change over a trajectory',
                                    log=True), width='stretch')
        with right:
            st.dataframe(budget.style.format({'mean': '{:+.4g}', 'sd': '{:.4g}', 'corr with ΔH': '{:+.3f}'}),
                         hide_index=True, width='stretch')
        st.caption('Changes of each term between the start and the end of the trajectory. The kinetic and potential '
                   'changes cancel to ΔH; the factor rows show which pseudofermion action carries the integration '
                   'error.')

    st.markdown('#### Creutz equality as statistics accumulate')
    show(creutz_running(c['dH'][production], every, key), width='stretch')
    st.caption('Mean of e^−ΔH over the first n production trajectories with its production error.')

    st.markdown('#### Explicit reversibility checks')
    rev = c.get('reversed-dH')
    if rev is not None and np.isfinite(rev).any():
        ok = np.isfinite(rev)
        frame = pd.DataFrame({'trajectory': numbers[ok], 'reversed ΔH': rev[ok],
                              'relative H change': c['reversed-relative-H'][ok], 'ΔH': c['dH'][ok]})
        frame['reversal error / |ΔH|'] = np.abs(frame['reversed ΔH'] + frame['ΔH'])/np.abs(frame['ΔH'])
        st.dataframe(frame, hide_index=True, width='stretch')
        st.caption('A trajectory integrated back from its end: "relative H change" is (H_back − H_start)/H_start; a '
                   'reversal error small against 1 and against the trajectory\'s own ΔH is the tolerance to judge it.')
    else:
        st.markdown('<div class="small">No reversibility checks in these logs. Runs with "reversibility-check": '
                    '{"frequency": N} in their JSON input report them, and the catalogue picks them up.</div>',
                    unsafe_allow_html=True)


def acceptance_section(data, production, numbers, energy) -> None:
    """Cumulative acceptance rate over production and the acceptance predictions."""
    c = data['columns']
    acc = c['acceptance'][production]
    if not np.isfinite(acc).any():
        return
    rate = float(np.nanmean(acc))
    st.markdown(f'#### Acceptance  ·  acceptance rate = {rate:.4f}')
    domain = [float(np.nanmin(numbers)), float(np.nanmax(numbers))] if len(numbers) else None
    show(ch.cumulative_acceptance(numbers[production], acc, x_domain=domain), width='stretch')
    dh = c['dH'][production]
    dh = dh[np.isfinite(dh)]
    p_dh2 = float(erfc(np.sqrt(np.mean(dh*dh)/8.0)))
    left, right = st.columns(2, gap='large')
    with left:
        st.markdown('Cumulative acceptance rate (blue) from the start of production (black line); its last value '
                    '(orange) is quoted as the acceptance rate. From Creutz\'s equality, the predicted acceptance '
                    'rate (on large volumes) is')
        st.latex(r'P \approx \mathrm{erfc}\bigg[\Big(\tfrac{1}{8}\big\langle \mathrm{d}\mathcal{H}^2 '
                 r'\big\rangle\Big)^{1/2}\bigg]'
                 rf'= {100*p_dh2:.1f}\%,')
        st.latex(r'P \approx \mathrm{erfc}\Big[\tfrac{1}{2}\big\langle \mathrm{d}\mathcal{H}'
                 r'\big\rangle^{1/2}\Big]'
                 rf'= {100*energy["acceptance_predicted"]:.1f}\%')
    with right:
        st.markdown('The average acceptance rate is')
        st.latex(r'P = \big\langle \min\!\big(1, e^{-\mathrm{d}\mathcal{H}}\big) \big\rangle'
                 rf'= {100*energy["acceptance_metropolis"]:.1f}\%')
        st.markdown(f'against the measured {100*rate:.1f}%.')


def _bootstrap_means(x: np.ndarray, resamples: int, seed: int = 20261228) -> np.ndarray:
    """Means of independent resamples with replacement (chunked so memory stays near 16 MB)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    out = np.empty(resamples)
    chunk = max(1, int(2_000_000//max(n, 1)))
    for start in range(0, resamples, chunk):
        m = min(chunk, resamples - start)
        out[start:start + m] = x[rng.integers(0, n, size=(m, n))].mean(1)
    return out


@st.cache_data(show_spinner=False, max_entries=256)
def bootstrap_distribution(x: np.ndarray, resamples: int = 5000) -> np.ndarray:
    return _bootstrap_means(np.asarray(x, float), resamples)


@st.cache_data(show_spinner=False, max_entries=256)
def creutz_cut_scan(w: np.ndarray, every: int, key: tuple, resamples: int = 1000) -> pd.DataFrame:
    """⟨exp(−dH)⟩ after removing the first `cut` production trajectories, cut = 0, 250, ..., n − 500, with
    the bootstrap error (independent resampling) and the production error."""
    rows = []
    for cut in range(0, len(w) - 500, 250):
        tail = w[cut:]
        boot = _bootstrap_means(tail, resamples)
        s = series_stats(tail, every, key)
        rows.append({'cut': cut, 'mean': float(tail.mean()), 'bootstrap': float(boot.std(ddof=1)),
                     'production': s.get('error', np.nan)})
    return pd.DataFrame(rows)


def creutz_section(w: np.ndarray, every: int, key: tuple) -> None:
    w = w[np.isfinite(w)]
    if len(w) < 16:
        return
    boot = bootstrap_distribution(w)
    s = series_stats(w, every, key)
    st.markdown("#### Creutz's equality")
    st.markdown('In the infinite-statistics limit')
    st.latex(r'\big\langle \exp(-\mathrm{d}\mathcal{H}) \big\rangle = 1,')
    st.markdown(f"sometimes referred to as Creutz's equality. We get: "
                f"**{est.format_value(float(boot.mean()), float(boot.std(ddof=1)))}** (bootstrap, independent "
                f"resampling) and **{est.format_value(s['mean'], s.get('error', np.nan))}** (production error).")
    left, right = st.columns(2, gap='large')
    with left:
        counts, edges = np.histogram(boot, bins=25)
        frame = pd.DataFrame({'lo': edges[:-1], 'hi': edges[1:], 'frequency': counts, 'zero': 0})
        show(alt.Chart(frame).mark_rect(color=T['series'][0], opacity=0.8).encode(
            x=alt.X('lo:Q', title='exp(−dH) (bootstrap mean)', scale=alt.Scale(zero=False)), x2='hi:Q',
            y=alt.Y('zero:Q', title='frequency'), y2='frequency:Q',
            tooltip=[alt.Tooltip('lo:Q', format='.5f'), alt.Tooltip('hi:Q', format='.5f'), 'frequency:Q'])
            .properties(height=230, title='Bootstrap distribution'), width='stretch')
    with right:
        if len(w) > 1500:
            scan = creutz_cut_scan(w, every, key)
            kind = st.segmented_control('Error', ['bootstrap', 'production'], default='bootstrap',
                                        key='creutz_error') or 'bootstrap'
            scan = scan.assign(lo=scan['mean'] - scan[kind], hi=scan['mean'] + scan[kind])
            base = alt.Chart(scan).encode(x=alt.X('cut:Q', title='additional cut (production trajectories)'))
            chart = alt.layer(
                base.mark_rule(color=T['series'][0], strokeWidth=1.5).encode(
                    y=alt.Y('lo:Q', title='mean exp(−dH)', scale=alt.Scale(zero=False)), y2='hi:Q'),
                base.mark_point(filled=True, size=50, color=T['series'][0]).encode(
                    y='mean:Q', tooltip=['cut:Q', alt.Tooltip('mean:Q', format='.5f'),
                                         alt.Tooltip(f'{kind}:Q', format='.2g', title='error')]),
                alt.Chart(pd.DataFrame({'y': [1.0]})).mark_rule(color=T['ink2'], strokeDash=[4, 3]).encode(y='y:Q'))
            show(chart.properties(height=230), width='stretch')
        else:
            st.markdown('<div class="small">The scan over additional cuts needs more than 1500 production '
                        'trajectories.</div>', unsafe_allow_html=True)


def tab_actions(data, production, numbers, thermal, every, key) -> None:
    """Kinetic, gauge and fermion actions and their changes weighted by exp(−dH)."""
    c = data['columns']
    weight = np.exp(-c['dH'])
    blocks = (('Kinetic action information', 'kinetic-action', 'P²', 'kinetic-action-change', 'dP² exp(−dH)'),
              ('Gauge action information', 'gauge-action', 'S_g', 'gauge-action-change', 'dS_g exp(−dH)'),
              ('Fermion action information', 'fermion-action', 'S_f', 'fermion-action-change', 'dS_f exp(−dH)'))
    for heading, value, label, change, change_label in blocks:
        st.markdown(f'#### {heading}')
        left, right = st.columns(2, gap='medium')
        for column, name, y in ((left, label, c[value]), (right, change_label, c[change]*weight)):
            with column:
                if not np.isfinite(y).any():
                    st.markdown(f'<div class="small">{name}: not in these logs.</div>', unsafe_allow_html=True)
                    continue
                s = series_stats(y[production], every, key) if production.any() else {}
                st.markdown(header(name, s))
                show(ch.history(numbers, y, thermal, title=name, mean=s.get('mean'),
                                           error=s.get('error')), width='stretch')
    factors = c.get('fermion-factor-actions')
    if factors is not None and np.isfinite(factors).any():
        st.markdown('#### Fermion action per pseudofermion factor')
        names = factor_labels(data['meta'], factors.shape[1])
        left, right = st.columns(2, gap='medium')
        for j in range(factors.shape[1]):
            y = factors[:, j]
            if not np.isfinite(y).any():
                continue
            s = series_stats(y[production], every, key) if production.any() else {}
            with (left if j % 2 == 0 else right):
                st.markdown(header(names[j], s))
                show(ch.history(numbers, y, thermal, title=names[j], mean=s.get('mean'),
                                           error=s.get('error')), width='stretch')


HISQ_ACTION = """- plaquette coefficient: 1
- rectangle coefficent: -1/20
- tadpole: 1
- fat7 (level 1)
  - one link: 1/8
  - three link: 1/16
  - five link: 1/64
  - seven link: 1/384
  - lepage: 0.0
- fat7 (level 2)
  - one link: 1
  - three link: 1/16
  - five link: 1/64
  - seven link: 1/384
  - lepage: -1/8
- naik: -1/24
- unitary projection: Cayley-Hamilton"""


def sidebar_summary(stream: ens.Stream, data: dict, production: np.ndarray) -> None:
    meta = data['meta']
    running = meta.get('running')
    running = 'unknown (catalogued without a Slurm queue)' if running is None else running
    when = datetime.datetime.fromtimestamp(os.path.getmtime(stream.path))
    hmc = meta.get('hmc') or {}
    fermion = meta.get('fermion') or {}
    gauge = meta.get('gauge') or {}
    action = meta.get('action') or {}
    name = lambda code: INTEGRATOR.get(code, code)
    lines = ['## Summary', f'- configurations: {int(production.sum())}', f'- running: {running}',
             f'- last update: {when}', '', '## Molecular Dynamics',
             f"- trajectory length: {hmc.get('trajectory-length', '?')}"]
    if 'levels' in fermion:
        for j, level in enumerate(fermion['levels']):
            fields = ', '.join('det[' + '/'.join(f'{m:g}' for m in f['masses']) + ']' for f in level['factors'])
            lines += [f'- outer integrator (level {j})', f'  - fields: {fields}',
                      f"  - algorithm: {name(level.get('integrator', '?'))}", f"  - steps: {level.get('steps', '?')}"]
    else:
        lines += ['- outer integrator', '  - fields: fermion and Hasenbusch',
                  f"  - algorithm: {name(fermion.get('integrator', '?'))}", f"  - steps: {fermion.get('steps', '?')}"]
    lines += ['- inner integrator', '  - fields: gauge', f"  - algorithm: {name(gauge.get('integrator', '?'))}",
              f"  - steps: {gauge.get('steps', '?')}*", '', '## Action']
    if 'hasenbusch-mass' in action:
        lines.append(f"- Hasenbusch mass: {action['hasenbusch-mass']}")
    if stream.action == 'HISQ':
        lines.append(HISQ_ACTION)
    else:
        lines += [f'- {k}: {v}' for k, v in action.items()]
    lines += ['', '--------', '', '*per outer integrator gauge field update']
    st.sidebar.markdown('\n'.join(lines))


def dh_distribution(dh: np.ndarray, energy: dict) -> alt.Chart:
    dh = dh[np.isfinite(dh)]
    lo, hi = np.quantile(dh, [0.001, 0.999])
    counts, edges = np.histogram(dh, bins=50, range=(lo, hi))
    width = edges[1] - edges[0]
    frame = pd.DataFrame({'lo': edges[:-1], 'hi': edges[1:], 'density': counts/(len(dh)*width)})
    grid = np.linspace(lo, hi, 200)
    mu, var = energy['mu'], energy['var']
    gauss = lambda m: np.exp(-(grid - m)**2/(2*var))/np.sqrt(2*np.pi*var)
    curves = pd.concat([pd.DataFrame({'ΔH': grid, 'density': gauss(mu), 'model': 'measured mean'}),
                        pd.DataFrame({'ΔH': grid, 'density': gauss(var/2), 'model': 'mean = Var/2'})])
    frame['zero'] = 0.0
    bars = alt.Chart(frame).mark_rect(color=T['muted'], opacity=0.8).encode(
        x=alt.X('lo:Q', title='ΔH'), x2='hi:Q', y=alt.Y('zero:Q', title='density'), y2='density:Q',
        tooltip=[alt.Tooltip('lo:Q', format='.4g'), alt.Tooltip('hi:Q', format='.4g'),
                 alt.Tooltip('density:Q', format='.3g')])
    lines = alt.Chart(curves).mark_line(strokeWidth=2).encode(
        x='ΔH:Q', y='density:Q', strokeDash=alt.StrokeDash('model:N', legend=alt.Legend(orient='top-left', title=None)),
        color=alt.Color('model:N', scale=alt.Scale(range=T['series'][:2]), legend=None))
    return (bars + lines).properties(height=250)


def energy_budget(data: dict, production: np.ndarray) -> pd.DataFrame | None:
    c = data['columns']
    if 'kinetic-action-change' not in c:
        return None
    dh = c['dH'][production]
    terms = [('kinetic', c['kinetic-action-change'][production]),
             ('gauge', c['gauge-action-change'][production]),
             ('fermion', c['fermion-action-change'][production])]
    factors = c.get('fermion-factor-changes')
    if factors is not None:
        masses = factor_labels(data['meta'], factors.shape[1])
        for j in range(factors.shape[1]):
            terms.append((f'  fermion factor {masses[j]}', factors[production, j]))
    terms.append(('ΔH (total)', dh))
    rows = []
    for name, v in terms:
        ok = np.isfinite(v) & np.isfinite(dh)
        if ok.sum() < 8:
            continue
        rows.append({'term': name, 'mean': float(v[ok].mean()), 'sd': float(v[ok].std(ddof=1)),
                     'corr with ΔH': float(np.corrcoef(v[ok], dh[ok])[0, 1]) if v[ok].std() > 0 else np.nan})
    return pd.DataFrame(rows) if rows else None


def factor_labels(meta: dict, count: int) -> list[str]:
    fermion = meta.get('fermion') or {}
    if 'levels' in fermion:
        names = ['det[' + '/'.join(f'{m:g}' for m in f['masses']) + ']' for f in fermion['levels'][0]['factors']]
    else:  # legacy input: alphas.nim builds [mass, hasenbusch-mass] first, then [hasenbusch-mass]
        action = meta.get('action') or {}
        num = lambda v: f'{v:g}' if isinstance(v, (int, float)) else str(v)
        m = num(action.get('mass', '?'))
        h = action.get('hasenbusch-mass')
        names = [f'det[{m}/{num(h)}]', f'det[{num(h)}]'] if h is not None else [f'det[{m}]']
    return (names + [f'#{j + 1}' for j in range(count)])[:count]


def creutz_running(dh: np.ndarray, every: int, key: tuple) -> alt.Chart:
    w = np.exp(-dh[np.isfinite(dh)])
    sizes = np.unique(np.round(np.geomspace(max(8*every, 40), len(w), 30)).astype(int))
    rows = []
    for n in sizes:
        s = series_stats(w[:n], every, key)
        if np.isfinite(s.get('error', np.nan)):
            rows.append({'trajectories': n, 'mean': s['mean'], 'lo': s['mean'] - s['error'],
                         'hi': s['mean'] + s['error']})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return alt.Chart(pd.DataFrame({'x': []})).mark_point()
    chart = ch.lines(frame, 'trajectories', 'mean', title_x='production trajectories used', title_y='⟨e^−ΔH⟩',
                     band=('lo', 'hi'), log_x=True, height=220)
    return chart + alt.Chart(pd.DataFrame({'y': [1.0]})).mark_rule(color=T['ink2'], strokeDash=[4, 3]).encode(y='y:Q')


def tab_solvers(data, production, numbers, thermal, every, key) -> None:
    c = data['columns']
    present = [(name, c[k]) for name, k in CG.items() if k in c and np.isfinite(c[k]).any()]
    if present:
        st.markdown('#### CG iterations per solve, by pseudofermion factor')
        frames = []
        for name, y in present:
            points, envelope = ch._decimate(numbers, y, np.where(thermal, 't', 'p'))
            frames.append(points.assign(factor=name))
        frame = pd.concat(frames)
        show(ch.lines(frame, 'x', 'y', 'factor', title_x='trajectory', title_y='CG iterations per solve',
                                 log_y=True, height=260), width='stretch')
        rows = []
        for name, y in present:
            s = series_stats(y[production], every, key)
            rows.append({'factor': name, 'mean': s['mean'], 'error': s.get('error', np.nan),
                         'τ_int (traj)': s.get('tau_trajectories', np.nan), 'MSER index': s.get('mser', np.nan)})
        st.dataframe(pd.DataFrame(rows).style.format({'mean': '{:,.1f}', 'error': '{:.3g}', 'τ_int (traj)': '{:.1f}'}),
                     hide_index=True, width='stretch')
    a, b = st.columns(2, gap='large')
    r2 = c.get('md-max-r2')
    with a:
        if r2 is not None and np.isfinite(r2).any():
            st.markdown('#### Largest final r² of the MD solves')
            show(ch.history(numbers, np.log10(r2), thermal, title='log₁₀ r²', hist=False),
                            width='stretch')
            st.caption('Per trajectory, the largest final squared residual of the force solves: the solver '
                       'tolerance that bounds the reversibility of the integration.')
    seconds = c.get('seconds-per-trajectory')
    solver = c.get('md-solver-seconds')
    with b:
        if seconds is not None and np.isfinite(seconds).any():
            st.markdown('#### Wall time per trajectory')
            show(ch.history(numbers, seconds/60, thermal, title='minutes', hist=False), width='stretch')
            if solver is not None and np.isfinite(solver).any():
                share = np.nanmedian(solver[production]/seconds[production]) if production.any() else np.nan
                st.caption(f'Molecular-dynamics solves take {share:.0%} of the wall time (median).')
    if seconds is not None and production.any():
        plaquette = 0.5*(c['spatial plaquette'] + c['temporal plaquette'])
        s = series_stats(plaquette[production], every, key)
        if 'tau_trajectories' in s and np.isfinite(seconds[production]).any():
            cost = 2*s['tau_trajectories']*np.nanmedian(seconds[production])/3600
            st.markdown(f'<div class="small">Wall time per statistically independent plaquette measurement '
                        f'(2τ_int trajectories): <b>{cost:.2f} h</b>.</div>', unsafe_allow_html=True)
    light = c.get(CG['light'])
    if light is not None and np.isfinite(light).any():
        st.markdown('#### Long-range thermalization and autocorrelation')
        s = series_stats(light[production], every, key) if production.any() else {}
        st.markdown(header('avg CG itns per traj (fermion)', s))
        show(ch.history(numbers, light, thermal, title='avg CG itns per traj (fermion)',
                                   mean=s.get('mean'), error=s.get('error'), height=300), width='stretch')
        st.caption('The average number of conjugate gradient iterations per trajectory is correlated with the chiral '
                   'condensate, as it is directly related to the condition number of the Dirac operator. As a '
                   'fermionic HMC observable, it is useful for measuring long-distance thermalization and '
                   'autocorrelations.')


OBSERVABLES = {
    'plaquette (average)': lambda c: 0.5*(c['spatial plaquette'] + c['temporal plaquette']),
    'plaquette (spatial)': lambda c: c['spatial plaquette'],
    'plaquette (temporal)': lambda c: c['temporal plaquette'],
    '|P| temporal Polyakov loop': lambda c: np.hypot(c['Re[temporal Polyakov loop]'], c['Im[temporal Polyakov loop]']),
    '|P| spatial Polyakov loop': lambda c: np.hypot(c['Re[spatial Polyakov loop]'], c['Im[spatial Polyakov loop]']),
    'chiral condensate estimator': lambda c: c.get('chiral condensate'),
    'light CG iterations': lambda c: c.get(CG['light']),
    'ΔH': lambda c: c['dH'],
    'e^−ΔH': lambda c: np.exp(-c['dH']),
}


def tab_observables(data, production, numbers, thermal, every, key) -> None:
    c = data['columns']
    available = [k for k, f in OBSERVABLES.items() if (v := f(c)) is not None and np.isfinite(v).any()]
    name = st.segmented_control('Observable', available, default=available[0], key='observable') or available[0]
    y = OBSERVABLES[name](c)
    s = series_stats(y[production], every, key) if production.any() else {}
    left, right = st.columns([5, 2], gap='large')
    with left:
        show(ch.history(numbers, y, thermal, title=name, mean=s.get('mean'), error=s.get('error'),
                                   height=300), width='stretch')
    with right:
        if s.get('error'):
            st.metric(name, est.format_value(s['mean'], s['error']), s['error_name'], delta_color='off', delta_arrow='off', border=True)
            st.metric('τ_int', f"{s.get('tau_trajectories', np.nan):.1f} trajectories",
                      f"± {s.get('tau_trajectories_error', np.nan):.1f}", delta_color='off', delta_arrow='off', border=True)
    st.markdown('#### Center sector: temporal Polyakov loop')
    left, right = st.columns(2, gap='large')
    with left:
        show(ch.complex_plane(c['Re[temporal Polyakov loop]'][production],
                                         c['Im[temporal Polyakov loop]'][production], numbers[production],
                                         title='P (temporal)', height=300), width='content')
    with right:
        show(ch.complex_plane(c['Re[spatial Polyakov loop]'][production],
                                         c['Im[spatial Polyakov loop]'][production], numbers[production],
                                         title='P (spatial)', height=300), width='content')
    st.caption('Dashed rays: the Z₃ directions 0°, ±120°. Color: Monte Carlo time.')
    st.markdown('Autocorrelation times from the $\\Gamma$-method, as implemented in '
                '[pyerrors](https://github.com/fjosw/pyerrors) (reimplemented in estimators.py); errors are the '
                'production errors (see the Error analysis tab).\n'
                '- pyerrors: https://doi.org/10.1016/j.cpc.2023.108750\n'
                '- $\\Gamma$-method: https://doi.org/10.1016/S0010-4655(03)00467-3')


def tab_flow(stream, every, key) -> None:
    flow = flow_for(stream)
    if flow is None:
        st.info('No flow data for this stream (forks and streams without a flow bin are skipped).')
        return
    cal = calibration()
    t = flow['t']
    n = flow['E']['plaquette'].shape[0]
    numbers = flow['configurations'] if flow['configurations'] is not None else np.arange(1, n + 1)
    st.markdown(f'<div class="small">{n} flowed configurations after the cut · source {flow["source"]}</div>',
                unsafe_allow_html=True)
    observables = list(flow['E'])
    window = (t >= 0.5)
    frames = []
    errors = {}
    for obs in observables:
        values = ens.t2e(flow, obs)[:, window]
        p = est.production(values, cal) if cal else None
        var = p.variance if p is not None else est.bartlett_variance(values, [est.lag_for(n)])[0]
        mean = values.mean(0)
        errors[obs] = (mean, np.sqrt(var), p)
        frames.append(pd.DataFrame({'t': t[window], 'value': mean, 'lo': mean - np.sqrt(var),
                                    'hi': mean + np.sqrt(var), 'observable': obs}))
    frame = pd.concat(frames)
    st.markdown('#### t²E(t)')
    show(ch.lines(frame, 't', 'value', 'observable', title_x='t/a²', title_y='t² E', band=('lo', 'hi'),
                             rules=[(2.0, 'production window'), (10.0, '')], height=300), width='stretch')
    st.caption(('Error bands: production (slow-mode tiered Bartlett, variance × F(n, τ)). ' if cal else
                'Error bands: tier-lag Bartlett (toolkit not found, so no production correction). ') +
               'Symanzik = 5/3 plaquette − 2/3 rectangle, as in production. No finite-lattice normalization.')

    obs = st.segmented_control('Observable', observables, default='clover' if 'clover' in observables else
                               observables[0], key='flow_obs') or observables[0]
    choices = [x for x in (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0) if x <= t[-1] + 1e-9]
    at = st.select_slider('t/a² for the history and the error analysis', choices,
                          value=6.0 if 6.0 in choices else choices[-1], key='flow_t')
    j = int(np.argmin(np.abs(t - at)))
    y = ens.t2e(flow, obs)[:, j]
    s = series_stats(y, 1, key)
    left, right = st.columns([5, 2], gap='large')
    with left:
        show(ch.history(numbers.astype(float), y, np.zeros(n, bool), title=f't²E({at:g})',
                                   mean=s['mean'], error=s.get('error'), unit='configuration', height=260),
                        width='stretch')
    with right:
        st.metric(f't²E({at:g}) {obs}', est.format_value(s['mean'], s.get('error', np.nan)), s.get('error_name'),
                  delta_color='off', delta_arrow='off', border=True)
        d, _ = est.mser(y)
        st.metric('MSER on the production history', f'{d} configurations',
                  'no further truncation' if d == 0 else 'would drop these at the start', delta_color='off', delta_arrow='off',
                  border=True, help='MSER of t²E after the cut: residual thermalization shows up as d > 0.')

    st.markdown('#### Autocorrelation along the flow')
    mean, err, p = errors[obs]
    tt = t[window]
    g = est.gamma_method(ens.t2e(flow, obs)[:, window])
    rows = pd.DataFrame({'t': tt, 'τ_int (configurations)': g.tau, 'lo': g.tau - g.tau_error,
                         'hi': g.tau + g.tau_error})
    left, right = st.columns(2, gap='large')
    with left:
        show(ch.lines(rows, 't', 'τ_int (configurations)', title_x='t/a²', title_y='τ_int (configurations)',
                                 band=('lo', 'hi'), height=230), width='stretch')
    with right:
        if p is not None:
            frame = pd.concat([pd.DataFrame({'t': tt, 'factor': 1/p.deficit, 'term': '1/deficit (slow mode)'}),
                               pd.DataFrame({'t': tt, 'factor': p.error_of_error, 'term': 'F = E[true/estimated]'}),
                               pd.DataFrame({'t': tt, 'factor': p.error_of_error/p.deficit, 'term': 'total'})])
            show(ch.lines(frame, 't', 'factor', 'term', title_x='t/a²',
                                     title_y='variance multiplier over tier Bartlett', height=230), width='stretch')

    st.markdown('#### Correlations between flow times (production covariance of the means)')
    sel = (t >= 2.0) & (t <= min(10.0, t[-1])) & (np.rint(t*10) % 5 == 0)
    if sel.sum() >= 3 and cal:
        values = ens.t2e(flow, obs)[:, sel]
        cov = est.production(values, cal, covariance=True).covariance
        sd = np.sqrt(np.diag(cov))
        corr = cov/np.outer(sd, sd)
        left, right = st.columns([3, 2], gap='large')
        with left:
            show(ch.heatmap(corr, t[sel], title='t/a²', height=300), width='stretch')
        with right:
            eig = np.sort(np.linalg.eigvalsh(corr))[::-1]
            resolved = eig > 1e-13*eig[0]
            tau = float(np.max(est.gamma_method(values).tau))
            n_eff = n/(2*tau)
            p_dim = len(eig)
            edge = (1 + np.sqrt(p_dim/n_eff))**2 if n_eff > 0 else np.nan
            cond = eig[0]/eig[resolved][-1]
            st.metric('Condition number', f'{cond:.3g}' + ('' if resolved.all() else ' +'),
                      'all eigenvalues above rounding' if resolved.all() else
                      f'{(~resolved).sum()} of {p_dim} eigenvalues at rounding level', delta_color='off',
                      delta_arrow='off', border=True,
                      help='Largest over smallest eigenvalue of the correlation matrix of t²E at t/a² = 2, 2.5, '
                           '..., 10. Eigenvalues below 1e-13 of the largest are rounding level.')
            st.metric('Effective samples / dimension', f'{n_eff:.0f} / {p_dim}',
                      'N_eff = N/(2 τ_max)', delta_color='off', delta_arrow='off', border=True)
            frame = pd.DataFrame({'rank': np.arange(1, p_dim + 1)[resolved], 'eigenvalue': eig[resolved]})
            show(ch.lines(frame, 'rank', 'eigenvalue', title_x='eigenvalue rank',
                                     title_y='correlation eigenvalue', log_y=True, points=True, height=180),
                            width='stretch')
            st.caption(f'Eigenvalues of the correlation matrix (those above rounding). With N_eff = {n_eff:.0f} '
                       f'effective samples, sampling noise alone spreads unit eigenvalues up to about {edge:.2f} '
                       f'(Marchenko–Pastur edge); each eigenvalue carries a relative error of order '
                       f'√(2/N_eff) = {np.sqrt(2/max(n_eff, 1)):.2f}.')

    covariance_error_section(flow, obs)

    st.markdown('#### Topological charge at the largest flow time')
    q = flow['Q'][:, -1]
    sq = series_stats(q, 1, key)
    left, right = st.columns([5, 2], gap='large')
    with left:
        show(ch.history(numbers.astype(float), q, np.zeros(n, bool), title=f'Q (t/a² = {t[-1]:g})',
                                   unit='configuration', zero=0.0, height=230), width='stretch')
    with right:
        q2 = series_stats(q*q, 1, key)
        vol = stream.L**3*stream.T
        value = est.format_value(q2['mean'], q2.get('error', np.nan))
        if q2['mean'] < 1e-3:
            value = f"{q2['mean']:.3g}"
        st.metric('⟨Q²⟩', value, f"± {q2.get('error', np.nan):.2g}", delta_color='off', delta_arrow='off',
                  border=True)
        st.metric('τ_int(Q) (configurations)', f"{sq.get('tau', np.nan):.1f}", f"± {sq.get('tau_error', np.nan):.1f}",
                  delta_color='off', delta_arrow='off', border=True)
        st.metric('χ_top a⁴', f"{q2['mean']/vol:.3g}", border=True)


def covariance_error_section(flow, obs: str) -> None:
    """Sampling error of the Bartlett covariance of the means under its fixed-b law (toolkit
    covariance_uncertainty), for a chosen domain of flow observables."""
    t = flow['t']
    n = flow['E']['plaquette'].shape[0]
    st.markdown('#### Error on the covariance (fixed-b law of the Bartlett estimate)')
    lag = est.lag_for(n)
    if n < 2*(lag + 1):
        st.markdown('<div class="small">Too few configurations for the covariance diagnostics.</div>',
                    unsafe_allow_html=True)
        return
    times = t[(t >= 2.0) & (t <= min(10.0, t[-1]) + 1e-9) & (np.rint(t*10) % 5 == 0)]
    fixed = [x for x in (4.0, 6.0, 8.0) if x <= t[-1] + 1e-9]
    names = list(flow['E'])
    domains = {f'{obs}, t/a² = 2, 2.5, …, {times[-1]:g}': [(obs, x) for x in times],
               f"{', '.join(names)} at t/a² = {', '.join(f'{x:g}' for x in fixed)}": [(o, x) for o in names
                                                                                        for x in fixed]}
    choice = st.segmented_control('Domain', list(domains), default=list(domains)[0], key='cov_domain') \
        or list(domains)[0]
    coords = domains[choice]
    index = {x: int(np.argmin(np.abs(t - x))) for _, x in coords}
    values = np.column_stack([ens.t2e(flow, o)[:, index[x]] for o, x in coords])
    labels = [f'{x:g}' if choice == list(domains)[0] else f'{o[0]} {x:g}' for o, x in coords]
    d = values.shape[1]
    law = est.fixed_b(n, lag)
    inflation = est.chi2_inflation(n, lag, d)
    cols = st.columns(4)
    cols[0].metric('Bandwidth ratio b', f'{law.b:.3f}', f'lag {lag}, N = {n}', delta_color='off',
                   delta_arrow='off', border=True)
    cols[1].metric('Degrees of freedom ν', f'{law.dof:.1f}', f'dimension d = {d}', delta_color='off',
                   delta_arrow='off', border=True,
                   help='Equivalent degrees of freedom (Σλ)²/Σλ² of the Bartlett estimate under the fixed-b law.')
    cols[2].metric('Relative error of a variance', f'{np.sqrt(2/law.dof):.0%}',
                   f'of an error ≈ {1/np.sqrt(2*law.dof):.0%}', delta_color='off', delta_arrow='off', border=True)
    corr_infl = inflation[d - 1]
    cols[3].metric('E[χ²]/d, correlated', f'{corr_infl:.2f}' if np.isfinite(corr_infl) else 'singular',
                   f'uncorrelated: {inflation[0]:.2f} per term', delta_color='off', delta_arrow='off', border=True,
                   help='Expected χ²/d when the fit uses this estimated covariance of the d points, from draws of the '
                        'fixed-b law; d = 1 gives the factor for each term of an uncorrelated fit.')
    covariance = est.bartlett_covariance(values, lag)
    draws = est.covariance_draws(covariance, n, lag)
    sd = np.sqrt(np.einsum('rii->ri', draws))
    corr_draws = draws/(sd[:, :, None]*sd[:, None, :])
    sd0 = np.sqrt(np.diag(covariance))
    corr = covariance/np.outer(sd0, sd0)
    left, right = st.columns(2, gap='large')
    with left:
        spread = corr_draws.std(0)
        show(ch.heatmap(spread, labels, title='t/a²' if choice == list(domains)[0] else 'observable, t/a²',
                                   diverging=False, height=300), name='SD of the correlation coefficients',
             width='stretch')
        st.caption('Standard deviation of each correlation coefficient under the fixed-b law.')
    with right:
        measured = np.sort(np.linalg.eigvalsh(corr))[::-1]
        drawn = np.sort(np.linalg.eigvalsh(corr_draws), axis=1)[:, ::-1]
        keep = measured > 1e-13*measured[0]
        rank = np.arange(1, d + 1)[keep]
        lo, mid, hi = np.quantile(drawn[:, keep], [0.16, 0.5, 0.84], axis=0)
        frame = pd.concat([
            pd.DataFrame({'rank': rank, 'eigenvalue': measured[keep], 'lo': measured[keep], 'hi': measured[keep],
                          'curve': 'measured'}),
            pd.DataFrame({'rank': rank, 'eigenvalue': np.clip(mid, 1e-300, None), 'lo': np.clip(lo, 1e-300, None),
                          'hi': np.clip(hi, 1e-300, None), 'curve': 'fixed-b draws'})])
        show(ch.lines(frame, 'rank', 'eigenvalue', 'curve', title_x='eigenvalue rank',
                                 title_y='correlation eigenvalue', band=('lo', 'hi'), log_y=True, points=True,
                                 height=300), width='stretch')
        st.caption('Correlation eigenvalues: the estimate, and the median and 16–84% band when the estimate is '
                   'redrawn from the fixed-b law around itself (plug-in). Ranks whose band spans decades are not '
                   'determined by the data.')
    frame = pd.DataFrame({'d': np.arange(1, d + 1), 'inflation': inflation})
    chart = ch.lines(frame.dropna(), 'd', 'inflation', title_x='number of correlated points d',
                     title_y='E[χ²]/d', log_y=True, points=True, height=220)
    show(chart + alt.Chart(pd.DataFrame({'y': [1.0]})).mark_rule(color=T['ink2'], strokeDash=[4, 3])
                    .encode(y='y:Q'), width='stretch')
    st.caption(f'Expected χ²/d of a fit that uses the estimated covariance of d points (d = 1: each term of an '
               f'uncorrelated fit). The fixed-b law depends only on N = {n} and the lag {lag} (toolkit '
               'covariance_uncertainty: '
               'Kiefer & Vogelsang 2005; Sun 2014). The production variance multiplies the Bartlett estimate by '
               'F/deficit per point; those factors do not change correlations, so this describes the sampling '
               'error of the covariance itself.')


def tab_errors(stream, data, production, numbers, every, key) -> None:
    c = data['columns']
    cal = calibration()
    sources = {k: f for k, f in OBSERVABLES.items() if (v := f(c)) is not None and np.isfinite(v[production]).any()}
    flow = flow_for(stream)
    options = list(sources)
    if flow is not None:
        options += [f't²E({x:g}) {o}' for o in flow['E'] for x in (4.0, 6.0, 8.0) if x <= flow['t'][-1] + 1e-9]
    name = st.selectbox('History', options, key='error_history')
    if name.startswith('t²E('):
        at, obs = float(name[4:name.index(')')]), name.split(') ')[1]
        j = int(np.argmin(np.abs(flow['t'] - at)))
        x = ens.t2e(flow, obs)[:, j]
        unit = 'configurations'
    else:
        y = sources[name](c)[production]
        y = y[np.isfinite(y)]
        x = est.block(y, every) if every > 1 else y
        unit = f'configurations ({every}-trajectory means)' if every > 1 else 'trajectories'
    if len(x) < 16:
        st.info('Too short for an error analysis.')
        return
    s = est.summary(x, cal)
    st.markdown(f'<div class="small">{len(x)} {unit} · production estimator '
                f'{"available" if "production" in s else "unavailable (toolkit not found)"}</div>',
                unsafe_allow_html=True)
    rows = [('naive', s['naive']), ('Γ method (Wolff, S = 1.5)', s['gamma']),
            (f"Bartlett, tier lag {s['lag']}", s['bartlett']), (f"over-lugsail, batch {s['lugsail_batch']}", s['lugsail'])]
    if 'production' in s:
        rows.append(('Bartlett / slow-mode deficit', s['bartlett']/s['deficit']))
        rows.append(('production (variance × F)', s['production']))
    frame = pd.DataFrame([{'estimator': k, 'error': np.sqrt(v), 'ratio to naive': np.sqrt(v/s['naive'])}
                          for k, v in rows])
    left, right = st.columns([3, 2], gap='large')
    with left:
        st.markdown('#### Error of the mean by estimator')
        show(ch.bars(frame, 'estimator', 'error', title='error of the mean', fmt='.3g'), width='stretch')
    with right:
        st.dataframe(frame.style.format({'error': '{:.3g}', 'ratio to naive': '{:.2f}'}), hide_index=True,
                     width='stretch')
        cols = st.columns(2)
        cols[0].metric('τ_int', f"{s['tau']:.2f} ± {s['tau_error']:.2f}", f"window W = {s['window']}",
                       delta_color='off', delta_arrow='off', border=True)
        cols[1].metric('Half-history', f"{s['half_pull']:+.2f} σ", f"R² = {s['R2']:.2f} (expect 1)",
                       delta_color='off', delta_arrow='off', border=True,
                       help='Difference of the two half means over its error from the full history\'s '
                            'variance; R² = h(m₁ − m₂)²/(2 n v), whose expectation is 1 for a correct error.')
        if 'production' in s:
            cols = st.columns(2)
            cols[0].metric('Slow-mode deficit d', f"{s['deficit']:.3f}", 'variance ÷ d', delta_color='off', delta_arrow='off', border=True)
            cols[1].metric('Variance factor F', f"{s['error_of_error']:.2f}", 'E[true/estimated]', delta_color='off', delta_arrow='off',
                           border=True)
        law = est.fixed_b(len(x), int(s['lag']))
        cols = st.columns(2)
        cols[0].metric('Bartlett degrees of freedom ν', f'{law.dof:.1f}', f'b = (lag+1)/N = {law.b:.3f}',
                       delta_color='off', delta_arrow='off', border=True,
                       help='Equivalent degrees of freedom of the tier-lag Bartlett variance under its fixed-b '
                            'sampling law (Kiefer & Vogelsang 2005; Sun 2014), as in the toolkit.')
        cols[1].metric('Relative error of the variance', f'{np.sqrt(2/law.dof):.0%}',
                       f'of the error ≈ {1/np.sqrt(2*law.dof):.0%}', delta_color='off', delta_arrow='off',
                       border=True, help='√(2/ν): sampling error of the Bartlett variance itself.')

    st.markdown('#### Window and bandwidth scans')
    lags, var = est.bandwidth_scan(x, min(len(x)//3, 400))
    g = est.gamma_method(x)
    scan = [pd.DataFrame({'window': lags, 'error': np.sqrt(var[:, 0]), 'estimator': 'Bartlett (lag)'})]
    batches = np.unique([b for b in np.round(np.geomspace(3, max(3, len(x)//4), 24)/3).astype(int)*3 if b >= 3])
    lugsail = np.array([est.lugsail_variance(x, b)[0] for b in batches])  # over-lugsail can be negative
    scan.append(pd.DataFrame({'window': batches, 'error': np.sqrt(np.where(lugsail > 0, lugsail, np.nan)),
                              'estimator': 'over-lugsail (batch)'}))
    w = np.arange(1, len(g.tau_curve))
    gamma_err = np.sqrt(np.maximum(2*g.tau_curve[1:, 0]*x.var()/len(x), 0))
    scan.append(pd.DataFrame({'window': w, 'error': gamma_err, 'estimator': 'Γ method (W)'}).iloc[:max(lags)])
    left, right = st.columns(2, gap='large')
    with left:
        show(ch.lines(pd.concat(scan).dropna(), 'window', 'error', 'estimator',
                                 title_x='lag / batch / window (configurations)', title_y='error of the mean',
                                 log_x=True, rules=[(s['lag'], 'tier lag'), (int(s['window']), 'Wolff W')],
                                 height=260), width='stretch')
        st.caption('A resolved autocorrelation gives a plateau; an estimator still rising at its chosen window '
                   'misses part of the variance (the slow-mode correction and the factor F account for it in '
                   'production).')
    with right:
        k = np.arange(0, min(len(g.rho), 120))
        frames = [pd.DataFrame({'lag': k, 'ρ': g.rho[k, 0], 'curve': 'measured'})]
        if cal:
            frames.append(pd.DataFrame({'lag': k, 'ρ': est.slow_mode_rho(s['tau'], cal.slow_share, cal.slow_time, k),
                                        'curve': f'model: f = {cal.slow_share:g}, τ_s = {cal.slow_time:g}'}))
            frames.append(pd.DataFrame({'lag': k, 'ρ': est.slow_mode_rho(s['tau'], 0.0, 1.0, k),
                                        'curve': 'model without slow mode'}))
        show(ch.lines(pd.concat(frames), 'lag', 'ρ', 'curve', title_x='lag (configurations)',
                                 title_y='normalized autocorrelation ρ', height=260), width='stretch')
        st.caption('Measured autocorrelation against the production model: a fast exponential with this history\'s '
                   'own Wolff time plus the calibrated slow component.')

    st.markdown('#### Stability as configurations are added')
    sizes = np.unique(np.round(np.geomspace(16, len(x), 24)).astype(int))
    rows = []
    for m in sizes:
        sm = est.summary(x[:m], cal)
        v = sm.get('production', sm.get('bartlett'))
        if v is not None and np.isfinite(v):
            rows.append({'configurations': m, 'mean': sm['mean'], 'lo': sm['mean'] - np.sqrt(v),
                         'hi': sm['mean'] + np.sqrt(v)})
    frame = pd.DataFrame(rows)
    chart = ch.lines(frame, 'configurations', 'mean', title_x=f'first n {unit}', title_y='mean', band=('lo', 'hi'),
                     log_x=True, height=240)
    final = pd.DataFrame({'y': [s['mean']]})
    show(chart + alt.Chart(final).mark_rule(color=T['ink2'], strokeDash=[4, 3]).encode(y='y:Q'),
                    width='stretch')
    st.caption('The mean of the first n configurations with its error. Errors that describe the data keep the '
               'running mean within its band of the final value (dashed) as configurations are added.')


def tab_provenance(stream, data) -> None:
    meta = data['meta']
    cols = st.columns(3)
    cut = meta.get('thermalization-cut')
    cols[0].metric('Thermalization cut', 'none' if cut is None else f'{cut:,}', meta.get('cut-file') or 'no cut file',
                   delta_color='off', delta_arrow='off', border=True)
    cols[1].metric('Logs used', f"{sum((meta.get('log-sources') or {}).values()):,}", border=True)
    cols[2].metric('Logs skipped', f"{len(meta.get('skipped-logs') or {}):,}", border=True)
    if meta.get('log-sources'):
        st.dataframe(pd.DataFrame([{'folder': k, 'logs': v} for k, v in meta['log-sources'].items()]),
                     hide_index=True, width='stretch')
    skipped = meta.get('skipped-logs') or {}
    if skipped:
        st.markdown('#### Skipped logs')
        st.dataframe(pd.DataFrame([{'log': k, 'reason': v} for k, v in sorted(skipped.items())]), hide_index=True,
                     width='stretch')
    if meta.get('integrators'):
        st.markdown('#### Integrator settings found in the logs')
        st.write(' · '.join(meta['integrators']))
    with st.expander('Ensemble JSON and catalogue metadata'):
        st.json({k: v for k, v in meta.items() if k not in ('skipped-logs',)}, expanded=1)


# pages

def ensemble_page() -> None:
    style()
    st.markdown(f'### {TITLE}')
    stream = pick_stream()
    if stream is None:
        st.error(f'No catalogue files (*-info.json) in {ens.DATA_DIR}.')
        if os.path.exists(NOT_FOUND):
            st.image(NOT_FOUND)
        return
    data = stream_data(stream)
    meta = data['meta']
    every = int((meta.get('checkpoint') or {}).get('frequency') or 10)
    numbers = x_axis(data)
    with st.sidebar:
        st.markdown('### Thermalization')
        default = meta.get('thermalization-cut')
        explore = st.toggle('Try another cut', key=f'explore_{stream.name}',
                            help='Recompute everything with a different cut (nothing is written).')
        cut = None
        if explore:
            hi = int(np.nanmax(numbers)) if data['n'] else 0
            cut = st.slider('Cut (last thermalization trajectory)', 0, hi, int(min(default or 0, hi)),
                            step=max(1, every), key=f'cut_{stream.name}')
        key = calibration_key()
    thermal = thermalization_mask(data, cut)
    production = ~thermal
    sidebar_summary(stream, data, production)
    hero(stream, data)
    if not production.any():
        st.warning('Every trajectory of this stream is marked as thermalization (no cut file, or a cut beyond the '
                   'last trajectory). Use "Try another cut" in the sidebar to look at the statistics.',
                   icon=':material/hourglass_top:')
    energy = energy_metrics(data, production, every, key) if production.any() else {}
    kpis(stream, data, production, energy, key, every)
    statuses(stream, data, production, energy, every, key)
    st.space('small')
    tabs = st.tabs(['Overview', 'Energy & reversibility', 'Actions', 'Solvers & cost', 'Observables',
                    'Gradient flow', 'Error analysis', 'Provenance'])
    with tabs[0]:
        _PLACE[0] = 'overview'
        tab_overview(data, production, numbers, thermal, every, key)
    with tabs[1]:
        _PLACE[0] = 'energy'
        tab_energy(data, production, numbers, thermal, energy, every, key)
    with tabs[2]:
        _PLACE[0] = 'actions'
        tab_actions(data, production, numbers, thermal, every, key)
    with tabs[3]:
        _PLACE[0] = 'solvers'
        tab_solvers(data, production, numbers, thermal, every, key)
    with tabs[4]:
        _PLACE[0] = 'observables'
        tab_observables(data, production, numbers, thermal, every, key)
    with tabs[5]:
        _PLACE[0] = 'flow'
        tab_flow(stream, every, key)
    with tabs[6]:
        _PLACE[0] = 'errors'
        if production.any():
            tab_errors(stream, data, production, numbers, every, key)
    with tabs[7]:
        _PLACE[0] = 'provenance'
        tab_provenance(stream, data)
    export_panel(stream.name + ('' if cut is None else f'-cut{cut}'))


@st.cache_data(show_spinner=False, max_entries=1024)
def stream_summary(path: str, mtime: int, key: tuple) -> dict:
    stream = next(s for s in all_streams() if s.path == path)
    data = _stream_data(path, mtime)
    meta = data['meta']
    every = int((meta.get('checkpoint') or {}).get('frequency') or 10)
    production = ~thermalization_mask(data, None)
    row = {'stream': stream.name, 'L': stream.L, 'β': stream.beta, 'am': stream.mass, 'action': stream.action,
           'fork': stream.fork or 'main', 'trajectories': data['n'], 'production': int(production.sum()),
           'last': float(np.nanmax(x_axis(data))) if data['n'] else np.nan, 'cut file': meta.get('thermalization-cut'),
           'skipped logs': len(meta.get('skipped-logs') or {}), 'history': []}
    if production.sum() >= 8*every:
        e = energy_metrics(data, production, every, key)
        row.update({'acceptance': e['acceptance'], '⟨ΔH⟩': e['mu'], 'predicted acceptance': e['acceptance_predicted'],
                    '⟨e^−ΔH⟩ pull': (e['creutz']['mean'] - 1)/e['creutz']['error'],
                    '2⟨ΔH⟩/Var': e['ratio']})
        c = data['columns']
        plaquette = 0.5*(c['spatial plaquette'] + c['temporal plaquette'])
        s = series_stats(plaquette[production], every, key)
        row['τ plaquette (traj)'] = s.get('tau_trajectories', np.nan)
        if CG['light'] in c:
            row['light CG'] = float(np.nanmean(c[CG['light']][production]))
        sec = c.get('seconds-per-trajectory')
        if sec is not None:
            row['min / traj'] = float(np.nanmedian(sec[production]))/60
        y = c[CG['light']] if CG['light'] in c else plaquette
        row['history'] = list(np.nan_to_num(est.block(y[production], max(1, int(production.sum())//60)),
                                            nan=0.0).astype(float))
    return row


def overview_page() -> None:
    style()
    st.markdown(f'### {TITLE}')
    st.markdown('<div class="hero"><div class="eyebrow">All streams</div><div class="title">Ensemble overview</div>'
                '<div class="meta">Every catalogued ensemble and fork, production trajectories only.</div></div>',
                unsafe_allow_html=True)
    key = calibration_key()
    streams = all_streams()
    progress = st.progress(0.0, 'Summarizing streams …')
    rows = []
    for i, s in enumerate(streams):
        rows.append(stream_summary(s.path, os.stat(s.path).st_mtime_ns, key))
        progress.progress((i + 1)/len(streams), f'Summarizing streams … {i + 1}/{len(streams)}')
    progress.empty()
    frame = pd.DataFrame(rows)
    volumes = sorted(int(L) for L in frame.L.unique())
    with st.container(horizontal=True):
        pick = st.pills('Volumes', volumes, selection_mode='multi', default=volumes, format_func=lambda L: f'{L}³')
        forks = st.toggle('Show forks', value=True)
    frame = frame[frame.L.isin(pick or volumes)]
    if not forks:
        frame = frame[frame.fork == 'main']
    st.dataframe(frame, hide_index=True, width='stretch', height=520, column_config={
        'cut file': st.column_config.NumberColumn('cut', format='%d'),
        'acceptance': st.column_config.ProgressColumn('acceptance', min_value=0.0, max_value=1.0, format='percent'),
        'predicted acceptance': st.column_config.NumberColumn(format='percent'),
        'history': st.column_config.LineChartColumn('light CG (production)', width='medium'),
        '⟨e^−ΔH⟩ pull': st.column_config.NumberColumn(format='%+.2f σ'),
        '2⟨ΔH⟩/Var': st.column_config.NumberColumn(format='%.3f'),
        '⟨ΔH⟩': st.column_config.NumberColumn(format='%.4f'),
        'τ plaquette (traj)': st.column_config.NumberColumn(format='%.1f'),
        'light CG': st.column_config.NumberColumn(format='%.0f'),
        'min / traj': st.column_config.NumberColumn(format='%.2f'),
        'β': st.column_config.NumberColumn(format='%g'), 'am': st.column_config.NumberColumn(format='%g'),
        'last': st.column_config.NumberColumn('last trajectory', format='%d'),
    })
    ok = frame.dropna(subset=['⟨ΔH⟩', 'acceptance'])
    ok = ok[ok['⟨ΔH⟩'] > 0]
    if len(ok):
        st.markdown('#### Acceptance against ⟨ΔH⟩')
        grid = np.geomspace(max(ok['⟨ΔH⟩'].min()/2, 1e-4), ok['⟨ΔH⟩'].max()*2, 200)
        theory = alt.Chart(pd.DataFrame({'x': grid, 'y': erfc(np.sqrt(grid)/2)})).mark_line(
            color=T['ink2'], strokeDash=[5, 3]).encode(x='x:Q', y='y:Q')
        points = alt.Chart(ok.assign(mass=ok.am.map(lambda m: f'am = {m:g}'))).mark_point(
            filled=True, opacity=0.85, color=T['series'][0]).encode(
            x=alt.X('⟨ΔH⟩:Q', scale=alt.Scale(type='log'), title='⟨ΔH⟩'),
            y=alt.Y('acceptance:Q', title='acceptance', scale=alt.Scale(domain=[0, 1])),
            size=alt.Size('L:O', title='L', scale=alt.Scale(range=[20, 260])),
            shape=alt.Shape('mass:N', title=None),
            tooltip=['stream', 'L', 'β', 'am', alt.Tooltip('acceptance:Q', format='.1%'),
                     alt.Tooltip('⟨ΔH⟩:Q', format='.4f'), alt.Tooltip('predicted acceptance:Q', format='.1%')])
        show((theory + points).properties(height=380), width='stretch')
        st.caption('Dashed: erfc(√⟨ΔH⟩/2), the acceptance of Gaussian ΔH with ⟨e^−ΔH⟩ = 1. Point size: L; shape: '
                   'mass. Streams far from the curve have non-Gaussian ΔH (tails, spikes).')


@st.cache_data(show_spinner=False, max_entries=1024)
def volume_point(path: str, mtime: int, key: tuple) -> dict | None:
    """Production averages of one stream for the fixed-β comparison (production errors)."""
    stream = next(s for s in all_streams() if s.path == path)
    data = _stream_data(path, mtime)
    every = int((data['meta'].get('checkpoint') or {}).get('frequency') or 10)
    production = ~thermalization_mask(data, None)
    if production.sum() < 8:
        return None
    c = data['columns']
    dh = c['dH'][production]
    plaquette = 0.5*(c['spatial plaquette'] + c['temporal plaquette'])[production]
    row = {'stream': stream.name, 'L': stream.L, 'am': stream.mass, 'action': stream.action,
           'trajectories': int(production.sum()), 'acceptance rate': float(np.nanmean(c['acceptance'][production]))}
    for name, y in (('dH', dh), ('dH²', dh*dh), ('exp(−dH)', np.exp(-dh)), ('plaquette', plaquette)):
        s = series_stats(y, every, key)
        row[name], row[f'{name} error'] = s['mean'], s.get('error', np.nan)
    return row


def fixed_beta_page() -> None:
    style()
    st.markdown(f'### {TITLE}')
    streams = [s for s in all_streams() if not s.fork]
    if not streams:
        st.error('No catalogue files found.')
        if os.path.exists(NOT_FOUND):
            st.image(NOT_FOUND)
        return
    side = st.sidebar
    side.markdown('### Ensemble parameters')
    betas = sorted({s.beta for s in streams}, reverse=True)
    if 'fixed_beta' not in st.session_state:  # start at the coupling with the most ensembles
        st.session_state['fixed_beta'] = max(betas, key=lambda b: (len({(s.L, s.mass) for s in streams
                                                                         if s.beta == b}), -b))
    beta = side.selectbox('β = 6/g₀²', betas, format_func=lambda b: f'{b:g}', key='fixed_beta')
    pool = [s for s in streams if s.beta == beta]
    side.markdown('### Action types')
    chosen = []
    for (L, mass) in sorted({(s.L, s.mass) for s in pool}):
        options = sorted({s.action for s in pool if s.L == L and s.mass == mass})
        action = options[0]
        if len(options) > 1:
            action = side.segmented_control(f'{L}³ / am = {mass:g}', options,
                                            default='HISQ' if 'HISQ' in options else options[0],
                                            key=f'action_{beta}_{L}_{mass}') or options[0]
        chosen += [s for s in pool if s.L == L and s.mass == mass and s.action == action]
    st.markdown(f'<div class="hero"><div class="eyebrow">All volumes</div><div class="title">β = {beta:g}</div>'
                f'<div class="meta">Main streams at this coupling, production trajectories only; production '
                f'errors.</div></div>', unsafe_allow_html=True)
    key = calibration_key()
    rows = [r for s in chosen if (r := volume_point(s.path, os.stat(s.path).st_mtime_ns, key)) is not None]
    if not rows:
        st.info('No stream at this coupling has production trajectories yet.')
        return
    frame = pd.DataFrame(rows)
    panels = [('acceptance rate', None, None, [0, 1]), ('dH', 'dH error', 0.0, None),
              ('dH²', 'dH² error', None, None), ('exp(−dH)', 'exp(−dH) error', 1.0, None),
              ('plaquette', 'plaquette error', None, None)]
    columns = st.columns(2, gap='large')
    for i, (value, error, reference, domain) in enumerate(panels):
        with columns[i % 2]:
            st.markdown(f'#### {value}')
            show(ch.across_volumes(frame, value, title=value, error=error, reference=reference,
                                              y_domain=domain), width='stretch')
    st.dataframe(frame, hide_index=True, width='stretch', column_config={
        'acceptance rate': st.column_config.NumberColumn(format='%.4f'),
        'am': st.column_config.NumberColumn(format='%g')})


def error_model_page() -> None:
    style()
    st.markdown('<div class="hero"><div class="eyebrow">Production error treatment</div>'
                '<div class="title">Error model</div><div class="meta">Slow-mode tiered Bartlett, variance × F(n, τ), '
                'calibrated on the flow data found by this app (β = 9.5 excluded, as in production).</div></div>',
                unsafe_allow_html=True)
    cal = calibration()
    if cal is None:
        st.warning('The toolkit or the flow data were not found (data/app-config.json), so the production model is '
                   'not available; the app falls back to the tier-lag Bartlett error.')
        return
    cols = st.columns(4)
    cols[0].metric('Slow share f', f'{cal.slow_share:g}', border=True)
    cols[1].metric('Slow time τ_s (configurations)', f'{cal.slow_time:g}', border=True)
    cols[2].metric('Histories (≥ 300 configurations)', f'{cal.histories}', border=True)
    cols[3].metric('Tier lags', f'{est.FALLBACK_LAG} (n < 256), 64', border=True)
    st.markdown('#### Calibration')
    st.code(cal.report.replace('; ', ';\n'), language=None, wrap_lines=True)
    if cal.table is not None:
        st.markdown('#### Variance factor F(n, τ) = E[true / estimated variance]')
        table = np.asarray(cal.table.values, float)
        edges = cal.table.edges
        bins = [f'τ ∈ [{a:g}, {b:g})' for a, b in zip(edges[:-1], edges[1:])]
        frame = pd.DataFrame([{'n': n, 'τ bin': b, 'F': table[i, j], 'pieces': cal.table.counts[i][j]}
                              for i, n in enumerate(cal.table.lengths) for j, b in enumerate(bins)])
        chart = alt.Chart(frame).mark_rect().encode(
            x=alt.X('n:O', title='history length n (configurations)'), y=alt.Y('τ bin:N', title=None, sort=bins),
            color=alt.Color('F:Q', scale=alt.Scale(range=ch.SEQUENTIAL, type='log'), title='F'),
            tooltip=['n', 'τ bin', alt.Tooltip('F:Q', format='.2f'), 'pieces'])
        text = alt.Chart(frame).mark_text(fontSize=11).encode(
            x='n:O', y=alt.Y('τ bin:N', sort=bins), text=alt.Text('F:Q', format='.2f'),
            color=alt.condition(alt.datum.F > 2.2, alt.value('#ffffff'), alt.value('#191919')))
        show((chart + text).properties(height=200), name='variance factor F(n, tau)', width='stretch')
        st.caption('F multiplies the slow-mode-corrected Bartlett variance of a history of n configurations whose '
                   'Wolff time falls in the τ bin. It is the mean, over pieces of the long histories, of the ratio '
                   'of the true variance (the full history, scaled to n) to the piece\'s estimate. A mean of '
                   'inverse ratios corrects both the bias of the estimate and its scatter (the error of the error): '
                   'an unbiased estimate with ν degrees of freedom alone gives ν/(ν−2). F is not the error of the '
                   'error itself; with it the expected χ² per point is 1.')
        with st.expander('Table with errors and piece counts'):
            st.code(cal.table_report.replace('; ', ';\n'), language=None, wrap_lines=True)
    st.markdown('#### Error on the covariance: fixed-b law of the tier-lag Bartlett estimate')
    sizes = np.unique(np.round(np.geomspace(40, 4000, 30)).astype(int))
    rows = []
    for n in sizes:
        law = est.fixed_b(int(n), est.lag_for(int(n)))
        inflation = est.chi2_inflation(int(n), est.lag_for(int(n)), 17, draws=200)
        rows += [{'N': n, 'value': law.dof, 'quantity': 'degrees of freedom ν'},
                 {'N': n, 'value': 100*np.sqrt(2/law.dof), 'quantity': 'relative error of a variance (%)'}]
        rows += [{'N': n, 'value': inflation[d - 1], 'quantity': f'd = {d}'} for d in (1, 9, 17)
                 if np.isfinite(inflation[d - 1])]
    frame = pd.DataFrame(rows)
    left, right = st.columns(2, gap='large')
    with left:
        show(ch.lines(frame[frame.quantity.isin(['degrees of freedom ν', 'relative error of a variance (%)'])],
                                 'N', 'value', 'quantity', title_x='configurations N', title_y='value', log_x=True,
                                 log_y=True, rules=[(256, 'tier: lag 32 → 64')], height=260), width='stretch')
    with right:
        show(ch.lines(frame[frame.quantity.str.startswith('d = ')], 'N', 'value', 'quantity',
                                 title_x='configurations N', title_y='E[χ²]/d',
                                 log_x=True, log_y=True, rules=[(256, '')], height=260), width='stretch')
    st.caption('Left: equivalent degrees of freedom ν = (Σλ)²/Σλ² of the Bartlett estimate at the production tier '
               'lag, and the relative error √(2/ν) of each variance. Right: expected χ²/d when the fit uses the '
               'estimated covariance of d correlated points (d = 1 is the factor for each term of an uncorrelated '
               'fit). The law depends only on N and the lag, not on the data.')


def overview_with_export() -> None:
    overview_page()
    export_panel('all-ensembles')


def fixed_beta_with_export() -> None:
    fixed_beta_page()
    export_panel(f"beta-{st.session_state.get('fixed_beta', '')}")


def error_model_with_export() -> None:
    error_model_page()
    export_panel('error-model')


pages = [st.Page(ensemble_page, title='Ensemble', icon=':material/blur_on:', default=True, url_path='ensemble'),
         st.Page(overview_with_export, title='All ensembles', icon=':material/grid_view:', url_path='overview'),
         st.Page(fixed_beta_with_export, title='All volumes at fixed β', icon=':material/stacked_line_chart:',
                 url_path='volumes'),
         st.Page(error_model_with_export, title='Error model', icon=':material/functions:', url_path='errors')]
st.navigation(pages).run()
