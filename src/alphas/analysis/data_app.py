"""Ensemble browser: HMC health, energy conservation and reversibility, solvers and cost, observables, gradient
flow, and Monte Carlo errors with their diagnostics.

    streamlit run data_app.py

Data: ../data/*-info.json written by tools/catalogue.py (every ensemble and fork stream found there is listed).
Optional: flow bins and the GradientFlowRGToolkit (for the production error model) through ../data/app-config.json;
see ensembles.py. `python3 ensembles.py prepare` builds the flow caches and the error calibration ahead of time.

Errors. Production errors are the toolkit's SlowModeTieredBartlett with error of error, configured as in the
production analysis and calibrated on the flow data found (beta = 9.5 excluded, as in production). HMC series are
averaged over each saved-configuration interval (the checkpoint frequency) first, so that the estimator works in
the same units (configurations) as for the flow observables. Every other estimator is shown next to it.
"""
from __future__ import annotations

import datetime
import os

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
            st.markdown(f'**{name}**' + (f"  ·  {est.format_value(s['mean'], s['error'])}" if s.get('error') else ''))
            st.altair_chart(ch.history(numbers, y, thermal, title=name, mean=s.get('mean'), error=s.get('error'),
                                       zero=0.0 if name == 'ΔH' else None), width='stretch')


def tab_energy(data, production, numbers, thermal, energy, every, key) -> None:
    c = data['columns']
    if energy.get('n', 0) < 8:
        st.info('Too few production trajectories for energy diagnostics.')
        return
    a, b = st.columns([3, 2], gap='large')
    with a:
        st.markdown('#### ΔH history')
        st.altair_chart(ch.history(numbers, c['dH'], thermal, title='ΔH', mean=energy['mu_stats']['mean'],
                                   error=energy['mu_stats']['error'], zero=0.0), width='stretch')
    with b:
        st.markdown('#### ΔH distribution')
        st.altair_chart(dh_distribution(c['dH'][production], energy), width='stretch')
        st.caption('Bars: production ΔH. Lines: the Gaussian with the measured mean and variance, and the one with '
                   'mean Var/2 that ⟨e^−ΔH⟩ = 1 implies for Gaussian ΔH.')
    cols = st.columns(4)
    cols[0].metric('⟨ΔH⟩', est.format_value(energy['mu_stats']['mean'], energy['mu_stats']['error']), border=True)
    cols[1].metric('Var ΔH / 2', f"{energy['var']/2:.4g}", border=True)
    cols[2].metric('⟨min(1, e^−ΔH)⟩', f"{energy['acceptance_metropolis']:.1%}",
                   f"measured {energy['acceptance']:.1%}", delta_color='off', delta_arrow='off', border=True)
    cols[3].metric('largest |ΔH|', f"{energy['max']:.3g}", border=True)

    st.markdown('#### Energy budget per trajectory')
    budget = energy_budget(data, production)
    if budget is not None:
        left, right = st.columns([3, 2], gap='large')
        with left:
            st.altair_chart(ch.bars(budget, 'term', 'sd', title='standard deviation of the change over a trajectory',
                                    log=True), width='stretch')
        with right:
            st.dataframe(budget.style.format({'mean': '{:+.4g}', 'sd': '{:.4g}', 'corr with ΔH': '{:+.3f}'}),
                         hide_index=True, width='stretch')
        st.caption('Changes of each term between the start and the end of the trajectory. The kinetic and potential '
                   'changes cancel to ΔH; the factor rows show which pseudofermion action carries the integration '
                   'error.')

    st.markdown('#### Creutz equality as statistics accumulate')
    st.altair_chart(creutz_running(c['dH'][production], every, key), width='stretch')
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
        st.altair_chart(ch.lines(frame, 'x', 'y', 'factor', title_x='trajectory', title_y='CG iterations per solve',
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
            st.altair_chart(ch.history(numbers, np.log10(r2), thermal, title='log₁₀ r²', hist=False),
                            width='stretch')
            st.caption('Per trajectory, the largest final squared residual of the force solves: the solver '
                       'tolerance that bounds the reversibility of the integration.')
    seconds = c.get('seconds-per-trajectory')
    solver = c.get('md-solver-seconds')
    with b:
        if seconds is not None and np.isfinite(seconds).any():
            st.markdown('#### Wall time per trajectory')
            st.altair_chart(ch.history(numbers, seconds/60, thermal, title='minutes', hist=False), width='stretch')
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
        st.altair_chart(ch.history(numbers, y, thermal, title=name, mean=s.get('mean'), error=s.get('error'),
                                   height=300), width='stretch')
    with right:
        if s.get('error'):
            st.metric(name, est.format_value(s['mean'], s['error']), s['error_name'], delta_color='off', delta_arrow='off', border=True)
            st.metric('τ_int', f"{s.get('tau_trajectories', np.nan):.1f} trajectories",
                      f"± {s.get('tau_trajectories_error', np.nan):.1f}", delta_color='off', delta_arrow='off', border=True)
    st.markdown('#### Center sector: temporal Polyakov loop')
    left, right = st.columns(2, gap='large')
    with left:
        st.altair_chart(ch.complex_plane(c['Re[temporal Polyakov loop]'][production],
                                         c['Im[temporal Polyakov loop]'][production], numbers[production],
                                         title='P (temporal)', height=300), width='content')
    with right:
        st.altair_chart(ch.complex_plane(c['Re[spatial Polyakov loop]'][production],
                                         c['Im[spatial Polyakov loop]'][production], numbers[production],
                                         title='P (spatial)', height=300), width='content')
    st.caption('Dashed rays: the Z₃ directions 0°, ±120°. Color: Monte Carlo time.')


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
    st.altair_chart(ch.lines(frame, 't', 'value', 'observable', title_x='t/a²', title_y='t² E', band=('lo', 'hi'),
                             rules=[(2.0, 'production window'), (10.0, '')], height=300), width='stretch')
    st.caption(('Error bands: production (slow-mode tiered Bartlett with error of error). ' if cal else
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
        st.altair_chart(ch.history(numbers.astype(float), y, np.zeros(n, bool), title=f't²E({at:g})',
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
        st.altair_chart(ch.lines(rows, 't', 'τ_int (configurations)', title_x='t/a²', title_y='τ_int (configurations)',
                                 band=('lo', 'hi'), height=230), width='stretch')
    with right:
        if p is not None:
            frame = pd.concat([pd.DataFrame({'t': tt, 'factor': 1/p.deficit, 'term': '1/deficit (slow mode)'}),
                               pd.DataFrame({'t': tt, 'factor': p.error_of_error, 'term': 'F (error of error)'}),
                               pd.DataFrame({'t': tt, 'factor': p.error_of_error/p.deficit, 'term': 'total'})])
            st.altair_chart(ch.lines(frame, 't', 'factor', 'term', title_x='t/a²',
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
            st.altair_chart(ch.heatmap(corr, t[sel], title='t/a²', height=300), width='stretch')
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
            st.altair_chart(ch.lines(frame, 'rank', 'eigenvalue', title_x='eigenvalue rank',
                                     title_y='correlation eigenvalue', log_y=True, points=True, height=180),
                            width='stretch')
            st.caption(f'Eigenvalues of the correlation matrix (those above rounding). With N_eff = {n_eff:.0f} '
                       f'effective samples, sampling noise alone spreads unit eigenvalues up to about {edge:.2f} '
                       f'(Marchenko–Pastur edge); each eigenvalue carries a relative error of order '
                       f'√(2/N_eff) = {np.sqrt(2/max(n_eff, 1)):.2f}.')

    st.markdown('#### Topological charge at the largest flow time')
    q = flow['Q'][:, -1]
    sq = series_stats(q, 1, key)
    left, right = st.columns([5, 2], gap='large')
    with left:
        st.altair_chart(ch.history(numbers.astype(float), q, np.zeros(n, bool), title=f'Q (t/a² = {t[-1]:g})',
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
        rows.append(('production (× error of error)', s['production']))
    frame = pd.DataFrame([{'estimator': k, 'error': np.sqrt(v), 'ratio to naive': np.sqrt(v/s['naive'])}
                          for k, v in rows])
    left, right = st.columns([3, 2], gap='large')
    with left:
        st.markdown('#### Error of the mean by estimator')
        st.altair_chart(ch.bars(frame, 'estimator', 'error', title='error of the mean', fmt='.3g'), width='stretch')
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
            cols[1].metric('Error of error F', f"{s['error_of_error']:.2f}", 'variance × F', delta_color='off', delta_arrow='off',
                           border=True)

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
        st.altair_chart(ch.lines(pd.concat(scan).dropna(), 'window', 'error', 'estimator',
                                 title_x='lag / batch / window (configurations)', title_y='error of the mean',
                                 log_x=True, rules=[(s['lag'], 'tier lag'), (int(s['window']), 'Wolff W')],
                                 height=260), width='stretch')
        st.caption('A resolved autocorrelation gives a plateau; an estimator still rising at its chosen window '
                   'misses part of the variance (the slow-mode correction and error of error account for it in '
                   'production).')
    with right:
        k = np.arange(0, min(len(g.rho), 120))
        frames = [pd.DataFrame({'lag': k, 'ρ': g.rho[k, 0], 'curve': 'measured'})]
        if cal:
            frames.append(pd.DataFrame({'lag': k, 'ρ': est.slow_mode_rho(s['tau'], cal.slow_share, cal.slow_time, k),
                                        'curve': f'model: f = {cal.slow_share:g}, τ_s = {cal.slow_time:g}'}))
            frames.append(pd.DataFrame({'lag': k, 'ρ': est.slow_mode_rho(s['tau'], 0.0, 1.0, k),
                                        'curve': 'model without slow mode'}))
        st.altair_chart(ch.lines(pd.concat(frames), 'lag', 'ρ', 'curve', title_x='lag (configurations)',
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
    st.altair_chart(chart + alt.Chart(final).mark_rule(color=T['ink2'], strokeDash=[4, 3]).encode(y='y:Q'),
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
    stream = pick_stream()
    if stream is None:
        st.error(f'No catalogue files (*-info.json) in {ens.DATA_DIR}.')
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
    hero(stream, data)
    if not production.any():
        st.warning('Every trajectory of this stream is marked as thermalization (no cut file, or a cut beyond the '
                   'last trajectory). Use "Try another cut" in the sidebar to look at the statistics.',
                   icon=':material/hourglass_top:')
    energy = energy_metrics(data, production, every, key) if production.any() else {}
    kpis(stream, data, production, energy, key, every)
    statuses(stream, data, production, energy, every, key)
    st.space('small')
    tabs = st.tabs(['Overview', 'Energy & reversibility', 'Solvers & cost', 'Observables', 'Gradient flow',
                    'Error analysis', 'Provenance'])
    with tabs[0]:
        tab_overview(data, production, numbers, thermal, every, key)
    with tabs[1]:
        tab_energy(data, production, numbers, thermal, energy, every, key)
    with tabs[2]:
        tab_solvers(data, production, numbers, thermal, every, key)
    with tabs[3]:
        tab_observables(data, production, numbers, thermal, every, key)
    with tabs[4]:
        tab_flow(stream, every, key)
    with tabs[5]:
        if production.any():
            tab_errors(stream, data, production, numbers, every, key)
    with tabs[6]:
        tab_provenance(stream, data)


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
        st.altair_chart((theory + points).properties(height=380), width='stretch')
        st.caption('Dashed: erfc(√⟨ΔH⟩/2), the acceptance of Gaussian ΔH with ⟨e^−ΔH⟩ = 1. Point size: L; shape: '
                   'mass. Streams far from the curve have non-Gaussian ΔH (tails, spikes).')


def error_model_page() -> None:
    style()
    st.markdown('<div class="hero"><div class="eyebrow">Production error treatment</div>'
                '<div class="title">Error model</div><div class="meta">Slow-mode tiered Bartlett with error of error, '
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
        st.markdown('#### Error of the error: F(n, τ) = E[true / estimated variance]')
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
        st.altair_chart((chart + text).properties(height=200), width='stretch')
        st.caption('F multiplies the slow-mode-corrected Bartlett variance of a history of n configurations whose '
                   'Wolff time falls in the τ bin; it is the mean ratio of the true variance (from the long '
                   'histories) to the estimate on their pieces.')
        with st.expander('Table with errors and piece counts'):
            st.code(cal.table_report.replace('; ', ';\n'), language=None, wrap_lines=True)


pages = [st.Page(ensemble_page, title='Ensemble', icon=':material/blur_on:', default=True, url_path='ensemble'),
         st.Page(overview_page, title='All ensembles', icon=':material/grid_view:', url_path='overview'),
         st.Page(error_model_page, title='Error model', icon=':material/functions:', url_path='errors')]
st.navigation(pages).run()
