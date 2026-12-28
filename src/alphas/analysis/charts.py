"""Altair chart builders for the ensemble browser.

Colors: the dataviz reference palette (light / dark steps of the same hues). Categorical slots are used in fixed
order and at most three at a time (the all-pairs validated set); status colors only with an icon and a label.
Long Monte Carlo histories are drawn as a min-max envelope with the bucket means once they exceed MAX_POINTS.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

MAX_POINTS = 4000

LIGHT = {'series': ['#257de0', '#f47230', '#00b894'], 'mass': ['#84b9f3', '#338ced', '#1b64be', '#0e3d7e'],
         'muted': '#b3b3b3', 'ink': '#191919', 'ink2': '#666666',
         'grid': '#e7e7e7', 'axis': '#c2c2c2', 'band': '#257de0', 'neutral': '#efefef'}
DARK = {'series': ['#338ced', '#e76624', '#00a888'], 'mass': ['#cce3fd', '#84b9f3', '#338ced', '#1b64be'],
        'muted': '#5c5c5c', 'ink': '#efefef', 'ink2': '#9c9c9c',
        'grid': '#303030', 'axis': '#474747', 'band': '#338ced', 'neutral': '#383838'}
STATUS = {'good': '#0aac23', 'warning': '#fbb315', 'serious': '#f18a59', 'critical': '#dc3c3d'}
SEQUENTIAL = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']

TOKENS = dict(LIGHT)


def use_theme(dark: bool) -> None:
    TOKENS.clear()
    TOKENS.update(DARK if dark else LIGHT)


def robust_domain(y: np.ndarray, q: float = 0.002, pad: float = 0.08, spread: float = 12.0):
    """Axis range: the central quantiles, limited to median +- spread robust standard deviations, so that a few
    huge values (energy spikes) do not flatten the rest; values outside are pinned to the edge (clamp)."""
    y = y[np.isfinite(y)]
    if y.size == 0:
        return None
    lo, hi = np.quantile(y, [q, 1 - q]) if y.size > 50 else (y.min(), y.max())
    if y.size > 50:
        median = np.median(y)
        scale = 1.4826*np.median(np.abs(y - median))
        if scale > 0:
            lo, hi = max(lo, median - spread*scale), min(hi, median + spread*scale)
    if hi <= lo:
        hi, lo = lo + 1e-12 + abs(lo)*1e-6, lo - 1e-12 - abs(lo)*1e-6
    span = hi - lo
    return [float(lo - pad*span), float(hi + pad*span)]


def number_format(values) -> str | None:
    """Axis format: scientific for very small or very large magnitudes, Vega's default otherwise."""
    v = np.abs(np.asarray(values, float))
    v = v[np.isfinite(v) & (v > 0)]
    if v.size and (v.max() < 1e-3 or v.max() >= 1e6):
        return '.2~e'
    return None


def _axis(title, values, **kw) -> alt.Axis:
    fmt = number_format(values)
    return alt.Axis(title=title, format=fmt, **kw) if fmt else alt.Axis(title=title, **kw)


def _decimate(x: np.ndarray, y: np.ndarray, phase: np.ndarray):
    """(points frame, envelope frame or None): every point, or bucket mean/min/max beyond MAX_POINTS."""
    ok = np.isfinite(y)
    x, y, phase = x[ok], y[ok], phase[ok]
    if len(x) <= MAX_POINTS:
        return pd.DataFrame({'x': x, 'y': y, 'phase': phase}), None
    buckets = np.array_split(np.arange(len(x)), MAX_POINTS//2)
    rows = [(x[b].mean(), y[b].mean(), y[b].min(), y[b].max(), phase[b][0]) for b in buckets if len(b)]
    frame = pd.DataFrame(rows, columns=['x', 'y', 'lo', 'hi', 'phase'])
    return frame[['x', 'y', 'phase']], frame


def history(x, y, thermalization, *, title: str, mean=None, error=None, height: int = 210, hist: bool = True,
            y_domain=None, unit: str = 'trajectory', zero=None) -> alt.Chart:
    """Monte Carlo history: thermalization in the muted ink, production in series 1, the production mean and its
    error as a band over the production range, an optional reference line, and a marginal histogram."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    phase = np.where(np.asarray(thermalization, bool), 'thermalization', 'production')
    points, envelope = _decimate(x, y, phase)
    domain = y_domain or robust_domain(y[~np.asarray(thermalization, bool)] if (~np.asarray(thermalization, bool)).any() else y)
    scale = alt.Scale(domain=domain, clamp=True, zero=False) if domain else alt.Scale(zero=False)
    has_thermalization = bool(np.asarray(thermalization, bool).any())
    color = alt.Color('phase:N', scale=alt.Scale(domain=['thermalization', 'production'],
                                                 range=[TOKENS['muted'], TOKENS['series'][0]]),
                      legend=alt.Legend(orient='top', title=None, direction='horizontal', symbolOpacity=1)
                      if has_thermalization else None)
    base = alt.Chart(points).encode(x=alt.X('x:Q', title=unit, scale=alt.Scale(zero=False, nice=False)))
    hover = alt.selection_point(nearest=True, on='pointerover', fields=['x'], empty=False, clear='pointerout')
    tooltip = [alt.Tooltip('x:Q', title=unit, format=',.0f'), alt.Tooltip('y:Q', title=title, format='.6g'),
               alt.Tooltip('phase:N', title='phase')]
    if envelope is None:
        marks = base.mark_circle(size=9, opacity=0.6).encode(y=alt.Y('y:Q', title=title, scale=scale), color=color)
    else:
        band = alt.Chart(envelope).mark_area(opacity=0.25, interpolate='step').encode(
            x='x:Q', y=alt.Y('lo:Q', scale=scale, title=title), y2='hi:Q', color=color)
        marks = band + base.mark_line(strokeWidth=1).encode(y=alt.Y('y:Q', title=title, scale=scale), color=color)
    layers = [marks]
    production = points[points.phase == 'production']
    if mean is not None and np.isfinite(mean) and len(production):
        lo, hi = float(production.x.min()), float(production.x.max())
        stats = pd.DataFrame({'x': [lo, hi], 'mean': [mean]*2, 'lo': [mean - (error or 0)]*2,
                              'hi': [mean + (error or 0)]*2})
        layers.append(alt.Chart(stats).mark_area(opacity=0.22, color=TOKENS['series'][1]).encode(
            x='x:Q', y=alt.Y('lo:Q', scale=scale), y2='hi:Q'))
        layers.append(alt.Chart(stats).mark_line(strokeWidth=2, color=TOKENS['series'][1]).encode(
            x='x:Q', y=alt.Y('mean:Q', scale=scale)))
    if zero is not None:
        layers.append(alt.Chart(pd.DataFrame({'y': [zero]})).mark_rule(color=TOKENS['axis'], strokeDash=[4, 3])
                      .encode(y=alt.Y('y:Q', scale=scale)))
    layers.append(base.mark_rule(color=TOKENS['ink2'], strokeWidth=1).encode(
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0)), tooltip=tooltip).add_params(hover))
    chart = alt.layer(*layers).properties(height=height)
    if not hist or not len(production):
        return chart
    values = production.y.to_numpy()
    if domain:
        values = values[(values >= domain[0]) & (values <= domain[1])]
    counts, edges = np.histogram(values, bins=max(10, min(60, int(np.sqrt(len(values))))), range=domain)
    frame = pd.DataFrame({'lo': edges[:-1], 'hi': edges[1:], 'count': counts})
    frame['zero'] = 0
    side = alt.Chart(frame).mark_rect(color=TOKENS['series'][0], opacity=0.75).encode(
        y=alt.Y('lo:Q', scale=scale, axis=None), y2='hi:Q',
        x=alt.X('zero:Q', title='count', axis=alt.Axis(tickCount=2)), x2='count:Q',
        tooltip=[alt.Tooltip('lo:Q', format='.5g', title='from'), alt.Tooltip('hi:Q', format='.5g', title='to'),
                 'count:Q']).properties(width=90, height=height)
    return alt.hconcat(chart, side, spacing=4)


def lines(frame: pd.DataFrame, x: str, y: str, series: str | None = None, *, title_x: str, title_y: str,
          band: tuple[str, str] | None = None, log_x: bool = False, log_y: bool = False, height: int = 260,
          rules: list[tuple[float, str]] = (), points: bool = False, y_domain=None) -> alt.Chart:
    """Lines (one per series, at most three), optional error band, crosshair tooltip and labelled vertical rules."""
    names = list(dict.fromkeys(frame[series])) if series else []
    color = (alt.Color(f'{series}:N', scale=alt.Scale(domain=names, range=TOKENS['series'][:len(names)]),
                       legend=alt.Legend(orient='top', title=None, direction='horizontal', symbolOpacity=1))
             if series else alt.value(TOKENS['series'][0]))
    xs = alt.Scale(type='log' if log_x else 'linear', zero=False, nice=False)
    ys = alt.Scale(type='log' if log_y else 'linear', zero=False, domain=y_domain) if y_domain else \
        alt.Scale(type='log' if log_y else 'linear', zero=False)
    integer_x = bool(len(frame)) and np.all(np.mod(np.asarray(frame[x], float), 1) == 0) and not log_x
    base = alt.Chart(frame).encode(x=alt.X(f'{x}:Q', title=title_x, scale=xs,
                                           axis=alt.Axis(format='d', tickMinStep=1) if integer_x else alt.Axis()))
    yaxis = _axis(title_y, frame[y])
    layers = []
    if band:
        layers.append(base.mark_area(opacity=0.2).encode(y=alt.Y(f'{band[0]}:Q', scale=ys, axis=yaxis),
                                                         y2=f'{band[1]}:Q', color=color))
    layers.append(base.mark_line(strokeWidth=2, point=points).encode(y=alt.Y(f'{y}:Q', axis=yaxis, scale=ys),
                                                                     color=color))
    hover = alt.selection_point(nearest=True, on='pointerover', fields=[x], empty=False, clear='pointerout')
    tips = [alt.Tooltip(f'{x}:Q', title=title_x, format='.4g')]
    if series:
        tips.append(alt.Tooltip(f'{series}:N'))
    tips.append(alt.Tooltip(f'{y}:Q', title=title_y, format='.6g'))
    if band:
        tips += [alt.Tooltip(f'{band[0]}:Q', format='.6g', title='lower'),
                 alt.Tooltip(f'{band[1]}:Q', format='.6g', title='upper')]
    layers.append(base.mark_rule(color=TOKENS['ink2']).encode(
        opacity=alt.condition(hover, alt.value(0.5), alt.value(0)), tooltip=tips).add_params(hover))
    for value, label in rules:
        rule = pd.DataFrame({'x': [value], 'label': [label]})
        layers.append(alt.Chart(rule).mark_rule(color=TOKENS['ink2'], strokeDash=[4, 3]).encode(x='x:Q'))
        layers.append(alt.Chart(rule).mark_text(align='left', dx=4, dy=-4, color=TOKENS['ink2'], fontSize=11,
                                                baseline='top').encode(x='x:Q', y=alt.value(2), text='label:N'))
    return alt.layer(*layers).properties(height=height)


def bars(frame: pd.DataFrame, category: str, value: str, *, title: str, error: str | None = None,
         reference: float | None = None, height: int | None = None, log: bool = False, fmt: str = '.4g') -> alt.Chart:
    """Horizontal bars of one quantity (one hue), with optional error bars and a reference rule."""
    order = list(frame[category])
    frame = frame.copy()
    positive = frame[value][frame[value] > 0]
    frame['_base'] = float(positive.min())/3 if log and len(positive) else 0.0
    scale = alt.Scale(type='log') if log else alt.Scale(zero=True)
    base = alt.Chart(frame).encode(y=alt.Y(f'{category}:N', sort=order, title=None,
                                           axis=alt.Axis(labelLimit=320, labelOverlap=False)))
    tips = [alt.Tooltip(f'{category}:N'), alt.Tooltip(f'{value}:Q', format=fmt)]
    layers = [base.mark_bar(color=TOKENS['series'][0], cornerRadiusEnd=4, height=14).encode(
        x=alt.X('_base:Q', axis=_axis(title, frame[value]), scale=scale), x2=f'{value}:Q', tooltip=tips)]
    if error:
        frame = frame.assign(_lo=frame[value] - frame[error], _hi=frame[value] + frame[error])
        layers.append(alt.Chart(frame).mark_rule(color=TOKENS['ink'], strokeWidth=1.5).encode(
            y=alt.Y(f'{category}:N', sort=order), x='_lo:Q', x2='_hi:Q'))
    if reference is not None:
        layers.append(alt.Chart(pd.DataFrame({'r': [reference]})).mark_rule(
            color=TOKENS['ink2'], strokeDash=[4, 3]).encode(x='r:Q'))
    return alt.layer(*layers).properties(height=height or 28*len(order) + 20)


def heatmap(matrix: np.ndarray, labels, *, title: str, diverging: bool = True, height: int = 320) -> alt.Chart:
    labels = [f'{v:g}' if isinstance(v, (int, float, np.integer, np.floating)) else str(v) for v in labels]
    i, j = np.meshgrid(range(len(labels)), range(len(labels)), indexing='ij')
    frame = pd.DataFrame({'row': np.array(labels)[i.ravel()], 'column': np.array(labels)[j.ravel()],
                          'value': matrix.ravel()})
    scale = (alt.Scale(domain=[-1, 0, 1], range=['#1757ac', TOKENS['neutral'], '#dc3c3d']) if diverging
             else alt.Scale(range=SEQUENTIAL))
    return alt.Chart(frame).mark_rect().encode(
        x=alt.X('column:O', sort=labels, title=title, axis=alt.Axis(labelOverlap=True)),
        y=alt.Y('row:O', sort=labels, title=title, axis=alt.Axis(labelOverlap=True)),
        color=alt.Color('value:Q', scale=scale, legend=alt.Legend(title=None)),
        tooltip=['row:N', 'column:N', alt.Tooltip('value:Q', format='.3f')]).properties(height=height)


def complex_plane(re, im, order, *, title: str, height: int = 320) -> alt.Chart:
    """Polyakov loop in the complex plane, colored by Monte Carlo time (one sequential hue), with the Z3 axes."""
    frame = pd.DataFrame({'re': re, 'im': im, 'order': order}).dropna()
    if len(frame) > MAX_POINTS:
        frame = frame.iloc[np.linspace(0, len(frame) - 1, MAX_POINTS).astype(int)]
    reach = float(np.nanmax(np.hypot(frame.re, frame.im))) * 1.15 if len(frame) else 1.0
    axes = pd.DataFrame([{'x': 0, 'y': 0, 'x2': reach*np.cos(a), 'y2': reach*np.sin(a)}
                         for a in (0, 2*np.pi/3, -2*np.pi/3)])
    domain = [-reach, reach]
    sector = alt.Chart(axes).mark_rule(color=TOKENS['axis'], strokeDash=[4, 3]).encode(
        x=alt.X('x:Q', scale=alt.Scale(domain=domain)), y=alt.Y('y:Q', scale=alt.Scale(domain=domain)), x2='x2:Q', y2='y2:Q')
    dots = alt.Chart(frame).mark_circle(size=14, opacity=0.7).encode(
        x=alt.X('re:Q', title=f'Re {title}', scale=alt.Scale(domain=domain)),
        y=alt.Y('im:Q', title=f'Im {title}', scale=alt.Scale(domain=domain)),
        color=alt.Color('order:Q', title='trajectory', scale=alt.Scale(range=SEQUENTIAL[1:])),
        tooltip=[alt.Tooltip('order:Q', title='trajectory', format=',.0f'), alt.Tooltip('re:Q', format='.4g'),
                 alt.Tooltip('im:Q', format='.4g')])
    return (sector + dots).properties(height=height, width=height)


def cumulative_acceptance(x, accepted, *, x_domain=None, height: int = 230) -> alt.Chart:
    """Running acceptance rate over the production trajectories, the final value as a rule and the cut as a
    vertical line (the start of production)."""
    x = np.asarray(x, float)
    a = np.asarray(accepted, float)
    ok = np.isfinite(a)
    x, a = x[ok], a[ok]
    rate = np.cumsum(a)/np.arange(1, len(a) + 1)
    keep = np.unique(np.linspace(0, len(x) - 1, min(len(x), MAX_POINTS)).astype(int))
    frame = pd.DataFrame({'trajectory': x[keep], 'rate': rate[keep]})
    xs = alt.Scale(domain=x_domain, nice=False) if x_domain else alt.Scale(zero=False, nice=False)
    hover = alt.selection_point(nearest=True, on='pointerover', fields=['trajectory'], empty=False,
                                clear='pointerout')
    base = alt.Chart(frame).encode(x=alt.X('trajectory:Q', title='trajectory', scale=xs))
    line = base.mark_line(strokeWidth=2, color=TOKENS['series'][0]).encode(
        y=alt.Y('rate:Q', title='cumulative acceptance rate', scale=alt.Scale(domain=[0, 1])))
    rule = base.mark_rule(color=TOKENS['ink2']).encode(
        opacity=alt.condition(hover, alt.value(0.5), alt.value(0)),
        tooltip=[alt.Tooltip('trajectory:Q', format=',.0f'), alt.Tooltip('rate:Q', format='.4f',
                                                                          title='cumulative rate')]).add_params(hover)
    final = alt.Chart(pd.DataFrame({'y': [rate[-1]]})).mark_rule(color=TOKENS['series'][1], strokeWidth=1.5).encode(
        y='y:Q')
    cut = alt.Chart(pd.DataFrame({'x': [x[0]]})).mark_rule(color=TOKENS['ink']).encode(x='x:Q')
    return alt.layer(line, final, cut, rule).properties(height=height)


def across_volumes(frame: pd.DataFrame, value: str, *, title: str, error: str | None = None,
                   reference: float | None = None, y_domain=None, height: int = 240) -> alt.Chart:
    """One quantity against L/a at fixed beta: mass by a one-hue ramp (ordered) and by shape, masses side by
    side within each volume, error bars when given."""
    masses = sorted(frame['am'].unique())
    names = [f'{m:g}' for m in masses]
    frame = frame.assign(mass=frame['am'].map(lambda m: f'{m:g}'))
    color = alt.Color('mass:N', sort=names, title='am', scale=alt.Scale(domain=names,
                                                                         range=TOKENS['mass'][-len(names):]))
    shape = alt.Shape('mass:N', sort=names, title='am')
    ys = alt.Scale(domain=y_domain, zero=False) if y_domain else alt.Scale(zero=False)
    x = alt.X('L:O', title='L/a', axis=alt.Axis(labelAngle=0))
    offset = alt.XOffset('mass:N', sort=names)
    tips = ['stream:N', alt.Tooltip(f'{value}:Q', format='.6g')] + (
        [alt.Tooltip(f'{error}:Q', format='.2g', title='error')] if error else [])
    layers = []
    if error:
        bars = frame.assign(_lo=frame[value] - frame[error], _hi=frame[value] + frame[error])
        layers.append(alt.Chart(bars).mark_rule(strokeWidth=1.5).encode(
            x=x, xOffset=offset, y=alt.Y('_lo:Q', scale=ys, title=title), y2='_hi:Q', color=color))
    layers.append(alt.Chart(frame).mark_point(filled=True, size=70, opacity=1).encode(
        x=x, xOffset=offset, y=alt.Y(f'{value}:Q', scale=ys, title=title), color=color, shape=shape,
        tooltip=tips))
    if reference is not None:
        layers.append(alt.Chart(pd.DataFrame({'y': [reference]})).mark_rule(
            color=TOKENS['ink2'], strokeDash=[4, 3]).encode(y='y:Q'))
    return alt.layer(*layers).properties(height=height)
