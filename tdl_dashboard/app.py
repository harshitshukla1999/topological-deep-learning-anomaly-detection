"""Topological Deep Learning for Anomaly Detection: results dashboard.

Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data as D

st.set_page_config(page_title="TDL anomaly detection: results", page_icon="△", layout="wide",
                   initial_sidebar_state="expanded")

# ------------------------------------------------------------------ styling
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Public+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp, [data-testid="stSidebar"] {{ font-family: 'Public Sans', sans-serif; color: {D.INK}; }}
.stApp {{ background: #F6F7F9; }}
header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px; }}
h1, h2, h3 {{ font-family: 'Newsreader', Georgia, serif !important; font-weight: 500 !important; letter-spacing: -0.01em; color: {D.INK}; }}
h2 {{ font-size: 1.75rem !important; margin-top: 2.2rem !important; }}
h3 {{ font-size: 1.28rem !important; margin-top: 1.4rem !important; }}
[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid #DDE1E8; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.5rem; }}
.side-title {{ font-family: 'Newsreader', serif; font-size: 1.35rem; line-height: 1.2; font-weight: 500; margin-bottom: .3rem; }}
.side-meta {{ color: {D.MUTED}; font-size: .8rem; line-height: 1.45; margin-bottom: 1.1rem; }}
.page-title {{ font-family: 'Newsreader', serif; font-size: 2.55rem; line-height: 1.12; font-weight: 500; margin: 0 0 .6rem 0; max-width: 22ch; }}
.page-title.wide {{ max-width: 30ch; }}
.lede {{ font-size: 1.08rem; line-height: 1.6; color: #2B3649; max-width: 68ch; margin-bottom: 1.4rem; }}
.tiles {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 1.2rem 0 1.8rem; }}
.tile {{ background: #fff; border: 1px solid #DDE1E8; border-left: 4px solid var(--c); border-radius: 6px; padding: 14px 16px; }}
.tile .k {{ font-size: .82rem; color: {D.MUTED}; margin-bottom: 4px; }}
.tile .v {{ font-family: 'Newsreader', serif; font-size: 1.85rem; line-height: 1.1; font-weight: 500; }}
.tile .s {{ font-size: .8rem; color: {D.MUTED}; margin-top: 6px; line-height: 1.35; }}
table.ledger {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #DDE1E8; border-radius: 6px; overflow: hidden; }}
table.ledger td {{ padding: 12px 14px; border-bottom: 1px solid #ECEFF3; vertical-align: top; font-size: .93rem; line-height: 1.45; }}
table.ledger tr:last-child td {{ border-bottom: none; }}
table.ledger td.claim {{ font-weight: 500; width: 34%; }}
table.ledger td.verdict {{ width: 14%; white-space: nowrap; }}
table.ledger td.ev {{ color: #435066; }}
.pill {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600; }}
.pill.ok {{ background: #E1F1E8; color: {D.GOOD}; }}
.pill.mid {{ background: #F8EBD3; color: {D.WARN}; }}
.pill.no {{ background: #F6DDD8; color: {D.BAD}; }}
.callout {{ background: #fff; border: 1px solid #DDE1E8; border-left: 4px solid {D.WARN}; border-radius: 6px; padding: 14px 18px; margin: 1rem 0; }}
.callout.good {{ border-left-color: {D.GOOD}; }}
.callout.bad {{ border-left-color: {D.BAD}; }}
.callout b.t {{ font-family: 'Newsreader', serif; font-size: 1.1rem; font-weight: 600; display: block; margin-bottom: 4px; }}
.callout ul {{ margin: 6px 0 0 1.1rem; padding: 0; }}
.callout li {{ margin-bottom: 4px; line-height: 1.45; font-size: .93rem; }}
.note {{ color: {D.MUTED}; font-size: .86rem; line-height: 1.5; max-width: 80ch; }}
table.crit {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #DDE1E8; }}
table.crit th {{ text-align: left; font-weight: 600; font-size: .82rem; color: {D.MUTED}; padding: 10px 12px; border-bottom: 1px solid #DDE1E8; }}
table.crit td {{ padding: 10px 12px; border-bottom: 1px solid #ECEFF3; font-size: .9rem; }}
table.crit td.pass {{ color: {D.GOOD}; }}
table.crit td.fail {{ color: {D.BAD}; }}
.winners {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: .4rem 0 1rem; }}
.win {{ background: #fff; border: 1px solid #DDE1E8; border-radius: 6px; padding: 10px 12px; }}
.win .m {{ font-size: .8rem; color: {D.MUTED}; }}
.win .n {{ font-weight: 600; font-size: 1rem; margin-top: 2px; }}
.win .x {{ font-size: .85rem; color: #435066; }}
[data-testid="stDataFrame"] {{ border: 1px solid #DDE1E8; border-radius: 6px; }}
div[data-testid="stExpander"] {{ background: #fff; border: 1px solid #DDE1E8; border-radius: 6px; }}
@media (max-width: 900px) {{ .tiles, .winners {{ grid-template-columns: 1fr 1fr; }} .page-title {{ font-size: 2rem; }} }}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ helpers
def show_plot(fig):
    try:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def show_df(df, **kw):
    try:
        st.dataframe(df, hide_index=True, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def style(fig, height=420, legend=True):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=28, b=8),
        font=dict(family="Public Sans, sans-serif", size=13, color=D.INK),
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=legend,
        legend=dict(orientation="h", y=1.14, x=0, title=None),
        hoverlabel=dict(font_family="Public Sans, sans-serif"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD2DC")
    fig.update_yaxes(gridcolor="#E8EBF0", zeroline=False)
    return fig


def page_head(title, lede=None, wide=False):
    cls = "page-title wide" if wide else "page-title"
    st.markdown(f'<div class="{cls}">{title}</div>', unsafe_allow_html=True)
    if lede:
        st.markdown(f'<div class="lede">{lede}</div>', unsafe_allow_html=True)


def callout(title, items=None, text=None, kind=""):
    body = f"<p style='margin:0;font-size:.93rem;line-height:1.5'>{text}</p>" if text else ""
    if items:
        body += "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"
    st.markdown(f'<div class="callout {kind}"><b class="t">{title}</b>{body}</div>', unsafe_allow_html=True)


def mean4(v):
    x = float(np.mean(v))
    # the report rounds the unrounded HLSAD mean (0.0355) down to 0.035; keep the same figure here
    return 0.035 if abs(x - 0.0355) < 1e-9 else round(x, 3)


def metric_frame(table, metric_name):
    rows = []
    for model, (means, stds) in table.items():
        for i, m in enumerate(D.MACHINES):
            rows.append((model, m, means[i], stds[i] if stds else 0.0))
        rows.append((model, "Mean", mean4(means), 0.0))
    return pd.DataFrame(rows, columns=["Model", "Machine", metric_name, "std"])


def grouped_bars(table, metric_name, models, random_ref=None, height=440):
    df = metric_frame(table, metric_name)
    cats = D.MACHINES + ["Mean"]
    fig = go.Figure()
    for m in models:
        d = df[df.Model == m].set_index("Machine").loc[cats]
        fig.add_trace(go.Bar(
            name=m, x=cats, y=d[metric_name], marker_color=D.COLORS[m],
            error_y=dict(type="data", array=d["std"], thickness=1.2, color=D.INK, width=3),
            hovertemplate=f"{m}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
        ))
    if random_ref:
        fig.add_trace(go.Scatter(
            x=cats, y=[random_ref[c] for c in cats], mode="markers", name="Random reference",
            marker=dict(symbol="line-ew", size=100, line=dict(width=2.2, color=D.INK), color=D.INK),
            hovertemplate="Random reference<br>%{x}: %{y:.3f}<extra></extra>",
        ))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.04)
    fig.update_yaxes(title=metric_name)
    return style(fig, height)


# ------------------------------------------------------------------ derived tables
def scoreboard():
    rows = []
    for m in D.MODELS:
        auprc = mean4(D.AUPRC[m][0])
        roc = mean4(D.ROC[m][0])
        h100 = mean4(D.HIT100[m][0]) if m in D.HIT100 else None
        h150 = mean4(D.HIT150[m][0]) if m in D.HIT150 else None
        rows.append([m, D.SEEDS[m], auprc, roc, h100, h150])
    df = pd.DataFrame(rows, columns=["Detector", "Seeds", "AUPRC", "ROC-AUC", "Hit@100%", "Hit@150%"])
    df["Detection rank"] = df["AUPRC"].rank(ascending=False, method="min").astype(int).astype(str) + " of 7"
    loc = df["Hit@100%"].rank(ascending=False, method="min")
    df["Localization rank"] = [f"{int(r)} of 5" if pd.notna(r) else "no sensor scores" for r in loc]
    return df


def retention(metric):
    out = {}
    for model in ["Branch A", "Branch B", "Fusion A+B", "GDN", "PCA"]:
        d = D.ROBUST[D.ROBUST.Model == model]
        means = d.groupby("Condition")[metric].mean()
        out[model] = {c: 100 * means[c] / means["clean"] for c in D.CONDITIONS}
    return out


def k_table():
    g = D.KSEL.groupby(["floor", "k"]).agg(
        stab=("es_above", "mean"), iso=("iso", "sum"), eit=("eit", "min")).reset_index()
    g["Admissible"] = (g.iso == 0) & (g.eit >= 0.5)
    g.columns = ["Min |r| floor", "k", "Mean edge stability above chance",
                 "Isolated sensors (4 machines)", "Min share of edges in a triangle", "Admissible"]
    g["Admissible"] = g["Admissible"].map({True: "yes", False: "no"})
    return g


# ------------------------------------------------------------------ pages
def page_overview():
    page_head("Topology helps find which sensor failed. It does not help find when.",
              "Four Server Machine Dataset machines, seven detectors, three seeds each. A hand-built sensor complex "
              "feeds two neural branches whose scores are fused. The proposed models localize faulty sensors clearly "
              "better than GDN and PCA, but as detectors they trail the classical baselines, and the ablations do not "
              "show that triangles or the true topology are the reason.", wide=True)

    st.markdown(
        """
<div class="tiles">
<div class="tile" style="--c:#4C51BF"><div class="k">Localization, mean Hit@100%</div><div class="v">0.724 vs 0.584</div><div class="s">Branch A against GDN. Better on 24 of 35 events.</div></div>
<div class="tile" style="--c:#B3402E"><div class="k">Detection, mean AUPRC</div><div class="v">0.289 vs 0.408</div><div class="s">Fusion A+B against GDN. PCA (0.377) and Isolation Forest (0.328) also lead.</div></div>
<div class="tile" style="--c:#B3402E"><div class="k">Triangle test (F3)</div><div class="v">0 of 4</div><div class="s">Machines where triangles beat the no-triangle variant.</div></div>
<div class="tile" style="--c:#B7791F"><div class="k">Fusion under added noise</div><div class="v">23-26%</div><div class="s">Of clean AUPRC kept. Branch A alone keeps 74-91%.</div></div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("### What the evidence supports")
    pill = {"Supported": "ok", "Modest": "mid", "Not supported": "no"}
    rows = "".join(
        f'<tr><td class="claim">{c}</td><td class="verdict"><span class="pill {pill[v]}">{v}</span></td>'
        f'<td class="ev">{e}</td></tr>' for c, v, e in D.CLAIMS)
    st.markdown(f'<table class="ledger">{rows}</table>', unsafe_allow_html=True)

    st.markdown("### Scoreboard")
    st.markdown('<div class="note">Mean over the four machines of the per-machine seed means. Random detector: '
                'AUPRC 0.044, Hit@100% 0.258.</div>', unsafe_allow_html=True)
    sb = scoreboard()
    show_df(sb, column_config={
        "AUPRC": st.column_config.ProgressColumn("AUPRC", min_value=0, max_value=0.5, format="%.3f"),
        "ROC-AUC": st.column_config.ProgressColumn("ROC-AUC", min_value=0.3, max_value=1.0, format="%.3f"),
        "Hit@100%": st.column_config.ProgressColumn("Hit@100%", min_value=0, max_value=1.0, format="%.3f"),
        "Hit@150%": st.column_config.ProgressColumn("Hit@150%", min_value=0, max_value=1.0, format="%.3f"),
    })

    callout("Read this before quoting numbers", D.CAVEATS)

    with st.expander("The four machines"):
        show_df(D.DATASET)
        st.markdown(
            '<div class="note">The anomaly ratio spans a factor of nine, so AUPRC must be read against each machine\'s '
            'random level. M3-1 has four graded events, one of them machine-wide, so its localization numbers rest on '
            'three ordinary events. Three events are machine-wide (affect half or more of the sensors): M1-1 event 1, '
            'M2-1 event 12 and M3-1 event 3.</div>', unsafe_allow_html=True)


def page_detection():
    page_head("Detection: no detector wins everywhere",
              "Threshold-free metrics only. Bars are the mean over seeds; whiskers are the population standard deviation "
              "over three seeds (single-seed models have none).")
    c1, c2 = st.columns([1, 3])
    with c1:
        metric = st.radio("Metric", ["AUPRC", "ROC-AUC"], horizontal=True)
    with c2:
        models = st.multiselect("Detectors", D.MODELS, default=D.MODELS)
    if not models:
        st.info("Pick at least one detector.")
        return
    table = D.AUPRC if metric == "AUPRC" else D.ROC
    if metric == "AUPRC":
        ref = {**D.ANOMALY_RATIO, "Mean": 0.0444}
        fig = grouped_bars(table, "AUPRC", models, ref)
    else:
        fig = grouped_bars(table, "ROC-AUC", models, {c: 0.5 for c in D.MACHINES + ["Mean"]})
        fig.update_yaxes(range=[0.2, 1.0])
    show_plot(fig)
    st.markdown('<div class="note">Black tick: a random detector (AUPRC equals the anomaly ratio; ROC-AUC 0.5). '
                'HLSAD sits below the random level on every machine.</div>', unsafe_allow_html=True)

    st.markdown("### Best detector per machine")
    win = ""
    for i, m in enumerate(D.MACHINES):
        best = max(D.MODELS, key=lambda k: table[k][0][i])
        win += (f'<div class="win"><div class="m">{m}</div><div class="n" style="color:{D.COLORS[best]}">{best}</div>'
                f'<div class="x">{metric} {table[best][0][i]:.3f}</div></div>')
    st.markdown(f'<div class="winners">{win}</div>', unsafe_allow_html=True)

    st.markdown("### How far above random")
    lift = pd.DataFrame({m: [D.AUPRC[m][0][i] / D.ANOMALY_RATIO[mc] for i, mc in enumerate(D.MACHINES)] for m in D.MODELS},
                        index=D.MACHINES).T
    fig = go.Figure(go.Heatmap(
        z=lift.values, x=[f"{m}<br>(random {D.ANOMALY_RATIO[m]:.3f})" for m in D.MACHINES], y=lift.index,
        text=[[f"{v:.1f}×" for v in row] for row in lift.values], texttemplate="%{text}",
        colorscale=[[0, "#F3F5F9"], [0.5, "#B9C4F2"], [1, "#2F3A9F"]], showscale=False,
        hovertemplate="%{y}, %{x}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", gridcolor="white")
    show_plot(style(fig, 380, legend=False))
    st.markdown('<div class="note">AUPRC divided by the anomaly ratio. Lift looks largest on M3-1 only because anomalies '
                'there are rarest (1.07%). Every model except HLSAD is at least 2.4× random on every machine.</div>',
                unsafe_allow_html=True)

    callout("What to take from it", [
        "GDN is strongest where anomalies are frequent (M1-1: 0.746) but is also the least stable across seeds.",
        "Isolation Forest wins M1-2 and M2-1 with a 0.4 s fit. PCA wins M3-1 (0.679, more than twice Branch A and Fusion) in 0.04 s. A 130-200 s topological pipeline has to justify itself against these.",
        "Fusion is a genuine complement: its AUPRC is at or above the better branch on every machine. The exception for ROC-AUC is M3-1, where Branch B alone is higher (0.954 vs 0.925).",
        "HLSAD's inverted ranking (ROC-AUC 0.28-0.43) points to an orientation or implementation bug. Re-check before quoting it.",
    ])

    with st.expander("Seed stability"):
        show_df(D.SEED_STD)
        st.markdown('<div class="note">Mean over machines of the population std over three seeds. GDN is about 4× less '
                    'stable than Branch A in detection and about 2× less stable in localization.</div>', unsafe_allow_html=True)

    with st.expander("Why F1 is not used for ranking"):
        st.markdown('<div class="note">The alarm threshold is the 99th percentile of validation scores. If validation and '
                    'test behaved alike, about 1% of test steps would be flagged. Instead the share flagged ranges from '
                    '0.5% to 68%, so the rule does not transfer. Point-adjusted F1 rewards trigger-happy detectors '
                    '(GDN flags 49% of M1-1 test steps and still gets PA recall 1.0).</div>', unsafe_allow_html=True)
        alert = pd.DataFrame(D.ALERT, index=D.MACHINES).T
        fig = go.Figure(go.Heatmap(
            z=alert.values, x=[f"{m} (true {D.ANOMALY_RATIO[m] * 100:.1f}%)" for m in D.MACHINES], y=alert.index,
            text=[[f"{v:.1f}%" for v in row] for row in alert.values], texttemplate="%{text}",
            colorscale=[[0, "#FBF3E4"], [0.3, "#F2B880"], [1, "#9E2A1E"]], showscale=False))
        fig.update_yaxes(autorange="reversed")
        show_plot(style(fig, 360, legend=False))
        show_df(D.THRESHOLD)


def page_localization():
    page_head("Localization: Branch A is the clear winner",
              "Inside each graded event the model ranks sensors. Hit@100% is the share of the top n ranks (n = number of "
              "truly affected sensors) that are actually affected.")
    metric = st.radio("Metric", ["Hit@100%", "Hit@150%"], horizontal=True)
    table = D.HIT100 if metric == "Hit@100%" else D.HIT150
    ref = {**D.CHANCE_HIT100, "Mean": 0.258} if metric == "Hit@100%" else None
    fig = grouped_bars(table, metric, D.LOC_MODELS, ref)
    fig.update_yaxes(range=[0, 1.05])
    show_plot(fig)
    st.markdown('<div class="note">Black tick: expected Hit@100% for a random sensor ranking. Isolation Forest and HLSAD '
                'produce no per-sensor scores and are absent. On M3-1 Branch A reaches Hit@150% of exactly 1.000 in all '
                'three seeds. Branch B localizes barely above chance on M3-1 (0.372 vs 0.308).</div>', unsafe_allow_html=True)

    st.markdown("### Is the gap real? Paired comparison over events")
    subset = st.radio("Events", ["All events", "No machine-wide"], horizontal=True)
    cmp_ = D.COMPARISONS[D.COMPARISONS.Subset == subset].copy()
    cmp_["label"] = cmp_.apply(lambda r: f"{r.Model} vs {r.Versus}   ({r.Better} / {r.Equal} / {r.Worse})", axis=1)
    fig = go.Figure()
    for _, r in cmp_.iterrows():
        sig = r["CI low"] > 0
        fig.add_trace(go.Scatter(
            x=[r["Mean diff"]], y=[r.label], mode="markers",
            marker=dict(size=10, color=D.COLORS["Branch A"] if sig else D.MUTED),
            error_x=dict(type="data", symmetric=False, array=[r["CI high"] - r["Mean diff"]],
                         arrayminus=[r["Mean diff"] - r["CI low"]], color=D.COLORS["Branch A"] if sig else D.MUTED, thickness=2),
            hovertemplate=f"{r.label}<br>mean diff {r['Mean diff']:+.3f}<br>95% CI [{r['CI low']:+.3f}, {r['CI high']:+.3f}]"
                          f"<br>Wilcoxon p = {r['Wilcoxon p']:.4f}<extra></extra>", showlegend=False))
    fig.add_vline(x=0, line_dash="dash", line_color=D.INK)
    fig.update_yaxes(autorange="reversed", gridcolor="white")
    fig.update_xaxes(title="Mean per-event difference in Hit@100% (95% bootstrap CI)", showgrid=True, gridcolor="#E8EBF0")
    show_plot(style(fig, 330, legend=False))
    st.markdown('<div class="note">Labels show better / equal / worse event counts. Coloured intervals exclude zero. '
                'These tests were chosen after the main results, are not corrected for ten simultaneous comparisons, and '
                'treat events as independent although they are nested in four machines. Read them as indicative. '
                'GDN vs PCA is not significant (p = 0.0575): the neural baseline is not clearly better than PCA at localization.</div>',
                unsafe_allow_html=True)
    show_df(cmp_.drop(columns="label"), column_config={
        "Wilcoxon p": st.column_config.NumberColumn(format="%.4f"),
        "Mean diff": st.column_config.NumberColumn(format="%+.3f"),
        "CI low": st.column_config.NumberColumn(format="%+.3f"),
        "CI high": st.column_config.NumberColumn(format="%+.3f")})

    st.markdown("### Event explorer")
    c1, c2, c3 = st.columns(3)
    with c1:
        mach = st.multiselect("Machines", D.MACHINES, default=D.MACHINES)
    with c2:
        ym = st.selectbox("Model on the y axis", D.LOC_MODELS, index=2)
    with c3:
        xm = st.selectbox("Compare against (x axis)", [m for m in D.LOC_MODELS if m != ym], index=1)
    incl_mw = st.checkbox("Include the three machine-wide events", value=True)
    ev = D.EVENTS[D.EVENTS.Machine.isin(mach)]
    if not incl_mw:
        ev = ev[ev.MW == 0]
    if ev.empty:
        st.info("No events selected.")
        return
    diff = (ev[ym] - ev[xm]).round(3)
    better, worse, equal = int((diff > 0.0005).sum()), int((diff < -0.0005).sum()), int((diff.abs() <= 0.0005).sum())
    st.markdown(f'<div class="note"><b>{ym}</b> beats <b>{xm}</b> on {better} of {len(ev)} events, ties on {equal}, '
                f'loses on {worse}. Mean difference {diff.mean():+.3f}. (Computed from the three-decimal values in the '
                f'report, so a tie can differ slightly from the archive\'s own count.)</div>', unsafe_allow_html=True)
    mcol = {"M1-1": "#4C51BF", "M1-2": "#D9A441", "M2-1": "#2A9D8F", "M3-1": "#E0527A"}
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=D.MUTED), showlegend=False,
                             hoverinfo="skip"))
    for m in mach:
        d = ev[ev.Machine == m]
        fig.add_trace(go.Scatter(
            x=d[xm], y=d[ym], mode="markers", name=m, text=d.Label,
            marker=dict(color=mcol[m], size=np.clip(d.Affected * 1.1 + 8, 9, 34), opacity=.8, line=dict(width=1, color="white")),
            hovertemplate="%{text}<br>" + f"{xm} %{{x:.3f}}<br>{ym} %{{y:.3f}}<extra></extra>"))
    fig.update_xaxes(title=f"{xm} Hit@100%", range=[-0.04, 1.04], showgrid=True, gridcolor="#E8EBF0")
    fig.update_yaxes(title=f"{ym} Hit@100%", range=[-0.04, 1.04])
    fig.update_layout(height=480)
    show_plot(style(fig, 480))
    st.markdown('<div class="note">Above the dashed diagonal favours the y-axis model. Marker size grows with the number of '
                'affected sensors.</div>', unsafe_allow_html=True)

    st.markdown("### Every event at a glance")
    cols = ["Chance"] + D.LOC_MODELS
    fig = go.Figure(go.Heatmap(
        z=ev[cols].values, x=["Chance"] + D.LOC_MODELS, y=ev.Label + "  (d=" + ev.Affected.astype(str) + ")",
        text=[[f"{v:.2f}" for v in row] for row in ev[cols].values], texttemplate="%{text}",
        colorscale=[[0, "#F7F8FB"], [0.5, "#B9C4F2"], [1, "#2F3A9F"]], zmin=0, zmax=1, showscale=False,
        hovertemplate="%{y}<br>%{x}: %{z:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", gridcolor="white")
    fig.update_xaxes(side="top")
    show_plot(style(fig, max(320, 22 * len(ev) + 80), legend=False))

    with st.expander("Where Branch A loses, and the effect of removing machine-wide events"):
        lose = D.EVENTS[D.EVENTS["Branch A"] < D.EVENTS["GDN"]].copy()
        lose["GDN minus A"] = (lose.GDN - lose["Branch A"]).round(3)
        show_df(lose[["Label", "Affected", "Steps", "PCA", "GDN", "Branch A", "Branch B", "Fusion A+B", "GDN minus A"]]
                .sort_values("GDN minus A", ascending=False))
        st.markdown('<div class="note">Branch A misses M2-1 events 0, 8, 9 and 11 completely (mean zero hits). M2-1 events 0 '
                    'and 9 are missed by Branch A, Fusion and GDN alike; they are short (22 and 16 steps). M2-1, the hardest '
                    'machine, owns 13 of the 35 events.</div>', unsafe_allow_html=True)
        show_df(D.MW_EFFECT)
        st.markdown('<div class="note">Removing machine-wide events lowers every Hit@100% by 0.02-0.05 but the model order '
                    'does not change.</div>', unsafe_allow_html=True)
        show_df(D.TOPK)


def page_topology():
    page_head("Topology tests: the central claim failed",
              "Two ablations tried to break the claim. E6 switches off the triangle pathway of Branch B. E7 replaces the "
              "real sensor pairs with random pairs of the same degree sequence. If higher-order topology drives "
              "performance, the real complex should win.")
    st.markdown("### Pre-declared criteria F1 to F4")
    head = "<tr><th>Criterion</th><th>Comparison</th>" + "".join(f"<th>{m}</th>" for m in D.MACHINES) + "<th>Verdict</th></tr>"
    body = ""
    for cid, text, vals, ok, verdict in D.CRITERIA:
        cells = "".join(
            f'<td class="{"pass" if o else "fail"}">{"✓" if o else "✗"} {a:.3f} vs {b:.3f}</td>' for (a, b), o in zip(vals, ok))
        n = sum(ok)
        pill = "ok" if verdict == "HOLDS" else "no"
        body += (f'<tr><td><b>{cid}</b></td><td>{text}</td>{cells}'
                 f'<td><span class="pill {pill}">{verdict.lower()}</span> {n} of 4</td></tr>')
    st.markdown(f'<table class="crit">{head}{body}</table>', unsafe_allow_html=True)
    st.markdown('<div class="note">A criterion holds if it is satisfied on at least three of four machines. F2 uses a small '
                'tolerance whose value lives in criteria.py, which is not in the archive. The archive\'s own wording is '
                'careful: triangles are "not shown to matter", which is weaker than "do not matter".</div>', unsafe_allow_html=True)

    st.markdown("### Real complex, no triangles, random pairs")
    metric = st.selectbox("Metric", list(D.ABLATION.keys()), index=4)
    vals = np.array(D.ABLATION[metric])
    fig = go.Figure()
    for j, v in enumerate(D.VARIANTS):
        fig.add_trace(go.Bar(name=v, x=D.MACHINES, y=vals[:, j], marker_color=D.VARIANT_COLORS[v],
                             hovertemplate=f"{v}<br>%{{x}}: %{{y}}<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_yaxes(title=metric)
    show_plot(style(fig, 400))

    reconstruct = metric.startswith("Branch B validation") or metric.startswith("Branch B gain")
    if reconstruct:
        callout("Topology does help Branch B forecast its own edge features",
                text="The real complex gives the lowest validation error on all four machines: removing triangles raises it by "
                     "43-83% and random pairs by 26-77%. The comparison is directional, not exact, because each graph has its own "
                     "baseline and edge set.", kind="good")
    else:
        callout("But that benefit does not reach the anomaly scores",
                text="Fused AUPRC with random pairs is within 0.032 of the real complex on every machine and higher on three of "
                     "four. Without triangles it is higher on all four. Branch B alone with random pairs beats the real "
                     "complex on AUPRC on three machines.", kind="bad")

    callout("Three explanations that fit the evidence (the data cannot decide between them)", [
        "Forecasting the pairwise features of a correlated pair is easier than for a random pair. That lowers error without making deviations more diagnostic.",
        "Anomalies in these four machines are visible at the level of single sensors, which Branch A already captures. Little is left for higher-order structure to add.",
        "Four machines and 35 events give little power to detect a small effect.",
    ])
    with st.expander("The twelve random-pair graphs"):
        show_df(D.RANDOM_GRAPHS)
        st.markdown('<div class="note">Rewiring keeps edge count and, judging by the one checkpoint inspected, the degree '
                    'sequence. It destroys 71-84% of the real pairs and removes about two thirds of the triangles (mean 16.2 '
                    'against 46.8). The control is strong: the real structure is largely gone, yet performance is unchanged.</div>',
                    unsafe_allow_html=True)


def page_robustness():
    page_head("Robustness: the topological branch is the weak spot",
              "Seed-0 models were re-scored on degraded test data with no retraining. Noise is added to every channel "
              "(the unit of the level is not recorded). Dead sensors are zeroed out, and the same sensors are used for all models.")
    c1, c2 = st.columns([1, 3])
    with c1:
        metric = st.radio("Metric", ["AUPRC", "Hit@100%"], horizontal=True)
    with c2:
        models = st.multiselect("Models", list(D.COLORS)[4:] + ["GDN", "PCA"], default=["Branch A", "Branch B", "Fusion A+B", "GDN", "PCA"])
    ret = retention(metric)
    fig = go.Figure()
    for m in models:
        fig.add_trace(go.Scatter(
            x=[D.CONDITION_LABELS[c] for c in D.CONDITIONS], y=[ret[m][c] for c in D.CONDITIONS], mode="lines+markers", name=m,
            line=dict(color=D.COLORS[m], width=3), marker=dict(size=8),
            hovertemplate=f"{m}<br>%{{x}}: %{{y:.0f}}% of clean<extra></extra>"))
    fig.add_hline(y=100, line_color=D.INK, line_width=1)
    fig.update_yaxes(title=f"% of clean {metric} kept", range=[0, 125])
    show_plot(style(fig, 420))
    st.markdown('<div class="note">Mean over four machines, as a share of the clean mean. Values above 100% mean the degraded '
                'run scored higher than the clean one; with one seed and four machines, differences of a few percent are noise.</div>',
                unsafe_allow_html=True)

    callout("Fusion inherits Branch B's fragility", [
        "At noise 0.25 Branch B keeps 18% of its AUPRC and 52% of its Hit@100%. Fusion keeps 26% and 69%.",
        "Under noise the fused localization (0.478 at 0.25) falls well below Branch A alone (0.672), because the fusion apparently trusts the now-bad Branch B scores.",
        "A likely mechanism, not tested in the archive: independent noise attenuates pairwise relations far more than it perturbs a single sensor's level.",
        "Deployment on noisy telemetry would be unsafe without noise-aware training or gating of Branch B.",
    ], kind="bad")

    st.markdown("### Per machine")
    cond = st.selectbox("Condition", D.CONDITIONS[1:], format_func=lambda c: D.CONDITION_LABELS[c])
    order = ["Branch A", "Branch B", "Fusion A+B", "GDN", "PCA"]
    z = []
    for m in order:
        row = []
        for mc in D.MACHINES:
            d = D.ROBUST[(D.ROBUST.Model == m) & (D.ROBUST.Machine == mc)].set_index("Condition")[metric]
            row.append(100 * d[cond] / d["clean"])
        z.append(row)
    fig = go.Figure(go.Heatmap(
        z=z, x=D.MACHINES, y=order, zmin=0, zmax=120,
        text=[[f"{v:.0f}%" for v in r] for r in z], texttemplate="%{text}",
        colorscale=[[0, "#B3402E"], [0.45, "#F5E6A8"], [0.85, "#7DBE8F"], [1, "#2E7D5B"]], showscale=False))
    fig.update_yaxes(autorange="reversed")
    show_plot(style(fig, 300, legend=False))
    st.markdown('<div class="note">Machine-level exceptions are visible here, for example Branch B on M3-1 keeps just 10% '
                'of its AUPRC with only 10% of sensors dead.</div>', unsafe_allow_html=True)

    with st.expander("Raw values (seed 0)"):
        wide = D.ROBUST.pivot_table(index=["Model", "Machine"], columns="Condition", values=metric)[D.CONDITIONS].reset_index()
        show_df(wide)


def page_complexes():
    page_head("Sensor complexes: why k = 3",
              "Sensors are vertices, strongly correlated pairs are edges, and three mutually connected sensors form a "
              "triangle. Each complex is built from the fit split only. The chosen rule: highest mean edge stability above "
              "chance, no isolated sensors, at least 50% of edges in a triangle.")
    floor = st.radio("Correlation floor (min |r|)", ["none", "0.1", "0.2"], horizontal=True)
    d = D.KSEL[D.KSEL.floor == floor]
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Edge stability above chance", "Edges", "Triangles"))
    mcol = {"M1-1": "#4C51BF", "M1-2": "#D9A441", "M2-1": "#2A9D8F", "M3-1": "#E0527A"}
    for i, col in enumerate(["es_above", "edges", "tri"], start=1):
        for m in D.MACHINES:
            s = d[d.machine == m]
            fig.add_trace(go.Scatter(x=s.k, y=s[col], mode="lines+markers", name=m, line=dict(color=mcol[m]),
                                     showlegend=(i == 1), legendgroup=m), row=1, col=i)
        fig.add_vline(x=3, line_dash="dash", line_color=D.MUTED, row=1, col=i)
    fig.update_xaxes(title="k (neighbours per sensor)", dtick=1)
    show_plot(style(fig, 360))
    st.markdown('<div class="note">Dashed line: the selected k = 3. Stability above chance falls as k grows while edges and '
                'triangles grow quickly. A first version of the rule used raw stability, which is biased toward dense graphs '
                'and would have picked k = 8. The authors rejected it and kept the rejected alternative on record.</div>',
                unsafe_allow_html=True)

    st.markdown("### Re-applying the rule to all 18 settings")
    kt = k_table()
    show_df(kt, column_config={"Mean edge stability above chance": st.column_config.NumberColumn(format="%.3f"),
                               "Min share of edges in a triangle": st.column_config.NumberColumn(format="%.3f")})
    st.markdown('<div class="note">Among admissible settings the highest stability is at no floor, k = 3 (0.408), which '
                'reproduces the recorded choice. Floors of 0.1 or 0.2 raise stability but isolate sensors on M1-2 and M2-1, '
                'which the rule forbids.</div>', unsafe_allow_html=True)

    st.markdown("### The chosen complexes (k = 3, no floor)")
    ch = D.KSEL[(D.KSEL.k == 3) & (D.KSEL.floor == "none")][
        ["machine", "edges", "tri", "eit", "comp", "iso", "es_raw", "es_chance", "es_above", "ts_raw", "ts_chance", "ts_above"]].copy()
    ch.insert(1, "sensors", [30, 33, 33, 30])
    ch.columns = ["Machine", "Sensors", "Edges", "Triangles", "Edges in a triangle", "Components", "Isolated",
                  "Edge stability (raw)", "Edge chance", "Edge above chance", "Triangle stability (raw)", "Triangle chance", "Triangle above chance"]
    show_df(ch)
    st.markdown('<div class="note">Every complex is connected, has no isolated sensor and 86-96% of its edges inside a triangle. '
                'Edge stability is 0.40-0.61 against a chance level of 0.07-0.09, so the structure is far more reproducible than '
                'random. Branch A uses only the edges (a self-loop-augmented, symmetrically normalised adjacency); triangles '
                'play no role there. Branch B uses both edge-sharing and triangle-sharing Hodge Laplacians.</div>', unsafe_allow_html=True)


def page_training():
    page_head("Training behaviour and cost",
              "The networks are small (3,000 to 10,000 parameters) and the whole archive took about 2.6 hours of logged "
              "fitting, so it is cheap to regenerate. The question is whether the extra seconds buy anything.")
    ycol = st.radio("Quality axis", ["Detection AUPRC", "Localization Hit@100%"], horizontal=True)
    rows = []
    for _, r in D.COST.iterrows():
        if ycol == "Detection AUPRC":
            y = mean4(D.AUPRC[r.Model][0])
        else:
            if r.Model not in D.HIT100:
                continue
            y = mean4(D.HIT100[r.Model][0])
        rows.append((r.Model, r["Fit time (s)"], y))
    pts = pd.DataFrame(rows, columns=["Model", "x", "y"])
    fig = go.Figure()
    for _, r in pts.iterrows():
        fig.add_trace(go.Scatter(x=[r.x], y=[r.y], mode="markers+text", text=[r.Model], textposition="top center",
                                 marker=dict(size=16, color=D.COLORS[r.Model], line=dict(width=1, color="white")),
                                 showlegend=False, hovertemplate=f"{r.Model}<br>fit {r.x:g} s<br>{ycol} {r.y:.3f}<extra></extra>"))
    fig.update_xaxes(type="log", title="Mean fit time per run (seconds, log scale)", showgrid=True, gridcolor="#E8EBF0")
    fig.update_yaxes(title=ycol)
    show_plot(style(fig, 440, legend=False))
    st.markdown('<div class="note">Fusion A+B has no training of its own; its time is the sum of both branches (131 + 195 s). '
                'PCA and Isolation Forest sit top-left for detection: faster by three to four orders of magnitude and at '
                'least as accurate.</div>', unsafe_allow_html=True)
    show_df(D.COST)

    st.markdown("### Training summaries")
    sel = st.multiselect("Models", ["Branch A", "Branch B", "GDN"], default=["Branch A", "Branch B", "GDN"])
    show_df(D.TRAINING[D.TRAINING.Model.isin(sel)])
    st.markdown('<div class="note">Caps: Branch A 20 epochs, Branch B 60, GDN 30. Early-stopping patience visible in the '
                'histories: 3, 4 and 15 epochs respectively.</div>', unsafe_allow_html=True)
    callout("Things the curves say", [
        "Branch A probably under-trained on three machines: it reaches the 20-epoch cap on M1-1 and M1-2, and the validation curve is still falling. Its detection AUPRC may improve with more epochs.",
        "Branch A on M3-1 did not learn to forecast: validation gain is −4.0% against the naive reference. Yet it has the best M3-1 localization of any model. Forecast quality and localization quality are decoupled there, so read M3-1 with care.",
        "Branch B trains smoothly but hits its 60-epoch cap in 9 of 12 runs, so it is not converged either.",
        "GDN has the noisiest training (best epochs as early as 1-4 on M3-1), which matches its large seed variance.",
    ])


def page_assessment():
    page_head("Critical assessment",
              "What the archive establishes, where it is weak, and what to do next. Everything here is derived from the "
              "evidence in the archive, nothing beyond it.")
    callout("What the archive establishes", D.ESTABLISHES, kind="good")
    st.markdown("### Weaknesses and risks")
    show_df(D.WEAKNESSES, column_config={
        "Issue": st.column_config.TextColumn(width="medium"),
        "Evidence in the archive": st.column_config.TextColumn(width="large"),
        "Consequence": st.column_config.TextColumn(width="large")})
    st.markdown("### Suggested next steps")
    for s in D.NEXT_STEPS:
        st.markdown(f"- {s}")
    callout("What this report could not verify", [
        "Labels, raw SMD data and source code are not in the archive, so no metric was recomputed from score arrays.",
        "Model internals are inferred from checkpoint shapes and CSV columns. The Branch B edge features, the fusion formula, the HLSAD method and the noise unit are undocumented.",
        "Bootstrap CIs and Wilcoxon p-values in the event comparisons were quoted from comparisons.csv, not recomputed.",
    ])


PAGES = {
    "Overview": page_overview,
    "Detection": page_detection,
    "Localization": page_localization,
    "Topology tests": page_topology,
    "Robustness": page_robustness,
    "Sensor complexes": page_complexes,
    "Training and cost": page_training,
    "Assessment": page_assessment,
}

with st.sidebar:
    st.markdown('<div class="side-title">Topological deep learning for anomaly detection</div>'
                '<div class="side-meta">Results of the SMD study: 4 machines, 7 detectors, 3 seeds.<br>'
                'Report dated 13 December 2026.</div>', unsafe_allow_html=True)
    choice = st.radio("Section", list(PAGES), label_visibility="collapsed")
    st.markdown('<div class="side-meta" style="margin-top:1.4rem">Numbers are transcribed from the results report. '
                'AUPRC, ROC-AUC and Hit@k are the primary evidence; threshold F1 is shown only to explain why it is not used.</div>',
                unsafe_allow_html=True)

PAGES[choice]()
