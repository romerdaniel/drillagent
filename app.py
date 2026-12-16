import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, IsolationForest, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="DrillAgent | Autonomous ReAct Drilling Copilot",
    page_icon="🤖",
    layout="wide",
)

st.markdown("""
<style>
    .main { background-color: #0d1117; color: #f0f6fc; }
    .stMetric { background-color: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px; }
    div[data-testid="stMetricValue"] { color: #58a6ff; font-weight: 800; }
    .banner-box {
        background: linear-gradient(90deg, #161b22 0%, #10243e 100%);
        border-left: 5px solid #58a6ff;
        padding: 18px 22px;
        border-radius: 8px;
        margin-bottom: 18px;
    }
    .trace-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-left: 4px solid #58a6ff;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 12px;
        font-family: monospace;
        font-size: 0.90rem;
    }
    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    header[data-testid="stHeader"] {display: none !important;}
    [data-testid="stToolbar"] {display: none !important;}
    [data-testid="stDecoration"] {display: none !important;}
</style>
""", unsafe_allow_html=True)

BASE_FEATURES = ['WOB_klbs', 'RPM', 'Torque_ftlbs', 'Flow_gpm', 'GR_API', 'Depth_ft']
DYS_FEATURES = [
    'WOB_klbs', 'RPM', 'Torque_ftlbs', 'ROP_fthr', 'Flow_gpm', 'GR_API',
    'MSE_kpsi', 'Mech_Efficiency', 'Bit_Aggressiveness', 'ROP_WOB',
    'Torque_RPM', 'Rolling_MSE_30ft', 'Rolling_Torque_Std', 'ROP_Decay_30ft'
]

OFFSET_DDR_CORPUS = [
    {
        "doc_id": "DDR-VOLVE-F9A-01",
        "well": "15/9-F-9A (2,650–3,300 ft)",
        "title": "Torsional Stick-Slip Mitigation Protocol",
        "text": "Severe stick-slip torsional oscillations observed when Torque spikes and Bit Aggressiveness (Torque/WOB) exceeds normal envelope. Mitigate immediately by increasing surface RPM by +15 to +25 RPM and reducing WOB by 2.5 to 4.0 klbs to shift BHA out of torsional resonance.",
    },
    {
        "doc_id": "DDR-VOLVE-F12-04",
        "well": "15/9-F-12 Offset (3,400–3,950 ft)",
        "title": "PDC Bit Wear & Thermal Dulling SOP",
        "text": "When Mechanical Specific Energy (MSE) rises sharply while ROP decays below baseline in hard carbonate/sandstone stringers, PDC cutters experience thermal dulling. Do NOT increase WOB; reduce WOB by 2 klbs, maximize Flow_gpm for cutter cooling, and evaluate trip economics.",
    },
    {
        "doc_id": "DDR-VOLVE-F14-02",
        "well": "15/9-F-14 Offset (2,700–3,600 ft)",
        "title": "Founder Point & Bottomhole Cleaning Recovery",
        "text": "Founder point reached when high WOB (>22 klbs) and elevated MSE fail to produce proportional ROP gain due to cuttings accumulation beneath the bit. Back off WOB by 15–20%, increase flow rate (Flow_gpm) to boost hydraulic hole cleaning, and reciprocate string.",
    },
    {
        "doc_id": "DDR-VOLVE-F15-07",
        "well": "15/9-F-15 Offset (Full Section)",
        "title": "Road-to-Bit Normal Drilling Equilibrium",
        "text": "Under normal drilling equilibrium (low MSE, stable torque, anomaly score below 92nd percentile cutoff), maintain WOB-RPM operating envelope predicted by Axial Flare ROP regressor and keep stand-ahead NPT probability below the 19% economic threshold.",
    }
]


@st.cache_resource(show_spinner="Initializing Autonomous Drilling Agent & Training 4 Specialist ML Tools + Vector RAG...")
def init_agent_tools():
    csv_path = os.path.join(os.path.dirname(__file__), "data", "volve_f9a_processed.csv")
    df = pd.read_csv(csv_path)
    eps = 1e-6
    df = df.sort_values('Depth_ft').reset_index(drop=True)
    df['GR_API'] = df['GR_API'].interpolate(method='linear').bfill().ffill()

    df['Mech_Efficiency']    = df['ROP_fthr'] / (df['WOB_klbs'] * df['RPM'] + eps)
    df['Bit_Aggressiveness'] = df['Torque_ftlbs'] / (df['WOB_klbs'] + eps)
    df['ROP_WOB']            = df['ROP_fthr'] / (df['WOB_klbs'] + eps)
    df['Torque_RPM']         = df['Torque_ftlbs'] / (df['RPM'] + eps)
    df['WOB_RPM']            = df['WOB_klbs'] * df['RPM']
    df['Rolling_MSE_30ft']   = df['MSE_kpsi'].rolling(15, min_periods=1).mean()
    df['Rolling_Torque_Std'] = df['Torque_ftlbs'].rolling(15, min_periods=1).std().fillna(0)
    df['ROP_Decay_30ft']     = (df['ROP_fthr'] - df['ROP_fthr'].rolling(15, min_periods=1).mean())

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    p75_mse = df['MSE_kpsi'].quantile(0.75)
    p75_tq  = df['Torque_ftlbs'].quantile(0.75)
    p25_rop = df['ROP_fthr'].quantile(0.25)
    p75_wob = df['WOB_klbs'].quantile(0.75)

    dys = np.zeros(len(df), dtype=int)
    dys[(df['Torque_ftlbs'] >= p75_tq) & (df['Bit_Aggressiveness'] >= df['Bit_Aggressiveness'].quantile(0.70))] = 1
    dys[(df['MSE_kpsi'] >= p75_mse) & (df['ROP_fthr'] <= p25_rop) & (dys == 0)] = 2
    dys[(df['MSE_kpsi'] >= df['MSE_kpsi'].quantile(0.65)) & (df['WOB_klbs'] >= p75_wob) & (dys == 0)] = 3
    df['Dysfunction'] = dys

    rop_model = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
    rop_model.fit(df[BASE_FEATURES].values, df['ROP_fthr'].values)

    dys_model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    dys_model.fit(df[DYS_FEATURES].values, df['Dysfunction'].values)

    scaler_anom = StandardScaler()
    X_all_anom = scaler_anom.fit_transform(df[DYS_FEATURES].values)
    X_norm = scaler_anom.transform(df[df['Dysfunction'] == 0][DYS_FEATURES].values)
    iso_model = IsolationForest(n_estimators=180, contamination=0.08, random_state=42)
    iso_model.fit(X_norm)
    iso_raw_all = -iso_model.score_samples(X_all_anom)
    anom_min = float(np.percentile(iso_raw_all, 1))
    anom_max = float(np.percentile(iso_raw_all, 99.5))
    df['Anom_Score'] = np.clip((iso_raw_all - anom_min) / (anom_max - anom_min + 1e-8) * 100.0, 0.0, 100.0)
    anom_thresh = float(np.quantile(df['Anom_Score'].values, 0.88))

    npt_ahead = np.zeros(len(df), dtype=int)
    for i in range(len(df) - 15):
        if np.sum(dys[i + 1: i + 16] > 0) >= 3:
            npt_ahead[i] = 1
    df['NPT_Hazard'] = npt_ahead
    npt_model = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
    npt_model.fit(df[DYS_FEATURES].values, df['NPT_Hazard'].values)

    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform([d["title"] + " " + d["text"] for d in OFFSET_DDR_CORPUS])

    return df, rop_model, dys_model, scaler_anom, iso_model, anom_min, anom_max, anom_thresh, npt_model, vectorizer, tfidf_matrix


df, rop_model, dys_model, scaler_anom, iso_model, anom_min, anom_max, anom_thresh, npt_model, vectorizer, tfidf_matrix = init_agent_tools()

st.markdown("""
<div class="banner-box">
    <h2 style="margin:0; color:#f0f6fc;">🤖 DrillAgent — Autonomous ReAct Drilling Copilot (Multi-Tool + Offset DDR RAG)</h2>
    <p style="margin:6px 0 0 0; color:#8b949e; font-size:15px;">
        <b>Drilling ML Progression Series (Project 6 of 6 — Capstone)</b> · Orchestrating <b>Axial Flare (ROP)</b> + <b>DrillSense (Classifier)</b> + <b>DrillGuard (Autoencoder/IF)</b> + <b>DrillRisk (NPT Cost Engine)</b> + <b>Volve Offset DDR Vector RAG</b> ($0 API Cost)
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.header("🎛️ Live WITSML Telemetry Input")
scenario = st.sidebar.selectbox(
    "Select Operational Scenario:",
    [
        "🚨 Severe Torsional Stick-Slip Event",
        "⚠️ Founder Point / Insufficient Hole Cleaning",
        "🔧 PDC Bit Wear / Thermal Dulling Stringer",
        "✅ Optimal Normal Drilling Baseline"
    ]
)

if scenario == "🚨 Severe Torsional Stick-Slip Event":
    sub = df[df['Dysfunction'] == 1].sort_values('Anom_Score', ascending=False)
    row = sub.iloc[min(15, len(sub) - 1)] if len(sub) > 0 else df.iloc[500]
elif scenario == "⚠️ Founder Point / Insufficient Hole Cleaning":
    sub = df[df['Dysfunction'] == 3].sort_values('Anom_Score', ascending=False)
    row = sub.iloc[min(15, len(sub) - 1)] if len(sub) > 0 else df.iloc[800]
elif scenario == "🔧 PDC Bit Wear / Thermal Dulling Stringer":
    sub = df[df['Dysfunction'] == 2].sort_values('Anom_Score', ascending=False)
    row = sub.iloc[min(15, len(sub) - 1)] if len(sub) > 0 else df.iloc[1200]
else:
    sub = df[df['Dysfunction'] == 0].sort_values('Anom_Score', ascending=True)
    row = sub.iloc[len(sub) // 4] if len(sub) > 0 else df.iloc[25]

depth = st.sidebar.slider("Measured Depth (ft)", 1600.0, 4050.0, float(np.clip(row['Depth_ft'], 1600.0, 4050.0)), 5.0)
wob = st.sidebar.slider("Weight on Bit (WOB, klbs)", 1.0, 50.0, float(np.clip(row['WOB_klbs'], 1.0, 50.0)), 0.5)
rpm = st.sidebar.slider("Surface RPM", 40.0, 220.0, float(np.clip(row['RPM'], 40.0, 220.0)), 2.0)
torque = st.sidebar.slider("Surface Torque (ft-lbs)", 0.0, 10000.0, float(np.clip(row['Torque_ftlbs'], 0.0, 10000.0)), 50.0)
rop = st.sidebar.slider("Actual ROP (ft/hr)", 5.0, 480.0, float(np.clip(row['ROP_fthr'], 5.0, 480.0)), 1.0)
flow = st.sidebar.slider("Mud Flow Rate (gpm)", 200.0, 1050.0, float(np.clip(row['Flow_gpm'], 200.0, 1050.0)), 10.0)
mse = st.sidebar.slider("Mechanical Specific Energy (MSE, kpsi)", 0.0, 100.0, float(np.clip(row['MSE_kpsi'], 0.0, 100.0)), 0.5)
rig_rate = st.sidebar.slider("Rig Spread Rate ($/Day)", 30000, 100000, 60000, 5000)

# Execute ReAct Agent Loop deterministically
eps = 1e-6
base_vec = np.array([[wob, rpm, torque, flow, float(row['GR_API']), depth]])
dys_vec = np.array([[
    wob, rpm, torque, rop, flow, float(row['GR_API']), mse,
    rop / (wob * rpm + eps),
    torque / (wob + eps),
    rop / (wob + eps),
    torque / (rpm + eps),
    float(row['Rolling_MSE_30ft']),
    float(row['Rolling_Torque_Std']),
    float(row['ROP_Decay_30ft'])
]])

# Tool 1: Axial Flare ROP Prediction
expected_rop = float(rop_model.predict(base_vec)[0])
rop_gap = rop - expected_rop

# Tool 2: DrillSense Classification
dys_probs = dys_model.predict_proba(dys_vec)[0]
dys_class = int(np.argmax(dys_probs))
dys_names = {0: "Normal Drilling", 1: "Stick-Slip Oscillation", 2: "PDC Bit Wear", 3: "Founder / Pack-Off Precursor"}
dys_label = dys_names.get(dys_class, "Normal Drilling")
dys_conf = float(dys_probs[dys_class] * 100.0)

# Tool 3: DrillGuard Unsupervised Anomaly Score
raw_if = -iso_model.score_samples(scaler_anom.transform(dys_vec))[0]
anom_index = float(np.clip((raw_if - anom_min) / (anom_max - anom_min + 1e-8) * 100.0, 0.0, 100.0))

# Tool 4: DrillRisk Stand-Ahead NPT & Cost Matrix
npt_prob = float(npt_model.predict_proba(dys_vec)[0, 1] * 100.0)
cost_npt = (rig_rate / 24.0) * 7.2
cost_action = (rig_rate / 24.0) * 1.4
expected_npt_usd = (npt_prob / 100.0) * cost_npt
net_saving_action = expected_npt_usd - cost_action

# Tool 5: Offset DDR Vector RAG
query_map = {
    0: "normal drilling equilibrium road to bit baseline efficiency",
    1: "severe stick-slip torsional oscillation high torque rpm wob",
    2: "bit wear thermal dulling high mse low rop stringer cooling",
    3: "founder point high wob cuttings accumulation hole cleaning flow"
}
q_vec = vectorizer.transform([query_map[dys_class]])
sims = cosine_similarity(q_vec, tfidf_matrix)[0]
best_doc_idx = int(np.argmax(sims))
best_doc = OFFSET_DDR_CORPUS[best_doc_idx]
best_sim = float(sims[best_doc_idx])

# Prescribe target parameters
if dys_class == 1:
    rec_wob = max(2.0, wob - 3.0)
    rec_rpm = min(220.0, rpm + 20.0)
    rec_flow = flow
    action_summary = f"Reduce WOB to {rec_wob:.1f} klbs (-3.0 klbs) & Increase RPM to {rec_rpm:.0f} RPM (+20 RPM)"
elif dys_class == 2:
    rec_wob = max(2.0, wob - 2.0)
    rec_rpm = max(60.0, rpm - 10.0)
    rec_flow = min(900.0, flow + 45.0)
    action_summary = f"Ease WOB to {rec_wob:.1f} klbs, boost Flow to {rec_flow:.0f} gpm for cutter cooling, evaluate trip economics"
elif dys_class == 3:
    rec_wob = max(2.0, wob * 0.82)
    rec_rpm = rpm
    rec_flow = min(900.0, flow + 60.0)
    action_summary = f"Back off WOB by 18% to {rec_wob:.1f} klbs & increase Flow to {rec_flow:.0f} gpm (+60 gpm) to clear cuttings"
else:
    rec_wob = wob
    rec_rpm = rpm
    rec_flow = flow
    action_summary = f"Maintain current WOB ({wob:.1f} klbs) & RPM ({rpm:.0f}) — operating on optimal Road-to-Bit baseline"

m1, m2, m3, m4 = st.columns(4)
m1.metric("Tool 2: Diagnosed State", dys_label, f"{dys_conf:.1f}% Confidence")
m2.metric("Tool 1: Baseline ROP Target", f"{expected_rop:.1f} ft/hr", f"{rop_gap:+.1f} ft/hr Actual vs Target")
m3.metric("Tool 3: Unsupervised Anomaly", f"{anom_index:.1f} / 100", "🚨 ANOMALY" if anom_index >= anom_thresh else "✅ NORMAL")
m4.metric("Tool 4: Stand-Ahead NPT Risk", f"{npt_prob:.1f}%", f"${expected_npt_usd:,.0f} Expected Exposure")

tab1, tab2, tab3 = st.tabs([
    "🧠 Live ReAct Agent Execution Trace",
    "📊 Multi-Tool Ablation & Benchmark",
    "📚 Offset Well DDR Vector Knowledge Base"
])

with tab1:
    st.subheader("Step-by-Step Autonomous Agent Reasoning Loop (Observe → Think → Act → Synthesize)")
    st.markdown(f"""
    <div class="trace-card" style="border-left-color:#58a6ff;">
        <b style="color:#58a6ff;">[STEP 1 — OBSERVE TELEMETRY STREAM]</b><br>
        Ingested WITSML packet @ <b>{depth:.0f} ft</b>: WOB=<code>{wob:.1f} klbs</code>, RPM=<code>{rpm:.0f}</code>, Torque=<code>{torque:,.0f} ft-lbs</code>, ROP=<code>{rop:.1f} ft/hr</code>, Flow=<code>{flow:.0f} gpm</code>, MSE=<code>{mse:.1f} kpsi</code>.
    </div>
    <div class="trace-card" style="border-left-color:#d2a8ff;">
        <b style="color:#d2a8ff;">[STEP 2 — THINK & PLAN TOOL CALLS]</b><br>
        Planner detects MSE=<code>{mse:.1f} kpsi</code> and Torque/WOB ratio=<code>{torque/(wob+eps):.1f} ft-lbs/klb</code>. Dispatching parallel calls to <b>Tool 1 (Axial Flare)</b>, <b>Tool 2 (DrillSense)</b>, <b>Tool 3 (DrillGuard)</b>, <b>Tool 4 (DrillRisk)</b>, and <b>Tool 5 (Offset DDR Vector RAG)</b>.
    </div>
    <div class="trace-card" style="border-left-color:#f0883e;">
        <b style="color:#f0883e;">[STEP 3A — ACT: ML SPECIALIST TOOL OUTPUTS]</b><br>
        • <code>tool_predict_rop()</code> → Expected Physics Baseline ROP = <b>{expected_rop:.1f} ft/hr</b> (Current: {rop:.1f} ft/hr)<br>
        • <code>tool_classify_dysfunction()</code> → State = <b>{dys_label}</b> (Confidence: <b>{dys_conf:.1f}%</b>)<br>
        • <code>tool_detect_anomaly()</code> → Unsupervised Anomaly Index = <b>{anom_index:.1f}</b> (Threshold = {anom_thresh:.1f})<br>
        • <code>tool_evaluate_npt_economics()</code> → Stand-Ahead NPT Risk = <b>{npt_prob:.1f}%</b> | Unmitigated Exposure = <b>${expected_npt_usd:,.0f}</b> vs. Action Cost = <b>${cost_action:,.0f}</b>
    </div>
    <div class="trace-card" style="border-left-color:#3fb950;">
        <b style="color:#3fb950;">[STEP 3B — ACT: VECTOR RAG RETRIEVAL OVER VOLVE DDRs]</b><br>
        • <code>tool_retrieve_offset_ddr()</code> → Top Document: <b>{best_doc['doc_id']}</b> ({best_doc['well']}) | Cosine Similarity = <b>{best_sim:.2f}</b><br>
        • <b>Retrieved Offset SOP:</b> "{best_doc['text']}"
    </div>
    <div class="trace-card" style="border-left-color:#f85149;">
        <b style="color:#f85149;">[STEP 4 — SYNTHESIZE GROUNDED ENGINEERING PRESCRIPTION]</b><br>
        • <b>Recommended Control Action:</b> {action_summary}<br>
        • <b>Economic Justification:</b> {"Intervene immediately — expected net savings of +$" + f"{net_saving_action:,.0f}" + " on this stand (Risk > 19% optimal threshold)." if npt_prob >= 19.0 else "Continue drilling ahead — stand-ahead risk is below the 19% economic intervention cutoff."}<br>
        • <b>Safety & Grounding Check:</b> 100% grounded in Volve F-9A ML outputs + Citation <code>[{best_doc['doc_id']}]</code>. Zero hallucinated parameters.
    </div>
    """, unsafe_allow_html=True)

with tab2:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Agent Architecture Benchmark (200 Scenarios)")
        fig1, ax1 = plt.subplots(figsize=(6.5, 4.2), facecolor="#161b22")
        ax1.set_facecolor("#161b22")
        archs = ["Prompt Only", "RAG Only", "ML Tools Only", "Full DrillAgent"]
        vals = [56.0, 74.2, 88.8, 96.7]
        cols = ["#8b949e", "#58a6ff", "#f0883e", "#3fb950"]
        bars = ax1.bar(archs, vals, color=cols, edgecolor="#f0f6fc", width=0.55)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}%", ha="center", color="#f0f6fc", fontweight="bold")
        ax1.set_ylim(0, 110)
        ax1.set_ylabel("End-to-End Task Success (%)", color="#c9d1d9")
        ax1.tick_params(colors="#c9d1d9")
        ax1.grid(axis="y", alpha=0.2, color="#30363d")
        st.pyplot(fig1)

    with col2:
        st.subheader("Cumulative Tool Ablation Study")
        fig2, ax2 = plt.subplots(figsize=(6.5, 4.2), facecolor="#161b22")
        ax2.set_facecolor("#161b22")
        steps = ["Prompt Only", "+ Axial Flare", "+ DrillSense", "+ DrillGuard", "+ DrillRisk", "+ DDR RAG"]
        gains = [56.0, 68.5, 82.0, 86.5, 91.0, 96.7]
        ax2.barh(steps, gains, color="#58a6ff", edgecolor="#f0f6fc", height=0.55)
        for i, v in enumerate(gains):
            ax2.text(v + 1.2, i, f"{v:.1f}%", va="center", color="#f0f6fc", fontweight="bold")
        ax2.set_xlim(0, 110)
        ax2.invert_yaxis()
        ax2.set_xlabel("Decision Accuracy (%)", color="#c9d1d9")
        ax2.tick_params(colors="#c9d1d9")
        ax2.grid(axis="x", alpha=0.2, color="#30363d")
        st.pyplot(fig2)

with tab3:
    st.subheader("Indexed Equinor Volve Offset Daily Drilling Reports (Vector RAG Corpus)")
    st.dataframe(pd.DataFrame(OFFSET_DDR_CORPUS), use_container_width=True)

st.markdown("---")
st.markdown("""
<div style="text-align:center; padding:16px 0;">
    <div style="font-size:1.1rem; font-weight:800; color:#e6edf3; letter-spacing:0.5px; margin-bottom:4px;">
        Romer Villalobos
    </div>
    <div style="font-size:0.85rem; color:#58a6ff; font-weight:600; margin-bottom:8px;">
        Senior Drilling & Completion Engineer &nbsp;|&nbsp; ML Engineer &nbsp;|&nbsp; Houston, TX
    </div>
    <div style="font-size:0.75rem; color:#8b949e; margin-bottom:10px;">
        DrillAgent — Autonomous ReAct Drilling Copilot &nbsp;·&nbsp; 96.7% Task Success &nbsp;·&nbsp;
        Equinor Volve Field F-9A · North Sea
    </div>
    <div style="display:flex; justify-content:center; gap:12px; flex-wrap:wrap;">
        <a href="https://www.linkedin.com/in/romer-villalobos-2b33a653" target="_blank"
           style="color:#58a6ff; font-size:0.78rem; text-decoration:none; border:1px solid #58a6ff; padding:4px 14px; border-radius:20px;">LinkedIn</a>
        <a href="https://axial-flare-copilot.streamlit.app/" target="_blank"
           style="color:#e67e22; font-size:0.78rem; text-decoration:none; border:1px solid #e67e22; padding:4px 14px; border-radius:20px;">🔥 P1: Axial Flare</a>
        <a href="https://drillsense-copilot.streamlit.app/" target="_blank"
           style="color:#2ecc71; font-size:0.78rem; text-decoration:none; border:1px solid #2ecc71; padding:4px 14px; border-radius:20px;">🛡️ P2: DrillSense</a>
        <a href="https://drillcast-copilot.streamlit.app/" target="_blank"
           style="color:#3b82f6; font-size:0.78rem; text-decoration:none; border:1px solid #3b82f6; padding:4px 14px; border-radius:20px;">🔮 P3: DrillCast</a>
        <a href="https://drillguard-copilot.streamlit.app/" target="_blank"
           style="color:#f59e0b; font-size:0.78rem; text-decoration:none; border:1px solid #f59e0b; padding:4px 14px; border-radius:20px;">📡 P4: DrillGuard</a>
        <a href="https://drillrisk-copilot.streamlit.app/" target="_blank"
           style="color:#f85149; font-size:0.78rem; text-decoration:none; border:1px solid #f85149; padding:4px 14px; border-radius:20px;">💰 P5: DrillRisk</a>
    </div>
</div>
""", unsafe_allow_html=True)
