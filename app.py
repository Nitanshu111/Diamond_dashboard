import streamlit as st
import joblib
import numpy as np
import pandas as pd
import warnings
import os
import plotly.graph_objects as go
import plotly.express as px

warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="💎 Diamond Price Predictor",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Background gradient */
.stApp { background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #0f0c29 100%); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a0533 0%, #12022b 100%);
    border-right: 1px solid rgba(160,120,255,0.2);
}
[data-testid="stSidebar"] * { color: #e0d4ff !important; }

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, rgba(160,120,255,0.15) 0%, rgba(80,60,200,0.1) 100%);
    border: 1px solid rgba(160,120,255,0.35);
    border-radius: 16px;
    padding: 22px 24px;
    text-align: center;
    transition: transform .2s;
}
.metric-card:hover { transform: translateY(-3px); }
.metric-card .label  { font-size: 13px; color: #b39ddb; text-transform: uppercase; letter-spacing: 1px; }
.metric-card .value  { font-size: 32px; font-weight: 700; color: #e0d4ff; margin: 6px 0 0; }
.metric-card .sub    { font-size: 12px; color: #9575cd; margin-top: 4px; }

/* Prediction box */
.predict-box {
    background: linear-gradient(135deg, #4a0080 0%, #1a0066 100%);
    border: 2px solid rgba(180,140,255,0.5);
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    box-shadow: 0 8px 32px rgba(140,90,255,0.3);
}
.predict-box .price { font-size: 56px; font-weight: 800; color: #e0c4ff;
    text-shadow: 0 0 30px rgba(200,150,255,0.6); }
.predict-box .title { font-size: 14px; color: #b39ddb; text-transform: uppercase;
    letter-spacing: 2px; margin-bottom: 6px; }

/* Section headers */
.section-header {
    font-size: 18px; font-weight: 600; color: #c79dff;
    border-bottom: 1px solid rgba(160,120,255,0.3);
    padding-bottom: 8px; margin: 20px 0 14px;
}

/* Sliders & inputs */
[data-testid="stSlider"] .stSlider > div > div > div { background: #7b2ff7 !important; }
.stSelectbox div[data-baseweb="select"] > div { background: rgba(30,10,60,0.8) !important;
    border-color: rgba(160,120,255,0.4) !important; color: #e0d4ff !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #7b2ff7, #4a00c8) !important;
    color: white !important; border: none !important;
    border-radius: 12px !important; font-weight: 600 !important;
    padding: 12px 28px !important; width: 100% !important;
    font-size: 16px !important;
    box-shadow: 0 4px 20px rgba(123,47,247,0.4) !important;
    transition: all .2s !important;
}
.stButton > button:hover {
    box-shadow: 0 6px 28px rgba(123,47,247,0.65) !important;
    transform: translateY(-1px) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { background: rgba(20,5,50,0.6); border-radius: 12px; padding: 4px; }
.stTabs [data-baseweb="tab"] { color: #b39ddb !important; border-radius: 8px; }
.stTabs [aria-selected="true"] { background: rgba(123,47,247,0.5) !important; color: #fff !important; }

/* Expander */
details summary { color: #c79dff !important; font-weight: 500; }
</style>
""", unsafe_allow_html=True)

# ── Load models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    base = os.path.dirname(os.path.abspath(__file__))
    scaler = joblib.load(os.path.join(base, "scaler__1_.pkl"))
    model  = joblib.load(os.path.join(base, "linear_model.pkl"))
    return scaler, model

scaler, model = load_artifacts()

FEATURES = list(scaler.feature_names_in_)
COEFS    = dict(zip(FEATURES, model.coef_))

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💎 Diamond Price Predictor")
    st.markdown("---")
    st.markdown("### ✨ Input Features")

    # Basic properties
    st.markdown('<div class="section-header">📐 Physical Properties</div>', unsafe_allow_html=True)

    carat = st.slider("Carat Weight", 0.2, 5.0, 1.0, 0.01,
                      help="Weight of the diamond in carats")
    depth = st.slider("Depth %", 50.0, 75.0, 61.7, 0.1,
                      help="Total depth percentage")
    table = st.slider("Table %", 43.0, 95.0, 57.4, 0.1,
                      help="Width of diamond's table as % of average diameter")
    volume = st.slider("Volume (x×y×z)", 10.0, 500.0, 120.0, 0.5,
                       help="Estimated volume from x, y, z dimensions")

    # Derived
    price_per_carat = st.slider("Price / Carat Estimate ($)", 500.0, 20000.0, 3700.0, 50.0,
                                help="Rough price-per-carat hint for the model")

    st.markdown('<div class="section-header">💠 Quality Grades</div>', unsafe_allow_html=True)

    cut_map     = {"Fair": 1, "Good": 2, "Very Good": 3, "Premium": 4, "Ideal": 5}
    clarity_map = {"I1": 1, "SI2": 2, "SI1": 3, "VS2": 4, "VS1": 5, "VVS2": 6, "VVS1": 7, "IF": 8}

    cut_label     = st.selectbox("Cut",     list(cut_map.keys()),     index=4)
    clarity_label = st.selectbox("Clarity", list(clarity_map.keys()), index=3)
    cut_val     = cut_map[cut_label]
    clarity_val = clarity_map[clarity_label]

    st.markdown('<div class="section-header">🎨 Color (One-Hot)</div>', unsafe_allow_html=True)
    color_label = st.selectbox("Color", ["D (best)", "E", "F", "G", "H", "I", "J"], index=1)
    color_map   = {"D (best)": None, "E": "color_E", "F": "color_F", "G": "color_G",
                   "H": "color_H", "I": "color_I", "J": "color_J"}

    unnamed_idx = st.number_input("Row Index (Unnamed:0)", 0, 60000, 27000, 100,
                                  help="Dataset row index used as a feature")

# ── Build feature vector ──────────────────────────────────────────────────────
carat_per_volume = carat / volume if volume > 0 else 0.0

feat_dict = {
    "Unnamed: 0":    unnamed_idx,
    "carat":         carat,
    "cut":           cut_val,
    "clarity":       clarity_val,
    "depth":         depth,
    "table":         table,
    "color_E":       1.0 if color_map[color_label] == "color_E" else 0.0,
    "color_F":       1.0 if color_map[color_label] == "color_F" else 0.0,
    "color_G":       1.0 if color_map[color_label] == "color_G" else 0.0,
    "color_H":       1.0 if color_map[color_label] == "color_H" else 0.0,
    "color_I":       1.0 if color_map[color_label] == "color_I" else 0.0,
    "color_J":       1.0 if color_map[color_label] == "color_J" else 0.0,
    "volume":        volume,
    "carat_per_volume": carat_per_volume,
    "price_per_carat": price_per_carat,
}

X_raw    = np.array([[feat_dict[f] for f in FEATURES]])
X_scaled = scaler.transform(X_raw)
prediction = model.predict(X_scaled)[0]
prediction = max(0, prediction)

# ── Main content ──────────────────────────────────────────────────────────────
st.markdown("# 💎 Diamond Price Intelligence Dashboard")
st.markdown("*Powered by Linear Regression · StandardScaler*")
st.markdown("---")

# ── Top KPI row ───────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">Predicted Price</div>
        <div class="value">${prediction:,.0f}</div>
        <div class="sub">USD Estimate</div>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">Price / Carat</div>
        <div class="value">${prediction/carat:,.0f}</div>
        <div class="sub">{carat:.2f} ct diamond</div>
    </div>""", unsafe_allow_html=True)

with c3:
    # Grade score
    grade = (cut_val/5*0.4 + clarity_val/8*0.4 + (1 if color_label=="D (best)" else 0)*0.2) * 100
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">Quality Score</div>
        <div class="value">{grade:.0f}%</div>
        <div class="sub">Cut + Clarity + Color</div>
    </div>""", unsafe_allow_html=True)

with c4:
    price_tier = "Budget" if prediction < 2000 else "Mid-Range" if prediction < 6000 else "Premium" if prediction < 15000 else "Luxury"
    emoji_tier = "💰" if prediction < 2000 else "✨" if prediction < 6000 else "💎" if prediction < 15000 else "👑"
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">Market Tier</div>
        <div class="value">{emoji_tier}</div>
        <div class="sub">{price_tier}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Main prediction box + tabs ────────────────────────────────────────────────
col_pred, col_tabs = st.columns([1, 2])

with col_pred:
    st.markdown(f"""
    <div class="predict-box">
        <div class="title">🔮 Model Prediction</div>
        <div class="price">${prediction:,.0f}</div>
        <br>
        <div style="color:#c79dff; font-size:14px;">
            ⚖️ {carat:.2f} ct &nbsp;|&nbsp; {cut_label} cut<br>
            🔬 {clarity_label} clarity &nbsp;|&nbsp; Color {color_label.split()[0]}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Gauge chart
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=min(prediction, 20000),
        number={"prefix": "$", "valueformat": ",.0f",
                "font": {"color": "#e0c4ff", "size": 28}},
        gauge={
            "axis": {"range": [0, 20000], "tickcolor": "#9575cd",
                     "tickfont": {"color": "#9575cd"}},
            "bar": {"color": "#7b2ff7"},
            "bgcolor": "rgba(20,5,50,0.5)",
            "bordercolor": "rgba(160,120,255,0.3)",
            "steps": [
                {"range": [0, 2000],  "color": "rgba(100,60,200,0.2)"},
                {"range": [2000, 6000],  "color": "rgba(120,60,220,0.2)"},
                {"range": [6000, 15000], "color": "rgba(140,60,240,0.2)"},
                {"range": [15000, 20000],"color": "rgba(180,60,255,0.2)"},
            ],
            "threshold": {"line": {"color": "#ff79c6", "width": 3},
                          "thickness": 0.8, "value": prediction},
        },
    ))
    fig_gauge.update_layout(
        height=230, margin=dict(t=20, b=10, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e0d4ff"},
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_tabs:
    tab1, tab2, tab3 = st.tabs(["📊 Feature Impact", "🔁 Sensitivity", "📋 Feature Values"])

    with tab1:
        # Feature contribution waterfall
        X_sc = X_scaled[0]
        contributions = [c * v for c, v in zip(model.coef_, X_sc)]
        contrib_df = pd.DataFrame({
            "Feature": FEATURES,
            "Contribution": contributions
        }).sort_values("Contribution", key=abs, ascending=True)

        colors = ["#ff6b9d" if v < 0 else "#7b2ff7" for v in contrib_df["Contribution"]]
        fig_bar = go.Figure(go.Bar(
            x=contrib_df["Contribution"],
            y=contrib_df["Feature"],
            orientation="h",
            marker_color=colors,
            text=[f"${v:+.1f}" for v in contrib_df["Contribution"]],
            textposition="outside",
            textfont={"color": "#e0d4ff", "size": 11},
        ))
        fig_bar.update_layout(
            title=dict(text="Feature Contributions to Price", font=dict(color="#c79dff", size=14)),
            xaxis=dict(title="$ Contribution", color="#9575cd", gridcolor="rgba(160,120,255,0.15)"),
            yaxis=dict(color="#b39ddb", tickfont=dict(size=11)),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,5,40,0.4)",
            height=420, margin=dict(t=40, b=20, l=10, r=80),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with tab2:
        # Carat sensitivity curve
        carat_range = np.linspace(0.2, 5.0, 60)
        prices = []
        for c_val in carat_range:
            fd = feat_dict.copy()
            fd["carat"] = c_val
            fd["carat_per_volume"] = c_val / volume
            X_t = np.array([[fd[f] for f in FEATURES]])
            X_ts = scaler.transform(X_t)
            prices.append(max(0, model.predict(X_ts)[0]))

        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(
            x=carat_range, y=prices,
            mode="lines", name="Predicted Price",
            line=dict(color="#7b2ff7", width=3),
            fill="tozeroy", fillcolor="rgba(123,47,247,0.15)",
        ))
        fig_line.add_vline(x=carat, line_dash="dash", line_color="#ff79c6",
                           annotation_text=f"Current: {carat:.2f}ct",
                           annotation_font_color="#ff79c6")
        fig_line.add_hline(y=prediction, line_dash="dot", line_color="#c79dff",
                           annotation_text=f"${prediction:,.0f}",
                           annotation_font_color="#c79dff")
        fig_line.update_layout(
            title=dict(text="Price vs Carat Weight", font=dict(color="#c79dff", size=14)),
            xaxis=dict(title="Carats", color="#9575cd", gridcolor="rgba(160,120,255,0.15)"),
            yaxis=dict(title="Predicted Price ($)", color="#9575cd", gridcolor="rgba(160,120,255,0.15)"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,5,40,0.4)",
            height=380, margin=dict(t=40, b=40, l=10, r=10),
            legend=dict(font=dict(color="#b39ddb")),
        )
        st.plotly_chart(fig_line, use_container_width=True)

    with tab3:
        raw_df = pd.DataFrame({
            "Feature": FEATURES,
            "Raw Value": [feat_dict[f] for f in FEATURES],
            "Scaled Value": X_scaled[0].round(4),
            "Coefficient": [COEFS[f] for f in FEATURES],
        })
        raw_df["Impact (scaled)"] = (raw_df["Scaled Value"] * raw_df["Coefficient"]).round(2)
        st.dataframe(
            raw_df.style.background_gradient(subset=["Impact (scaled)"],
                                              cmap="RdPu")
                       .format({"Raw Value": "{:.4f}", "Scaled Value": "{:.4f}",
                                "Coefficient": "{:.4f}", "Impact (scaled)": "{:.2f}"}),
            use_container_width=True, height=400,
        )

# ── Bottom row: Radar + Cut/Clarity comparison ────────────────────────────────
st.markdown("---")
bcol1, bcol2 = st.columns(2)

with bcol1:
    st.markdown("### 🕸️ Diamond Quality Radar")
    depth_norm   = (depth - 50) / 25 * 100
    table_norm   = (100 - table) / 57 * 100
    carat_norm   = min(carat / 5, 1) * 100
    cut_norm     = cut_val / 5 * 100
    clarity_norm = clarity_val / 8 * 100
    color_norm   = (7 - list(color_map.keys()).index(color_label)) / 6 * 100

    categories = ["Carat", "Cut", "Clarity", "Color", "Depth", "Table"]
    values     = [carat_norm, cut_norm, clarity_norm, color_norm, depth_norm, table_norm]
    values_c   = values + [values[0]]
    cats_c     = categories + [categories[0]]

    fig_radar = go.Figure(go.Scatterpolar(
        r=values_c, theta=cats_c, fill="toself",
        fillcolor="rgba(123,47,247,0.25)",
        line=dict(color="#c79dff", width=2),
        marker=dict(color="#ff79c6", size=8),
    ))
    fig_radar.update_layout(
        polar=dict(
            bgcolor="rgba(15,5,40,0.5)",
            radialaxis=dict(visible=True, range=[0, 100], color="#9575cd",
                            gridcolor="rgba(160,120,255,0.2)"),
            angularaxis=dict(color="#b39ddb"),
        ),
        paper_bgcolor="rgba(0,0,0,0)", height=320,
        margin=dict(t=20, b=20, l=40, r=40),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

with bcol2:
    st.markdown("### 💰 Cut-wise Price Comparison")
    cut_prices = {}
    for cn, cv in cut_map.items():
        fd2 = feat_dict.copy()
        fd2["cut"] = cv
        X2 = np.array([[fd2[f] for f in FEATURES]])
        cut_prices[cn] = max(0, model.predict(scaler.transform(X2))[0])

    bar_colors = ["#7b2ff7" if k == cut_label else "rgba(123,47,247,0.4)"
                  for k in cut_prices]
    fig_cut = go.Figure(go.Bar(
        x=list(cut_prices.keys()), y=list(cut_prices.values()),
        marker_color=bar_colors,
        text=[f"${v:,.0f}" for v in cut_prices.values()],
        textposition="outside", textfont=dict(color="#e0d4ff"),
    ))
    fig_cut.update_layout(
        xaxis=dict(color="#9575cd"), yaxis=dict(color="#9575cd",
                   gridcolor="rgba(160,120,255,0.15)", title="Price ($)"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,5,40,0.4)",
        height=320, margin=dict(t=30, b=30, l=10, r=10),
    )
    st.plotly_chart(fig_cut, use_container_width=True)

# ── Model info expander ───────────────────────────────────────────────────────
with st.expander("ℹ️ Model Information"):
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.markdown("**Model Type**")
        st.code("sklearn.linear_model.LinearRegression")
    with mc2:
        st.markdown("**Preprocessor**")
        st.code("sklearn.preprocessing.StandardScaler")
    with mc3:
        st.markdown("**Number of Features**")
        st.code(f"{len(FEATURES)} features")

    st.markdown("**All Features:**")
    st.write(", ".join(FEATURES))
    st.markdown(f"**Intercept:** `{model.intercept_:.4f}`")

st.markdown("<br><center style='color:#6a4ca8;font-size:12px;'>💎 Diamond Price Predictor · Linear Regression Model</center>", unsafe_allow_html=True)
