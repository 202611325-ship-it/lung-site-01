import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ======================================
# 페이지 설정
# ======================================

st.set_page_config(
    page_title="폐 건강 군집 분석",
    page_icon="🫁",
    layout="wide"
)

# ======================================
# CSS
# ======================================

st.markdown("""
<style>

.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
}

.hero {
    background: linear-gradient(135deg,#0f172a,#1e40af);
    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom:20px;
}

.metric-card {
    background:#ffffff;
    padding:20px;
    border-radius:18px;
    border:1px solid #e5e7eb;
    box-shadow:0 4px 12px rgba(0,0,0,0.05);
}

.result-card {
    padding:25px;
    border-radius:20px;
    color:white;
    text-align:center;
    font-weight:bold;
}

.cluster-card {
    background:#f8fafc;
    padding:18px;
    border-radius:15px;
    border:1px solid #e2e8f0;
}

</style>
""", unsafe_allow_html=True)

# ======================================
# 데이터 로드
# ======================================

@st.cache_data
def load_data():
    return pd.read_csv("lung.csv")

@st.cache_resource
def load_model():
    model = joblib.load("lung_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler


df = load_data()
model, scaler = load_model()

feature_cols = ["흡연", "알코올", "나이"]

# ======================================
# Hero
# ======================================

st.markdown("""
<div class="hero">
<h1>🫁 폐 건강 군집 분석 시스템</h1>
<p style="font-size:18px;">
흡연 · 알코올 · 나이 정보를 기반으로 환자 패턴을 분석하고
군집을 예측합니다.
</p>
</div>
""", unsafe_allow_html=True)

# ======================================
# Sidebar
# ======================================

st.sidebar.header("환자 정보 입력")

smoking = st.sidebar.slider(
    "흡연",
    0.0,
    50.0,
    10.0
)

alcohol = st.sidebar.slider(
    "알코올",
    0.0,
    20.0,
    5.0
)

age = st.sidebar.slider(
    "나이",
    10,
    100,
    40
)

predict = st.sidebar.button(
    "분석 시작",
    use_container_width=True
)

# ======================================
# 기본값
# ======================================

pred_cluster = None
new_scaled = None

# ======================================
# 예측
# ======================================

if predict:

    new_patient = pd.DataFrame(
        [[smoking, alcohol, age]],
        columns=feature_cols
    )

    new_scaled = scaler.transform(new_patient)

    pred_cluster = model.predict(new_scaled)[0]

# ======================================
# KPI 카드
# ======================================

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "흡연",
        f"{smoking}"
    )

with c2:
    st.metric(
        "알코올",
        f"{alcohol}"
    )

with c3:
    st.metric(
        "나이",
        f"{age}"
    )

st.markdown("<br>", unsafe_allow_html=True)

# ======================================
# 결과 카드
# ======================================

if pred_cluster is not None:

    colors = {
        0: "#10B981",
        1: "#3B82F6",
        2: "#F59E0B",
        3: "#EF4444",
        4: "#8B5CF6"
    }

    result_color = colors.get(pred_cluster, "#2563EB")

    st.markdown(
        f"""
        <div class="result-card"
        style="background:{result_color};">
        <h2>예측 결과</h2>
        <h1>{pred_cluster}번 군집</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

# ======================================
# 그래프용 데이터
# ======================================

scaled_data = scaler.transform(
    df[feature_cols]
)

plot_df = pd.DataFrame(
    scaled_data,
    columns=feature_cols
)

if "cluster" in df.columns:
    plot_df["cluster"] = df["cluster"]

# ======================================
# 시각화
# ======================================

left, right = st.columns([2, 1])

with left:

    st.subheader("군집 분포")

    fig = px.scatter(
        plot_df,
        x="흡연",
        y="알코올",
        color=plot_df["cluster"].astype(str),
        hover_data=["나이"],
        height=600,
        title="Scaled Feature Space"
    )

    if new_scaled is not None:

        fig.add_trace(
            go.Scatter(
                x=[new_scaled[0][0]],
                y=[new_scaled[0][1]],
                mode="markers+text",
                text=["현재 환자"],
                textposition="top center",
                marker=dict(
                    size=18,
                    color="red",
                    symbol="star"
                ),
                name="현재 환자"
            )
        )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with right:

    st.subheader("군집 평균 정보")

    if "cluster" in df.columns:

        summary = (
            df.groupby("cluster")[feature_cols]
            .mean()
            .round(1)
        )

        if pred_cluster is not None:

            row = summary.loc[pred_cluster]

            st.markdown(
                f"""
                <div class="cluster-card">
                <h4>선택된 군집 특성</h4>

                🚬 평균 흡연량<br>
                <b>{row['흡연']}</b>

                <hr>

                🍺 평균 알코올<br>
                <b>{row['알코올']}</b>

                <hr>

                👨 평균 나이<br>
                <b>{row['나이']}</b>

                </div>
                """,
                unsafe_allow_html=True
            )

# ======================================
# 군집 통계
# ======================================

st.markdown("---")

st.subheader("군집별 평균")

if "cluster" in df.columns:

    summary = (
        df.groupby("cluster")[feature_cols]
        .mean()
        .round(2)
    )

    st.dataframe(
        summary,
        use_container_width=True
    )

# ======================================
# 원본 데이터
# ======================================

with st.expander("원본 데이터 보기"):

    st.dataframe(
        df,
        use_container_width=True
    )

# ======================================
# Footer
# ======================================

st.markdown("---")
st.caption("Lung Health Cluster Dashboard")