

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Churn Guard | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at top left, #29205c 0%, transparent 38%),
        radial-gradient(ellipse at bottom right, #102d55 0%, transparent 40%),
        linear-gradient(135deg, #090d1b, #11172b 55%, #101b32);
    color: #f1f3ff;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #15152e, #101b32);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Hero */
.hero {
    background: linear-gradient(120deg,
        rgba(106, 72, 210, 0.35),
        rgba(34, 125, 220, 0.18),
        rgba(20, 30, 60, 0.65));
    border: 1px solid rgba(170, 150, 255, 0.25);
    border-radius: 24px;
    padding: 35px;
    margin-bottom: 25px;
    box-shadow: 0 15px 45px rgba(0,0,0,0.25);
}

.hero-tag {
    display: inline-block;
    background: rgba(142, 112, 255, 0.2);
    color: #c9baff;
    border: 1px solid rgba(177, 151, 255, 0.3);
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.hero h1 {
    font-size: 43px;
    font-weight: 800;
    margin: 15px 0 8px 0;
    color: #ffffff;
}

.hero p {
    color: #c3c9e3;
    font-size: 16px;
    line-height: 1.7;
}

/* Section headings */
.section-heading {
    font-size: 21px;
    font-weight: 700;
    color: #f3f1ff;
    margin-top: 25px;
    margin-bottom: 14px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg,
        rgba(41, 49, 86, 0.85),
        rgba(24, 32, 59, 0.9));
    border: 1px solid rgba(155, 144, 255, 0.2);
    padding: 20px;
    border-radius: 17px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.2);
}

div[data-testid="stMetricLabel"] {
    color: #b9c3e5;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #ffffff;
    font-weight: 800;
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: rgba(80, 83, 145, 0.12);
    border: 1px dashed #8876e8;
    border-radius: 18px;
    padding: 15px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(100deg, #7656e8, #368be9);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: 700;
    transition: 0.25s ease;
    box-shadow: 0 5px 20px rgba(104, 91, 231, 0.25);
}

.stButton > button:hover {
    background: linear-gradient(100deg, #9276ff, #55a5ff);
    transform: translateY(-2px);
    color: white;
}

/* Download button */
.stDownloadButton > button {
    background: linear-gradient(100deg, #147d9b, #3979d7);
    color: white;
    border: none;
    border-radius: 11px;
    font-weight: 700;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(150, 150, 230, 0.2);
    border-radius: 14px;
    overflow: hidden;
}

/* Info panel */
.info-card {
    background: rgba(99, 88, 173, 0.13);
    border: 1px solid rgba(157, 143, 255, 0.2);
    border-radius: 16px;
    padding: 19px;
    margin: 12px 0;
}

.info-card h4 {
    color: #d3c8ff;
    margin-bottom: 7px;
}

.info-card p {
    color: #bdc6e3;
    font-size: 13px;
    line-height: 1.6;
}

/* Footer */
.footer {
    text-align: center;
    color: #8994b5;
    font-size: 12px;
    padding: 30px 0 10px 0;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error("Unable to load the trained model.")
    st.code(str(e))
    st.stop()


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 🛡️ Churn Guard")
    st.caption("CUSTOMER INTELLIGENCE PLATFORM")

    st.divider()

    st.markdown("### 📌 Navigation")
    st.markdown("🏠  Dashboard")
    st.markdown("🔍  Churn Prediction")
    st.markdown("📈  Customer Insights")

    st.divider()

    st.markdown("### ⚙️ How it works")
    st.markdown("""
    1. Upload customer data.
    2. Run the prediction model.
    3. Review churn probabilities.
    4. Download your results.
    """)

    st.divider()

    st.caption("POWERED BY MACHINE LEARNING")
    st.caption("Random Forest Classifier")


# ---------------- HERO SECTION ----------------

st.markdown("""
<div class="hero">
    <span class="hero-tag">✦ SMART CUSTOMER ANALYTICS</span>
    <h1>Churn Guard 📊</h1>
    <p>
        Understand your customers before they leave.
        Upload customer data, predict churn risk, and
        turn machine learning insights into smarter decisions.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- TOP METRICS ----------------

st.markdown('<div class="section-heading">✨ Your prediction workspace</div>',
            unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("🤖 Prediction Engine", "Random Forest")

with c2:
    st.metric("⚡ Analysis", "Automated")

with c3:
    st.metric("📁 Input Format", "CSV")


# ---------------- UPLOAD SECTION ----------------

st.markdown('<div class="section-heading">📂 Upload customer dataset</div>',
            unsafe_allow_html=True)

st.write(
    "Choose a customer CSV file containing the features used during model training."
)

uploaded_file = st.file_uploader(
    "Drop your CSV file here or browse",
    type=["csv"],
    help="Upload a Telco Customer Churn compatible CSV file."
)


if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.error("The uploaded CSV file is empty.")
            st.stop()

        st.success(f"File uploaded successfully! {len(df):,} customer records found.")

        st.markdown(
            '<div class="section-heading">👀 Dataset preview</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            df.head(5),
            use_container_width=True,
            hide_index=True
        )

        st.caption(f"Dataset contains {len(df)} rows and {len(df.columns)} columns.")

        st.divider()

        if st.button("🚀 Predict Customer Churn", use_container_width=True):

            X = df.drop(
                columns=["customerID", "Churn"],
                errors="ignore"
            ).copy()

            if "TotalCharges" in X.columns:
                X["TotalCharges"] = pd.to_numeric(
                    X["TotalCharges"],
                    errors="coerce"
                )

            expected_columns = list(
                model.named_steps["preprocessor"].feature_names_in_
            )

            missing_columns = [
                col for col in expected_columns
                if col not in X.columns
            ]

            if missing_columns:
                st.error(f"Missing required columns: {missing_columns}")

            else:
                X = X[expected_columns]

                with st.spinner("🔮 Analyzing customer behaviour..."):
                    predictions = model.predict(X)
                    probabilities = model.predict_proba(X)[:, 1]

                results = df.copy()

                results["Predicted Churn"] = [
                    "Yes" if prediction == 1 else "No"
                    for prediction in predictions
                ]

                results["Churn Probability (%)"] = (
                    probabilities * 100
                ).round(2)

                total = len(results)
                churn_count = int((predictions == 1).sum())
                retained_count = total - churn_count
                churn_rate = (churn_count / total) * 100

                st.markdown(
                    '<div class="section-heading">🎯 Prediction overview</div>',
                    unsafe_allow_html=True
                )

                m1, m2, m3 = st.columns(3)

                m1.metric("👥 Total Customers", f"{total:,}")
                m2.metric("⚠️ Likely to Churn", f"{churn_count:,}")
                m3.metric("💜 Likely to Stay", f"{retained_count:,}")

                st.markdown(
                    '<div class="section-heading">📊 Churn risk distribution</div>',
                    unsafe_allow_html=True
                )

                st.progress(
                    churn_rate / 100,
                    text=f"Predicted churn rate: {churn_rate:.1f}%"
                )

                if churn_rate >= 50:
                    st.warning("A high proportion of these customers are predicted to churn.")
                else:
                    st.info("Most customers in this dataset are predicted to stay.")

                st.markdown(
                    '<div class="section-heading">🔎 Customer prediction results</div>',
                    unsafe_allow_html=True
                )

                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

                # Download predictions
                csv = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "⬇️ Download prediction report",
                    data=csv,
                    file_name="churn_guard_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

    except Exception as e:
        st.error("Something went wrong while processing your CSV.")
        st.code(str(e))


else:

    st.markdown("""
    <div class="info-card">
        <h4>💡 Ready to discover your customer churn risk?</h4>
        <p>
            Upload your customer dataset to get started.
            Churn Guard uses a trained Random Forest model
            to identify customers who may be likely to leave.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    CHURN GUARD © 2026 · MACHINE LEARNING CUSTOMER INTELLIGENCE
    <br><br>
    Built with Python · Scikit-learn · Streamlit
</div>
""", unsafe_allow_html=True)
