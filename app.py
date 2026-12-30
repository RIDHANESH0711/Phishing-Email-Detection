"""Streamlit interface for the phishing email detection model."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from feature_engineering import add_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "phishing_model.joblib"
DATA_PATH = ROOT / "data" / "emails.csv"
FEATURE_COLUMNS = ["url_count", "suspicious_keyword_count", "has_ip_url",
                   "has_short_url", "exclamation_count", "uppercase_ratio", "text_length"]

st.set_page_config(page_title="Phishing Email Detector", page_icon="🛡️", layout="wide")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

def train_model_from_uploaded_data(uploaded):
    from train_model import prepare_data, build_pipeline
    df = pd.read_csv(uploaded)
    df = prepare_data(df)
    if len(df) < 8 or df["label"].nunique() < 2:
        raise ValueError("CSV must contain at least 8 valid rows and both safe and phishing labels.")
    X = df[["text"] + FEATURE_COLUMNS]
    model = build_pipeline()
    model.fit(X, df["label"])
    return model

st.markdown("""
<style>
.main {background: #f7f9fc;}
.hero {padding: 1.4rem 1.6rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#176b87); color: white; margin-bottom: 1rem;}
.hero h1 {color:white; margin:0;}
.hero p {color:#d9edf5; margin:.35rem 0 0;}
.result {padding:1rem; border-radius:14px; background:#eef6ff; border:1px solid #cfe2ff;}
.small-muted {color:#627d98; font-size:.9rem;}
</style>
<div class="hero">
<h1>🛡️ Phishing Email Detection</h1>
<p>Machine-learning based email risk screening using text and URL signals.</p>
</div>
""", unsafe_allow_html=True)

st.caption("Educational demonstration • Scikit-learn • TF-IDF + handcrafted email features")
model = load_model()

with st.sidebar:
    st.header("Project controls")
    st.write("**Model status:** " + ("Trained model loaded" if model else "Model not trained"))
    st.download_button("Download sample dataset", DATA_PATH.read_bytes(),
                       file_name="emails.csv", mime="text/csv")
    st.divider()
    st.subheader("Train with your dataset")
    st.caption("CSV columns required: text,label. Labels must be safe or phishing.")
    uploaded = st.file_uploader("Upload training CSV", type=["csv"])
    if st.button("Train uploaded dataset", use_container_width=True):
        if uploaded is None:
            st.warning("Please upload a CSV first.")
        else:
            try:
                model = train_model_from_uploaded_data(uploaded)
                st.session_state["custom_model"] = model
                st.success("Model trained for this session.")
            except Exception as exc:
                st.error(f"Training failed: {exc}")

model = st.session_state.get("custom_model", model)

left, right = st.columns([1.2, .8], gap="large")
with left:
    st.subheader("Analyze an email")
    subject = st.text_input("Email subject", placeholder="Example: Verify your account")
    body = st.text_area("Email content", height=210,
                        placeholder="Paste the email text here. Avoid including real passwords or private information.")
    if st.button("Analyze email", type="primary", use_container_width=True):
        combined = (subject.strip() + ". " + body.strip()).strip(". ")
        if not combined:
            st.warning("Enter an email subject or content to analyze.")
        elif model is None:
            st.error("No trained model found. Run `python train_model.py` from the project folder, then refresh this page.")
        else:
            features = add_features([combined])
            sample = pd.DataFrame({"text": [combined]})
            for col in FEATURE_COLUMNS:
                sample[col] = features[col].values
            prediction = model.predict(sample)[0]
            probability = model.predict_proba(sample)[0]
            classes = list(model.classes_)
            confidence = float(probability[classes.index(prediction)])
            st.session_state["last_result"] = (prediction, confidence, features.iloc[0].to_dict())

with right:
    st.subheader("Detection result")
    if "last_result" in st.session_state:
        prediction, confidence, features = st.session_state["last_result"]
        if prediction == "phishing":
            st.error("⚠️ Likely phishing email")
        else:
            st.success("✅ Likely safe email")
        st.metric("Model confidence", f"{confidence:.1%}")
        st.progress(confidence)
        st.markdown("**Extracted signals**")
        st.write(f"- URLs found: {features['url_count']}")
        st.write(f"- Suspicious keyword matches: {features['suspicious_keyword_count']}")
        st.write(f"- IP address URL detected: {'Yes' if features['has_ip_url'] else 'No'}")
        st.write(f"- URL shortener detected: {'Yes' if features['has_short_url'] else 'No'}")
    else:
        st.info("Your prediction and extracted email signals will appear here.")

st.divider()
st.subheader("About this model")
c1, c2, c3 = st.columns(3)
c1.metric("Text analysis", "TF-IDF", help="Converts email words and phrases into numerical features.")
c2.metric("Classifier", "Logistic Regression")
c3.metric("Extra signals", "7 features")
st.warning("A 'safe' prediction does not guarantee that an email is legitimate. Do not click suspicious links or share credentials based only on this tool. The included dataset is a small educational sample, not a production-grade training corpus.")
