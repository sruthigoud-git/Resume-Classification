import html
import re

import joblib
import nltk
import numpy as np
import PyPDF2
import docx
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Resume Classifier",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# NLP functions: keep these names and logic consistent with the training
# notebook because the saved pipeline uses preprocess_documents.
# ---------------------------------------------------------------------------
nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def preprocess_resume(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    words = [word for word in words if word not in stop_words]
    stemmed_words = [stemmer.stem(word) for word in words]
    return " ".join(stemmed_words)


def preprocess_documents(texts):
    return [preprocess_resume(text) for text in texts]


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load("resume_classifier.pkl")


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
brand_col, toggle_col = st.columns([5, 1.4], vertical_alignment="center")
with brand_col:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">📄</div>
            <span class="brand-name">TalentLens <span>AI</span></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with toggle_col:
    dark = st.toggle("Dark mode", key="dark_mode", value=False)

if dark:
    theme = {
        "bg": "#0B1220", "card": "#121D30", "ink": "#E8EEF8",
        "muted": "#9AAAC0", "line": "#26354D", "accent": "#6EA8FE",
        "accent_soft": "#1B3152", "drop": "#101B2D",
        "on_accent": "#08111F", "shadow": "0 8px 24px rgba(0,0,0,.18)",
    }
else:
    theme = {
        "bg": "#F4F7FB", "card": "#FFFFFF", "ink": "#142033",
        "muted": "#64748B", "line": "#E2E8F0", "accent": "#2457D6",
        "accent_soft": "#EAF1FF", "drop": "#F8FAFF",
        "on_accent": "#FFFFFF", "shadow": "0 8px 24px rgba(20,32,51,.05)",
    }

root_vars = ":root {" + "".join(
    f"--{key.replace('_', '-')}: {value};" for key, value in theme.items()
) + "}"

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: Inter, system-ui, sans-serif; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: var(--bg) !important; color: var(--ink) !important;
}
header[data-testid="stHeader"] { background: transparent !important; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1120px; padding-top: 1.5rem; padding-bottom: 4rem; }
