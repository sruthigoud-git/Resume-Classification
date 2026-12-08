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
# Page setup (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Resume Classifier",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# NLP preprocessing (kept at module level so the saved model can still use it)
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


model = load_model()

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700;800&display=swap');

    :root {
        --ink: #14213D;
        --muted: #5B6B82;
        --paper: #F3F6FA;
        --panel: #FFFFFF;
        --line: #DDE4EE;
        --accent: #2457F5;
        --accent-soft: #E6ECFE;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Manrope', system-ui, sans-serif;
        color: var(--ink);
    }
    .stApp { background: var(--paper); }
    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }

    .block-container {
        max-width: 1080px;
        padding-top: 3rem;
        padding-bottom: 4rem;
    }

    h1.page-title {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        line-height: 1.1;
        margin: 0 0 0.5rem 0;
        color: var(--ink);
    }
    p.page-sub {
        font-size: 1.05rem;
        color: var(--muted);
        max-width: 560px;
        margin: 0 0 2rem 0;
    }

    .panel {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1.5rem 1.6rem;
    }
    .panel h3 {
        font-size: 1.05rem;
        font-weight: 700;
        margin: 0 0 0.9rem 0;
    }

    /* File uploader */
    [data-testid="stFileUploaderDropzone"] {
        background: var(--accent-soft);
        border: 2px dashed var(--accent);
        border-radius: 12px;
        padding: 1.6rem;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background: var(--accent);
        color: #fff;
        border: none;
        border-radius: 8px;
        font-weight: 700;
    }

    /* Result */
    .result-label { color: var(--muted); font-size: 0.9rem; margin-bottom: 0.2rem; }
    .result-category {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.01em;
        color: var(--accent);
        line-height: 1.15;
        margin-bottom: 1rem;
        word-break: break-word;
    }
    .conf-row {
        display: flex; justify-content: space-between;
        font-size: 0.9rem; margin: 0.55rem 0 0.25rem 0;
    }
    .conf-row span:last-child { font-weight: 700; }
    .bar { background: var(--accent-soft); border-radius: 99px; height: 8px; overflow: hidden; }
    .bar > div { background: var(--accent); height: 100%; border-radius: 99px; }
    .bar.dim > div { background: #9DB3F8; }

    .stats { display: flex; gap: 2rem; margin-top: 1.4rem; padding-top: 1.1rem; border-top: 1px solid var(--line); }
    .stat b { display: block; font-size: 1.3rem; font-weight: 800; }
    .stat span { color: var(--muted); font-size: 0.85rem; }

    .empty { color: var(--muted); font-size: 0.98rem; line-height: 1.6; }

    [data-testid="stExpander"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    text = ""

    if name.endswith(".pdf"):
        reader = PyPDF2.PdfReader(uploaded_file)
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"

    elif name.endswith(".docx"):
        document = docx.Document(uploaded_file)
        text = "\n".join(p.text for p in document.paragraphs)

    elif name.endswith(".txt"):
        text = uploaded_file.read().decode("utf-8", errors="ignore")

    return text


def top_predictions(model, text, k=3):
    """Return [(label, probability)] if the model supports probabilities, else None."""
    if not hasattr(model, "predict_proba"):
        return None
    try:
        probs = model.predict_proba([text])[0]
        classes = getattr(model, "classes_", None)
        if classes is None:
            return None
        order = np.argsort(probs)[::-1][:k]
        return [(str(classes[i]), float(probs[i])) for i in order]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
st.markdown('<h1 class="page-title">Find your resume\'s job category</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="page-sub">Upload a resume and the classifier predicts which job category it fits best.</p>',
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown('<div class="panel"><h3>Your resume</h3>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload a resume",
        type=["pdf", "docx", "txt"],
        label_visibility="collapsed",
        help="PDF, DOCX or TXT",
    )
    st.caption("Accepted formats: PDF, DOCX, TXT")
    st.markdown("</div>", unsafe_allow_html=True)

text = ""
if uploaded_file:
    try:
        with st.spinner("Reading your resume..."):
            text = extract_text(uploaded_file)
    except Exception:
        text = ""

with right:
    st.markdown('<div class="panel"><h3>Prediction</h3>', unsafe_allow_html=True)

    if not uploaded_file:
        st.markdown(
            '<div class="empty">Upload a resume on the left to see its predicted category here.</div>',
            unsafe_allow_html=True,
        )

    elif not text.strip():
        st.error(
            "We couldn't read any text from this file. "
            "If it's a scanned PDF, try a text-based PDF or a DOCX instead."
        )

    else:
        with st.spinner("Classifying..."):
            prediction = model.predict([text])[0]
            top = top_predictions(model, text)

        html = (
            '<div class="result-label">Best match</div>'
            f'<div class="result-category">{prediction}</div>'
        )

        if top:
            for i, (label, p) in enumerate(top):
                dim = "" if i == 0 else " dim"
                html += (
                    f'<div class="conf-row"><span>{label}</span><span>{p * 100:.0f}%</span></div>'
                    f'<div class="bar{dim}"><div style="width:{p * 100:.1f}%"></div></div>'
                )

        word_count = len(text.split())
        html += (
            '<div class="stats">'
            f'<div class="stat"><b>{word_count:,}</b><span>words read</span></div>'
            f'<div class="stat"><b>{uploaded_file.name.split(".")[-1].upper()}</b><span>file type</span></div>'
            "</div>"
        )
        st.markdown(html, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file and text.strip():
    st.write("")
    with st.expander("Preview extracted text"):
        preview = text.strip()
        st.text(preview[:3000] + ("..." if len(preview) > 3000 else ""))
