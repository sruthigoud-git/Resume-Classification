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
# Header: brand on the left, dark mode toggle on the right
# ---------------------------------------------------------------------------
try:
    brand_col, toggle_col = st.columns([5, 1.4], vertical_alignment="center")
except TypeError:  # older Streamlit versions
    brand_col, toggle_col = st.columns([5, 1.4])

with brand_col:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                     stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/>
                    <path d="M14 3v5h5"/>
                    <path d="M9 13h6M9 17h4"/>
                </svg>
            </div>
            <span class="brand-name">Resume Classifier</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with toggle_col:
    dark = st.toggle("Dark mode", key="dark_mode", value=False)

# ---------------------------------------------------------------------------
# Theme tokens (switch with the toggle)
# ---------------------------------------------------------------------------
if dark:
    theme = {
        "bg": "#0A101C", "card": "#111A2C", "ink": "#E8EEF8", "muted": "#93A1B8",
        "line": "#1F2C45", "accent": "#5B9BFF", "accent_soft": "#172640",
        "drop": "#0E1626", "bar_dim": "#3A5C94", "on_accent": "#0A101C",
        "shadow": "0 1px 2px rgba(0,0,0,.4)",
    }
else:
    theme = {
        "bg": "#F5F7FA", "card": "#FFFFFF", "ink": "#0F172A", "muted": "#64748B",
        "line": "#E2E8F0", "accent": "#2563EB", "accent_soft": "#EAF1FF",
        "drop": "#F8FAFF", "bar_dim": "#93B4F5", "on_accent": "#FFFFFF",
        "shadow": "0 1px 2px rgba(15,23,42,.06)",
    }

root_vars = ":root {" + "".join(f"--{k.replace('_', '-')}: {v};" for k, v in theme.items()) + "}"

STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, .stApp, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main, .main {
    background: var(--bg) !important; color: var(--ink) !important;
}
header[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }

.block-container { max-width: 1080px; padding-top: 1.6rem; padding-bottom: 4rem; }

/* Generic text colours so dark mode reads properly */
.stApp label, .stApp label p, .stApp [data-testid="stWidgetLabel"] p { color: var(--ink) !important; font-weight: 500; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }

/* Brand bar */
.brand { display: flex; align-items: center; gap: 0.7rem; }
.brand-mark {
    width: 36px; height: 36px; border-radius: 9px; background: var(--accent); color: var(--on-accent);
    display: flex; align-items: center; justify-content: center;
}
.brand-name { font-size: 1.05rem; font-weight: 700; color: var(--ink); letter-spacing: -0.01em; }

/* Hero */
.hero { padding: 2.6rem 0 2rem 0; border-top: 1px solid var(--line); margin-top: 1rem; }
.hero h1 {
    font-size: 2.7rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1.12;
    color: var(--ink); margin: 0 0 0.8rem 0; padding: 0; max-width: 640px;
}
.hero p { font-size: 1.05rem; line-height: 1.6; color: var(--muted); margin: 0; max-width: 540px; }

/* Cards: the vertical block that directly contains a .card-marker */
[data-testid="stElementContainer"]:has(.card-marker),
.element-container:has(.card-marker) { display: none; }

[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .card-marker),
[data-testid="stVerticalBlock"]:has(> .element-container .card-marker) {
    background: var(--card); border: 1px solid var(--line); border-radius: 14px;
    padding: 1.6rem 1.7rem; box-shadow: var(--shadow); gap: 0.9rem;
}
.card-title { font-size: 1.05rem; font-weight: 600; color: var(--ink); margin: 0; }
.card-note { font-size: 0.88rem; color: var(--muted); margin: 0; }

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
    background: var(--drop); border: 1.5px dashed var(--accent); border-radius: 12px; padding: 1.5rem;
}
[data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploaderFile"] * { color: var(--ink); }
[data-testid="stFileUploaderDropzoneInstructions"] * { color: var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] button {
    background: var(--accent); color: var(--on-accent) !important; border: none; border-radius: 8px; font-weight: 600;
}
[data-testid="stFileUploaderDropzone"] button * { color: var(--on-accent) !important; }

/* Result */
.pill {
    display: inline-block; background: var(--accent-soft); color: var(--accent);
    font-size: 0.82rem; font-weight: 600; padding: 0.25rem 0.7rem; border-radius: 99px; margin-bottom: 0.7rem;
}
.result-category {
    font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.15;
    color: var(--ink); word-break: break-word; margin-bottom: 0.3rem;
}
.result-conf { font-size: 0.95rem; color: var(--muted); margin-bottom: 1.2rem; }
.result-conf b { color: var(--accent); font-weight: 600; }

.conf-row { display: flex; justify-content: space-between; font-size: 0.88rem; margin: 0.8rem 0 0.35rem 0; color: var(--ink); }
.conf-row span:last-child { font-weight: 600; }
.bar { background: var(--accent-soft); border-radius: 99px; height: 7px; overflow: hidden; }
.bar > div { background: var(--accent); height: 100%; border-radius: 99px; }
.bar.dim > div { background: var(--bar-dim); }

.stats { display: flex; gap: 2.4rem; margin-top: 1.5rem; padding-top: 1.2rem; border-top: 1px solid var(--line); }
.stat b { display: block; font-size: 1.25rem; font-weight: 700; color: var(--ink); }
.stat span { font-size: 0.82rem; color: var(--muted); }

.empty { color: var(--muted); font-size: 0.95rem; line-height: 1.6; padding: 0.4rem 0; }

/* Info row */
.info-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.2rem; margin-top: 2.2rem; }
.info-item { border-top: 2px solid var(--accent); padding-top: 0.8rem; }
.info-item b { display: block; font-size: 0.95rem; font-weight: 600; color: var(--ink); margin-bottom: 0.25rem; }
.info-item span { font-size: 0.88rem; line-height: 1.5; color: var(--muted); }
@media (max-width: 760px) { .info-row { grid-template-columns: 1fr; } .hero h1 { font-size: 2.1rem; } }

/* Expander */
[data-testid="stExpander"] { background: var(--card); border: 1px solid var(--line); border-radius: 12px; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--ink) !important; }
[data-testid="stExpander"] pre, [data-testid="stExpander"] code { background: var(--drop) !important; color: var(--ink) !important; }

/* Spinner */
[data-testid="stSpinner"] * { color: var(--muted) !important; }
"""

st.markdown(f"<style>{root_vars}{STATIC_CSS}</style>", unsafe_allow_html=True)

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
    """Return ([(label, score)], kind) or (None, None).

    kind is "confidence" when the model gives probabilities, or "relative"
    when scores are derived from decision_function (e.g. LinearSVC).
    """
    classes = getattr(model, "classes_", None)
    if classes is None:
        return None, None

    try:
        if hasattr(model, "predict_proba"):
            scores = np.asarray(model.predict_proba([text])[0], dtype=float)
            kind = "confidence"
        elif hasattr(model, "decision_function"):
            raw = np.asarray(model.decision_function([text]), dtype=float)
            if raw.ndim == 1:  # binary classifier
                raw = np.array([-raw[0], raw[0]])
            else:
                raw = raw[0]
            exp = np.exp(raw - raw.max())
            scores = exp / exp.sum()
            kind = "relative"
        else:
            return None, None

        order = np.argsort(scores)[::-1][:k]
        return [(str(classes[i]), float(scores[i])) for i in order], kind
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>Classify any resume in seconds</h1>
        <p>Upload a PDF, Word document or text file and see which job category it matches best.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main cards
# ---------------------------------------------------------------------------
left, right = st.columns(2, gap="large")

with left:
    with st.container():
        st.markdown('<span class="card-marker"></span>', unsafe_allow_html=True)
        st.markdown('<p class="card-title">Upload resume</p>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload a resume",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
        )
        st.markdown('<p class="card-note">Accepted formats: PDF, DOCX and TXT.</p>', unsafe_allow_html=True)
        show_breakdown = st.toggle("Show top matches", value=True, key="show_breakdown")
        show_preview = st.toggle("Show extracted text", value=False, key="show_preview")

text = ""
if uploaded_file:
    try:
        with st.spinner("Reading your resume..."):
            text = extract_text(uploaded_file)
    except Exception:
        text = ""

with right:
    with st.container():
        st.markdown('<span class="card-marker"></span>', unsafe_allow_html=True)
        st.markdown('<p class="card-title">Result</p>', unsafe_allow_html=True)

        if not uploaded_file:
            st.markdown(
                '<div class="empty">Upload a resume to see its predicted category here.</div>',
                unsafe_allow_html=True,
            )

        elif not text.strip():
            st.error(
                "No text could be read from this file. "
                "If it is a scanned PDF, upload a text-based PDF or a DOCX instead."
            )

        else:
            with st.spinner("Classifying..."):
                prediction = str(model.predict([text])[0])
                top, kind = top_predictions(model, text)

            out = (
                '<span class="pill">Predicted category</span>'
                f'<div class="result-category">{html.escape(prediction)}</div>'
            )

            if top:
                label_text = "Model confidence" if kind == "confidence" else "Relative match strength"
                out += f'<div class="result-conf">{label_text}: <b>{top[0][1] * 100:.0f}%</b></div>'
                if show_breakdown:
                    for i, (label, p) in enumerate(top):
                        dim = "" if i == 0 else " dim"
                        out += (
                            f'<div class="conf-row"><span>{html.escape(label)}</span>'
                            f"<span>{p * 100:.0f}%</span></div>"
                            f'<div class="bar{dim}"><div style="width:{p * 100:.1f}%"></div></div>'
                        )
            elif show_breakdown:
                out += '<div class="result-conf">This model does not provide match scores.</div>'

            ext = uploaded_file.name.rsplit(".", 1)[-1].upper()
            out += (
                '<div class="stats">'
                f'<div class="stat"><b>{len(text.split()):,}</b><span>Words read</span></div>'
                f'<div class="stat"><b>{ext}</b><span>File type</span></div>'
                "</div>"
            )
            st.markdown(out, unsafe_allow_html=True)

# Extracted text preview
if uploaded_file and text.strip() and show_preview:
    st.write("")
    with st.expander("Extracted text", expanded=True):
        preview = text.strip()
        st.text(preview[:3000] + ("..." if len(preview) > 3000 else ""))

# ---------------------------------------------------------------------------
# Info row
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="info-row">
        <div class="info-item"><b>Reads your file</b><span>Text is extracted from PDF, DOCX and TXT resumes.</span></div>
        <div class="info-item"><b>Cleans the text</b><span>Stop words are removed and words are reduced to their stems.</span></div>
        <div class="info-item"><b>Predicts a category</b><span>A trained model matches the resume to a job category.</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)
