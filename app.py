import re
from html import escape

import streamlit as st
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import PyPDF2
import docx

# ---------------------------------------------------------------
# Page setup (must be the first Streamlit call)
# ---------------------------------------------------------------
st.set_page_config(
    page_title="Resume Classifier",
    page_icon="📄",
    layout="wide",
)

# ---------------------------------------------------------------
# NLP preprocessing
# Keep these functions defined at module level: the saved model
# may reference them when it is loaded.
# ---------------------------------------------------------------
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


@st.cache_resource
def load_model():
    return joblib.load("resume_classifier.pkl")


model = load_model()


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def render_html(markup):
    """Render HTML safely.

    Streamlit's markdown treats lines indented by 4+ spaces as a code
    block, which prints raw HTML. Stripping every line and joining them
    avoids that completely.
    """
    flat = "".join(line.strip() for line in markup.splitlines())
    st.markdown(flat, unsafe_allow_html=True)


def extract_text(file):
    file.seek(0)
    name = file.name.lower()
    text = ""

    if name.endswith(".pdf"):
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"

    elif name.endswith(".docx"):
        document = docx.Document(file)
        text = "\n".join(p.text for p in document.paragraphs)

    elif name.endswith(".txt"):
        text = file.read().decode("utf-8", errors="ignore")

    return text


def top_predictions(model, text, k=3):
    """Return [(label, probability)] if the model supports probabilities."""
    if not hasattr(model, "predict_proba"):
        return []
    try:
        probs = model.predict_proba([text])[0]
        classes = getattr(model, "classes_", None)
        if classes is None:
            return []
        ranked = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
        return [(str(c), float(p)) for c, p in ranked[:k]]
    except Exception:
        return []


# ---------------------------------------------------------------
# Styling
# ---------------------------------------------------------------
render_html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=Manrope:wght@400;500;600&display=swap');

    :root {
        --ink: #14213d;
        --paper: #eef2f7;
        --card: #ffffff;
        --line: #d5dce8;
        --accent: #1d4ed8;
        --accent-soft: #dbe6ff;
        --muted: #5b6780;
    }

    html, body, [class*="css"], .stApp {
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
    }
    .stApp { background: var(--paper); }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 2.5rem; max-width: 1100px; }

    .hero h1 {
        font-family: 'Bricolage Grotesque', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        line-height: 1.1;
        margin: 0 0 .5rem 0;
        padding: 0;
        color: var(--ink);
    }
    .hero p {
        font-size: 1.05rem;
        color: var(--muted);
        max-width: 560px;
        margin: 0 0 1.8rem 0;
    }

    .panel {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1.4rem 1.5rem;
        color: var(--ink);
    }
    .panel h3 {
        font-family: 'Bricolage Grotesque', sans-serif;
        font-size: 1.3rem;
        margin: 0 0 .6rem 0;
        padding: 0;
        color: var(--ink);
    }
    .section-title {
        font-family: 'Bricolage Grotesque', sans-serif;
        font-size: 1.25rem;
        font-weight: 700;
        margin: 1.6rem 0 .7rem 0;
        color: var(--ink);
    }

    .result {
        background: var(--ink);
        color: #ffffff;
        border-radius: 14px 14px 14px 0;
        padding: 1.6rem 1.8rem 1.8rem 1.8rem;
        position: relative;
        margin-top: 2rem;
    }
    .result .tab {
        position: absolute;
        top: -1.7rem;
        left: 0;
        background: var(--ink);
        color: #ffffff;
        font-size: .85rem;
        font-weight: 600;
        padding: .35rem 1rem;
        border-radius: 10px 10px 0 0;
    }
    .result .category {
        font-family: 'Bricolage Grotesque', sans-serif;
        font-size: 2.4rem;
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .result .confidence { color: #b9c6e4; margin-top: .5rem; font-size: .95rem; }

    .bar-row { margin: 0 0 .9rem 0; }
    .bar-row:last-child { margin-bottom: 0; }
    .bar-label {
        display: flex;
        justify-content: space-between;
        font-size: .9rem;
        margin-bottom: .3rem;
        color: var(--ink);
    }
    .bar-track { background: var(--accent-soft); border-radius: 99px; height: 8px; overflow: hidden; }
    .bar-fill { background: var(--accent); height: 100%; border-radius: 99px; }

    .stat {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: .8rem 1rem;
    }
    .stat .n {
        font-family: 'Bricolage Grotesque', sans-serif;
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--ink);
    }
    .stat .l { color: var(--muted); font-size: .82rem; }

    .hint { color: var(--muted); font-size: .95rem; line-height: 1.6; margin: 0; }
    .hint b { color: var(--ink); }
    .spacer { height: .9rem; }

    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] label p { color: var(--ink); font-weight: 600; }
    [data-testid="stFileUploader"] section {
        background: var(--card);
        border: 1.5px dashed var(--accent);
        border-radius: 14px;
        padding: 1.4rem;
    }
    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploader"] section span,
    [data-testid="stFileUploader"] section small { color: var(--ink); }
    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploader"] button * {
        background: var(--accent);
        color: #ffffff;
        border: none;
        border-radius: 8px;
    }
    [data-testid="stFileUploader"] button:focus-visible {
        outline: 3px solid #93b4ff;
        outline-offset: 2px;
    }

    [data-testid="stExpander"] {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 12px;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * { color: var(--ink); }
    [data-testid="stExpander"] pre,
    [data-testid="stExpander"] code { color: var(--ink); background: var(--paper); }
    </style>
    """
)

# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
render_html(
    """
    <div class="hero">
        <h1>Find out which job category your resume fits</h1>
        <p>Upload a resume and the model will tell you the role it matches best,
        along with the next closest options.</p>
    </div>
    """
)

# ---------------------------------------------------------------
# State for this run
# ---------------------------------------------------------------
text = ""
label = None
top = []
error_message = None

left, right = st.columns([5, 6], gap="large")

# ---------------------------------------------------------------
# Left column: upload, file info, classification
# ---------------------------------------------------------------
with left:
    uploaded_file = st.file_uploader(
        "Upload your resume",
        type=["pdf", "docx", "txt"],
        help="Supported formats: PDF, DOCX, TXT",
    )

    render_html(
        """
        <p class="hint"><b>Tip:</b> Text-based PDFs work best. A scanned image of a
        resume can't be read, so export a fresh PDF from Word or Google Docs if
        extraction fails.</p>
        """
    )

    if uploaded_file:
        with st.spinner("Reading and classifying your resume..."):
            try:
                text = extract_text(uploaded_file)
            except Exception as e:
                error_message = f"We couldn't open this file: {e}"

            if not error_message and text.strip():
                try:
                    prediction = model.predict([text])
                    label = str(prediction[0])
                    top = top_predictions(model, text)
                except Exception as e:
                    error_message = f"The model couldn't classify this resume: {e}"

        if text.strip() and not error_message:
            render_html('<div class="spacer"></div>')
            c1, c2 = st.columns(2)

            with c1:
                render_html(
                    f"""
                    <div class="stat">
                        <div class="n">{len(text.split()):,}</div>
                        <div class="l">Words found</div>
                    </div>
                    """
                )
            with c2:
                ext = escape(uploaded_file.name.rsplit(".", 1)[-1].upper())
                render_html(
                    f"""
                    <div class="stat">
                        <div class="n">{ext}</div>
                        <div class="l">File type</div>
                    </div>
                    """
                )

            render_html('<div class="spacer"></div>')
            with st.expander("Preview extracted text"):
                preview = text[:3000] + ("..." if len(text) > 3000 else "")
                st.text(preview)

# ---------------------------------------------------------------
# Right column: result
# ---------------------------------------------------------------
with right:
    if not uploaded_file:
        render_html(
            """
            <div class="panel">
                <h3>How it works</h3>
                <p class="hint">
                    1. Upload your resume as a PDF, Word file, or text file.<br>
                    2. We pull out the text and run it through the classifier.<br>
                    3. You get the best-matching job category and how confident the model is.
                </p>
                <div class="spacer"></div>
                <p class="hint">Your file is processed in this session only.</p>
            </div>
            """
        )

    elif error_message:
        st.error(error_message)

    elif not text.strip():
        st.error(
            "We couldn't find any text in this file. If it's a scanned "
            "document, upload a text-based PDF or a DOCX instead."
        )

    elif label is not None:
        confidence_html = ""
        if top and top[0][0] == label:
            confidence_html = (
                f'<div class="confidence">Model confidence: {top[0][1] * 100:.0f}%</div>'
            )

        render_html(
            f"""
            <div class="result">
                <div class="tab">Best match</div>
                <div class="category">{escape(label)}</div>
                {confidence_html}
            </div>
            """
        )

        # Only show categories the model gives at least 1% to
        shown = [(c, p) for c, p in top if p >= 0.01]

        if len(shown) > 1:
            rows = "".join(
                f'<div class="bar-row">'
                f'<div class="bar-label"><span>{escape(c)}</span><span>{p * 100:.0f}%</span></div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{p * 100:.0f}%"></div></div>'
                f"</div>"
                for c, p in shown
            )
            render_html('<div class="section-title">Closest categories</div>')
            render_html(f'<div class="panel">{rows}</div>')
