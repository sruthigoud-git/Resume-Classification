import streamlit as st
import joblib
import re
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
# NLP preprocessing (kept as-is so the saved model still loads)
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
# Styling
# ---------------------------------------------------------------
st.markdown(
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

    h1, h2, h3, .display {
        font-family: 'Bricolage Grotesque', sans-serif !important;
        color: var(--ink);
        letter-spacing: -0.02em;
    }

    .hero h1 { font-size: 2.8rem; font-weight: 800; margin: 0 0 .4rem 0; line-height: 1.1; }
    .hero p  { font-size: 1.05rem; color: var(--muted); max-width: 560px; margin: 0 0 1.8rem 0; }

    .panel {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1.4rem 1.5rem;
    }

    /* The result "tab": the one memorable element on the page */
    .result {
        background: var(--ink);
        color: #fff;
        border-radius: 14px 14px 14px 0;
        padding: 1.6rem 1.8rem 1.8rem 1.8rem;
        position: relative;
        margin-top: 1.6rem;
    }
    .result .tab {
        position: absolute;
        top: -1.6rem; left: 0;
        background: var(--ink);
        color: #fff;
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
    }
    .result .confidence { color: #b9c6e4; margin-top: .4rem; font-size: .95rem; }

    .bar-row { margin: .75rem 0 0 0; }
    .bar-label { display: flex; justify-content: space-between; font-size: .88rem; margin-bottom: .25rem; }
    .bar-track { background: var(--accent-soft); border-radius: 99px; height: 8px; overflow: hidden; }
    .bar-fill  { background: var(--accent); height: 100%; border-radius: 99px; }

    .stat { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: .8rem 1rem; }
    .stat .n { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.5rem; font-weight: 700; }
    .stat .l { color: var(--muted); font-size: .82rem; }

    .hint { color: var(--muted); font-size: .95rem; line-height: 1.6; }
    .hint b { color: var(--ink); }

    [data-testid="stFileUploader"] section {
        background: var(--card);
        border: 1.5px dashed var(--accent);
        border-radius: 14px;
        padding: 1.4rem;
    }
    [data-testid="stFileUploader"] button {
        background: var(--accent); color: #fff; border: none; border-radius: 8px;
    }
    .stButton > button {
        background: var(--accent); color: #fff; border: none;
        border-radius: 10px; font-weight: 600; padding: .6rem 1.4rem;
    }
    .stButton > button:hover { background: #1e40af; color: #fff; }
    .stButton > button:focus-visible,
    [data-testid="stFileUploader"] button:focus-visible { outline: 3px solid #93b4ff; outline-offset: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def extract_text(file):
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
# Header
# ---------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>Find out which job category your resume fits</h1>
        <p>Upload a resume and the model will tell you the role it matches best,
        along with the next closest options.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([5, 6], gap="large")

# ---------------------------------------------------------------
# Left: upload
# ---------------------------------------------------------------
with left:
    uploaded_file = st.file_uploader(
        "Drop your resume here",
        type=["pdf", "docx", "txt"],
        help="Supported formats: PDF, DOCX, TXT",
    )

    st.markdown(
        """
        <p class="hint">
        <b>Tip:</b> Text-based PDFs work best. Scanned images of a resume
        can't be read, so export a fresh PDF from Word or Google Docs if
        extraction fails.
        </p>
        """,
        unsafe_allow_html=True,
    )

    text = ""
    if uploaded_file:
        with st.spinner("Reading your resume..."):
            try:
                text = extract_text(uploaded_file)
            except Exception as e:
                st.error(f"Couldn't open this file: {e}")

        if text.strip():
            c1, c2 = st.columns(2)
            c1.markdown(
                f'<div class="stat"><div class="n">{len(text.split()):,}</div>'
                f'<div class="l">Words found</div></div>',
                unsafe_allow_html=True,
            )
            ext = uploaded_file.name.rsplit(".", 1)[-1].upper()
            c2.markdown(
                f'<div class="stat"><div class="n">{ext}</div>'
                f'<div class="l">File type</div></div>',
                unsafe_allow_html=True,
            )
            with st.expander("Preview extracted text"):
                st.text(text[:3000] + ("..." if len(text) > 3000 else ""))

# ---------------------------------------------------------------
# Right: result
# ---------------------------------------------------------------
with right:
    if not uploaded_file:
        st.markdown(
            """
            <div class="panel">
                <h3 style="margin-top:0">How it works</h3>
                <p class="hint">
                1. Upload your resume as a PDF, Word file, or text file.<br>
                2. We pull out the text and run it through the classifier.<br>
                3. You get the best-matching job category and how confident
                the model is.
                </p>
                <p class="hint" style="margin-bottom:0">Your file is processed in this session only.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elif not text.strip():
        st.error(
            "We couldn't find any text in this file. If it's a scanned "
            "document, upload a text-based PDF or a DOCX instead."
        )

    else:
        analyze = st.button("Classify resume")

        if analyze:
            with st.spinner("Classifying..."):
                prediction = model.predict([text])
                label = str(prediction[0])
                top = top_predictions(model, text)

            confidence_line = ""
            if top and top[0][0] == label:
                confidence_line = (
                    f'<div class="confidence">Model confidence: {top[0][1]*100:.0f}%</div>'
                )

            st.markdown(
                f"""
                <div class="result">
                    <div class="tab">Best match</div>
                    <div class="category">{label}</div>
                    {confidence_line}
                </div>
                """,
                unsafe_allow_html=True,
            )

            if len(top) > 1:
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("#### Closest categories")
                bars = ""
                for cls, p in top:
                    bars += f"""
                    <div class="bar-row">
                        <div class="bar-label"><span>{cls}</span><span>{p*100:.0f}%</span></div>
                        <div class="bar-track"><div class="bar-fill" style="width:{p*100:.0f}%"></div></div>
                    </div>
                    """
                st.markdown(f'<div class="panel">{bars}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                """
                <div class="panel">
                    <h3 style="margin-top:0">Ready to go</h3>
                    <p class="hint" style="margin-bottom:0">
                    Your resume is loaded. Select <b>Classify resume</b> to see the result.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
