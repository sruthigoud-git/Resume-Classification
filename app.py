
import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import PyPDF2
import docx

# NLP preprocessing
nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def preprocess_resume(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    words = [word for word in words if word not in stop_words]
    stemmed_words = [stemmer.stem(word) for word in words]
    return ' '.join(stemmed_words)

def preprocess_documents(texts):
    return [preprocess_resume(text) for text in texts]

# Load trained model
model = joblib.load("resume_classifier.pkl")

# Website interface
st.title("AI Resume Classification System")

st.write("Upload your resume to predict its job category.")

uploaded_file = st.file_uploader(
    "Upload your Resume",
    type=["pdf", "docx", "txt"]
)

if uploaded_file:
    text = ""

    if uploaded_file.name.endswith(".pdf"):
        reader = PyPDF2.PdfReader(uploaded_file)
        for page in reader.pages:
            text += page.extract_text() or ""

    elif uploaded_file.name.endswith(".docx"):
        document = docx.Document(uploaded_file)
        text = "\n".join(
            p.text for p in document.paragraphs
        )

    elif uploaded_file.name.endswith(".txt"):
        text = uploaded_file.read().decode("utf-8")

    if text.strip():
        prediction = model.predict([text])

        st.success("Resume classified successfully!")
        st.subheader("Predicted Resume Category")
        st.write(prediction[0])
    else:
        st.error("Could not extract resume text.")
