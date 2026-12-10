import re
import traceback
import numpy as np
import streamlit as st
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


class WebDocumentAI:
    def __init__(self, uploaded_file):
        self.file = uploaded_file
        self.raw_text = self._extract_text()
        self.sentences = self._split_sentences()
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2000)
        self.tfidf_matrix = self._train_ai()

    def _extract_text(self):
        if self.file is None:
            raise ValueError("No file was uploaded.")

        filename = self.file.name.lower()
        text = ""

        try:
            if filename.endswith(".pdf"):
                reader = PdfReader(self.file)
                if len(reader.pages) == 0:
                    raise ValueError("The uploaded PDF has 0 pages.")
                for page in reader.pages:
                    content = page.extract_text()
                    if content:
                        text += content + " "

            elif filename.endswith(".docx"):
                doc = Document(self.file)
                for para in doc.paragraphs:
                    if para.text:
                        text += para.text + " "

            elif filename.endswith(".txt"):
                raw_bytes = self.file.read()
                try:
                    text = raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    text = raw_bytes.decode("latin-1", errors="ignore")
            else:
                raise ValueError("Unsupported file format. Please upload a .pdf, .docx, or .txt file.")

        except Exception as e:
            raise RuntimeError(f"Failed to read file contents: {str(e)}")

        cleaned_text = re.sub(r"\s+", " ", text).strip()
        if not cleaned_text:
            raise ValueError("No readable text found. If this is a scanned image PDF, text cannot be extracted.")
        return cleaned_text

    def _split_sentences(self):
        raw_sentences = re.split(r"(?<=[.!?])\s+", self.raw_text)
        valid_sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 20]
        if len(valid_sentences) < 2:
            raise ValueError("Document is too short. Please upload a document with at least 2 full sentences.")
        return valid_sentences

    def _train_ai(self):
        try:
            return self.vectorizer.fit_transform(self.sentences)
        except ValueError:
            raise ValueError("Document contains only common stop words and cannot be analysed.")

    def get_summary(self, num_sentences=4):
        num_sentences = min(num_sentences, len(self.sentences))
        max_components = min(3, len(self.sentences) - 1, self.tfidf_matrix.shape[1] - 1)

        if max_components >= 1:
            svd = TruncatedSVD(n_components=max_components, random_state=42)
            svd_matrix = svd.fit_transform(self.tfidf_matrix)
            scores = np.linalg.norm(svd_matrix, axis=1)
        else:
            scores = np.asarray(self.tfidf_matrix.sum(axis=1)).ravel()

        top_indices = sorted(scores.argsort()[::-1][:num_sentences])
        return [self.sentences[i] for i in top_indices]

    def get_key_concepts(self, top_n=8):
        feature_names = np.array(self.vectorizer.get_feature_names_out())
        if len(feature_names) == 0:
            return ["No key concepts detected"]
        scores = np.asarray(self.tfidf_matrix.sum(axis=0)).ravel()
        top_indices = scores.argsort()[::-1][:min(top_n, len(feature_names))]
        return list(feature_names[top_indices])

    def analyze_tone(self):
        positive_words = {"growth", "success", "benefit", "improve", "strong", "positive", "gain", "effective", "clear", "opportunity", "best", "achieve", "support"}
        negative_words = {"risk", "fail", "loss", "problem", "issue", "decline", "weak", "negative", "threat", "delay", "error", "difficult", "cost", "concern"}

        words = set(re.findall(r"\b[a-z]+\b", self.raw_text.lower()))
        pos_count = len(words.intersection(positive_words))
        neg_count = len(words.intersection(negative_words))

        if pos_count > neg_count:
            return "Constructive / Positive"
        elif neg_count > pos_count:
            return "Cautionary / Risk-Focused"
        return "Neutral / Analytical"

    def ask_question(self, query, top_k=3):
        if not query or not query.strip():
            return []
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).ravel()
        best_indices = similarities.argsort()[::-1][:top_k]

        answers = []
        for idx in best_indices:
            if similarities[idx] > 0.05:
                answers.append((self.sentences[idx], round(float(similarities[idx]) * 100, 1)))
        return answers


# --- Browser Web Interface ---
st.set_page_config(page_title="Local AI Document Analyser", page_icon="🤖", layout="centered")

st.title("🤖 AI Document Analyser")
st.write("Upload any **PDF**, **Word (.docx)**, or **Text (.txt)** file to extract key themes, summaries, and ask questions—100% locally.")

uploaded_file = st.file_uploader("Drag and drop your document here", type=["pdf", "docx", "txt"])

if uploaded_file is not None:
    try:
        with st.spinner("Training local AI model on your document..."):
            ai = WebDocumentAI(uploaded_file)

        words = len(ai.raw_text.split())
        read_time = max(1, round(words / 200))
        col1, col2, col3 = st.columns(3)
        col1.metric("Word Count", f"{words:,}")
        col2.metric("Read Time", f"~{read_time} min")
        col3.metric("AI Detected Tone", ai.analyze_tone())

        st.subheader("🔑 Key Concepts")
        st.info(", ".join(ai.get_key_concepts(8)))

        st.subheader("📝 AI Executive Summary")
        for idx, sentence in enumerate(ai.get_summary(4), 1):
            st.markdown(f"**{idx}.** {sentence}")

        st.divider()

        st.subheader("💬 Ask Your Document a Question")
        user_query = st.text_input("Type your question below and press Enter:")
        if user_query:
            matches = ai.ask_question(user_query)
            if matches:
                for text, score in matches:
                    st.success(f"**[{score}% Match]** {text}")
            else:
                st.warning("No strong match found in the document for that question.")

    except ValueError as ve:
        st.warning(f"⚠️ Document Notice: {ve}")
    except RuntimeError as re_err:
        st.error(f"❌ File Error: {re_err}")
    except Exception as e:
        st.error(f"❌ Unexpected Error: {e}")
        with st.expander("View Technical Details"):
            st.code(traceback.format_exc())
