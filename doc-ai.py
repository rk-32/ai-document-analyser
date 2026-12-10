import os
import re
import sys
import numpy as np
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


class LocalDocumentAI:
    def __init__(self, file_path):
        self.file_path = file_path
        self.raw_text = self._extract_text()
        self.sentences = self._split_sentences()
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=2000)
        self.tfidf_matrix = self._train_ai()

    def _extract_text(self):
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File '{self.file_path}' not found. Drag a PDF, DOCX, or TXT file into your folder first.")

        ext = os.path.splitext(self.file_path)[1].lower()
        text = ""

        try:
            if ext == ".pdf":
                reader = PdfReader(self.file_path)
                for page in reader.pages:
                    content = page.extract_text()
                    if content:
                        text += content + " "
            elif ext == ".docx":
                doc = Document(self.file_path)
                for para in doc.paragraphs:
                    if para.text:
                        text += para.text + " "
            elif ext == ".txt":
                with open(self.file_path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
            else:
                raise ValueError(f"Unsupported format '{ext}'. Please use .pdf, .docx, or .txt.")
        except Exception as e:
            raise RuntimeError(f"Error reading '{self.file_path}': {e}")

        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            raise ValueError("No readable text found inside the file (it may be an empty or scanned image file).")
        return cleaned

    def _split_sentences(self):
        raw_sentences = re.split(r"(?<=[.!?])\s+", self.raw_text)
        valid = [s.strip() for s in raw_sentences if len(s.strip()) > 20]
        if len(valid) < 2:
            raise ValueError("Document is too short. Needs at least 2 full sentences for AI analysis.")
        return valid

    def _train_ai(self):
        try:
            return self.vectorizer.fit_transform(self.sentences)
        except ValueError:
            raise ValueError("Document contains no valid keywords to analyse.")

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
            return ["None"]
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
            return f"Constructive / Positive (+{pos_count} / -{neg_count})"
        elif neg_count > pos_count:
            return f"Cautionary / Risk-Focused (+{pos_count} / -{neg_count})"
        return f"Neutral / Analytical (+{pos_count} / -{neg_count})"

    def ask_question(self, query, top_k=2):
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).ravel()
        best_indices = similarities.argsort()[::-1][:top_k]

        answers = []
        for idx in best_indices:
            if similarities[idx] > 0.05:
                answers.append((self.sentences[idx], round(float(similarities[idx]) * 100, 1)))
        return answers

    def run_full_report(self):
        words = self.raw_text.split()
        read_time = max(1, round(len(words) / 200))

        print("=" * 60)
        print(f"🤖 LOCAL AI DOCUMENT REPORT: {os.path.basename(self.file_path)}")
        print("=" * 60)
        print(f"📊 Stats     : {len(words)} words | {len(self.sentences)} sentences | ~{read_time} min read")
        print(f"🎭 AI Tone   : {self.analyze_tone()}")
        print(f"🔑 Concepts  : {', '.join(self.get_key_concepts(8))}")
        print("\n📝 AI EXECUTIVE SUMMARY:")
        for i, sentence in enumerate(self.get_summary(4), 1):
            print(f"  {i}. {sentence}")
        print("=" * 60)


if __name__ == "__main__":
    FILE_TO_ANALYZE = "sample.pdf"

    try:
        ai = LocalDocumentAI(FILE_TO_ANALYZE)
        ai.run_full_report()

        print("\n💬 Ask the AI anything about your document (or type 'exit' to quit):")
        while True:
            try:
                user_q = input("\nYour Question > ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nClosing AI session.")
                sys.exit(0)

            if user_q.lower() in ["exit", "quit", "q"]:
                print("Closing AI session.")
                break
            if not user_q:
                continue

            results = ai.ask_question(user_q)
            if results:
                print("🤖 AI Found:")
                for match, confidence in results:
                    print(f"  • [{confidence}% match] {match}")
            else:
                print("🤖 AI: No strong match found in the document for that question.")

    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"\n⚠️ Setup / File Notice: {e}")
    except Exception as e:
        print(f"\n❌ Unexpected System Error: {e}")
