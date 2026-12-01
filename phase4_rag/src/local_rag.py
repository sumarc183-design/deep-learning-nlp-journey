"""Local extractive RAG engine shared by the terminal and the web interface."""

from collections.abc import Mapping

import faiss

from .corpus import DOCUMENTS_BY_ID
from .lexical import build_lexical_vectorizer


REFUSAL_MESSAGE = (
    "Je ne trouve pas assez d'information dans le corpus pour repondre "
    "correctement."
)


def build_extractive_answer(results: list[dict], threshold: float = 0.16) -> str:
    """Builds an answer from already ranked results."""
    if not results or results[0]["score"] < threshold:
        return REFUSAL_MESSAGE

    useful_documents = [
        result["document"]
        for result in results
        if result["score"] >= threshold
    ]
    return "D'apres le corpus : " + " ".join(useful_documents)


class LocalRAG:
    """TF-IDF + FAISS search and extractive answer with no generative model."""

    def __init__(self, documents_by_id: Mapping[str, str]):
        if not documents_by_id:
            raise ValueError("The corpus must contain at least one document.")

        self.document_ids = list(documents_by_id)
        self.documents = list(documents_by_id.values())
        self.vectorizer = build_lexical_vectorizer()
        self.document_vectors = (
            self.vectorizer.fit_transform(self.documents).toarray().astype("float32")
        )
        faiss.normalize_L2(self.document_vectors)

        self.index = faiss.IndexFlatIP(self.document_vectors.shape[1])
        self.index.add(self.document_vectors)

    def rechercher(self, question: str, k: int = 3) -> list[dict]:
        """Returns the best-ranked documents and their lexical score."""
        if not question.strip():
            return []
        if k < 1:
            raise ValueError("k must be greater than or equal to 1.")

        result_count = min(k, len(self.documents))
        question_vector = (
            self.vectorizer.transform([question]).toarray().astype("float32")
        )
        faiss.normalize_L2(question_vector)
        scores, indices = self.index.search(question_vector, result_count)

        return [
            {
                "source": self.document_ids[index],
                "score": float(score),
                "document": self.documents[index],
            }
            for score, index in zip(scores[0], indices[0])
        ]

    def repondre(
        self,
        question: str,
        k: int = 3,
        seuil_score: float = 0.16,
    ) -> dict:
        """Builds an extractive answer, or refuses if the corpus is not enough."""
        results = self.rechercher(question, k=k)
        best_score = results[0]["score"] if results else 0.0
        refused = not results or best_score < seuil_score

        answer = build_extractive_answer(results, threshold=seuil_score)

        return {
            "reponse": answer,
            "documents": results,
            "refused": refused,
            "best_score": best_score,
        }


def build_default_rag() -> LocalRAG:
    """Builds the engine with the project's teaching corpus."""
    return LocalRAG(DOCUMENTS_BY_ID)
