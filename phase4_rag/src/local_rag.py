"""Local extractive RAG engine shared by the terminal and the web interface.

An answer goes through two checks:

1. Retrieval: the best TF-IDF cosine score must reach the refusal threshold
   (0.16 by default). Documents with a zero score are never used, and a
   question that shares no term with the corpus vocabulary returns nothing.
2. Support: the passages kept must cover enough of the question's content
   terms (0.6 by default). A passage can match the topic of a question
   ("CamemBERT", "Allocine") without containing the detail asked for ("how
   many parameters"). In that case the engine reports "passage found, no
   supported answer" instead of answering.

The support check is lexical. It catches part of the near-scope questions
without an answer, not all of them: see reports/rag_refusal_metrics.json.
"""

from collections.abc import Mapping
import re
import unicodedata

import faiss
import numpy as np

from .corpus import DOCUMENTS_BY_ID
from .lexical import STOP_WORDS_FR, build_lexical_vectorizer


DEFAULT_THRESHOLD = 0.16
DEFAULT_MIN_COVERAGE = 0.6

ANSWERED = "answered"
PASSAGE_WITHOUT_ANSWER = "passage_without_answer"
NO_PASSAGE = "no_passage"

REFUSAL_MESSAGE = (
    "Je ne trouve pas assez d'information dans le corpus pour repondre "
    "correctement."
)
UNSUPPORTED_MESSAGE = (
    "Le corpus contient un passage sur ce sujet, mais il ne repond pas a la "
    "question posee. Termes absents : {missing}."
)

# Generic French words that carry no content in a question: interrogatives,
# auxiliary and modal verbs, pronouns and connectors. They are ignored when
# measuring how much of the question the passages cover.
GENERIC_QUESTION_WORDS = frozenset(STOP_WORDS_FR) | frozenset(
    """
    combien quel quels quelle quelles quoi pourquoi comment quand lorsque
    lorsqu ou qui que qu est sont etre ete etait a ont avoir avait fait font
    faire faut falloir peut peuvent pouvoir doit doivent devoir sert servent
    servir il ils elle elles on l d s n y t ce cette ces cet c sa ses son leur
    leurs se ne pas plus moins bien tres encore aussi entre deux par avec
    sans dans pendant apres avant contre chez vers sous mot mots projet cas
    type certain certains certaines
    """.split()
)
# Five-character prefixes act as a light stemmer ("gradients" ~ "gradient",
# "entraine" ~ "entrainement").
STEM_LENGTH = 5
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _normalise(text: str) -> str:
    stripped = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return stripped.lower()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9@]+", _normalise(text))


def question_terms(question: str) -> list[str]:
    """Content terms of a question, without generic question words."""
    terms = []
    for token in _tokens(question):
        if len(token) > 1 and token not in GENERIC_QUESTION_WORDS and token not in terms:
            terms.append(token)
    return terms


def _stems(text: str) -> set[str]:
    return {token[:STEM_LENGTH] for token in _tokens(text)}


def support_check(question: str, passages: list[str]) -> tuple[float, list[str]]:
    """Share of the question's content terms found in the passages, and the
    terms that are missing."""
    terms = question_terms(question)
    if not terms:
        return 0.0, []
    available = set().union(*(_stems(passage) for passage in passages)) if passages else set()
    missing = [term for term in terms if term[:STEM_LENGTH] not in available]
    return 1 - len(missing) / len(terms), missing


def select_sentences(question: str, document: str) -> list[str]:
    """Sentences of a document that contain at least one question term."""
    wanted = {term[:STEM_LENGTH] for term in question_terms(question)}
    sentences = [part.strip() for part in _SENTENCE_END.split(document) if part.strip()]
    return [sentence for sentence in sentences if _stems(sentence) & wanted]


def build_extractive_answer(
    results: list[dict],
    threshold: float = DEFAULT_THRESHOLD,
    question: str | None = None,
) -> str:
    """Builds an answer from already ranked results.

    With a question, only the sentences that contain one of its terms are
    kept; without one, the retained documents are joined as they are.
    """
    retained = [result for result in results if result["score"] >= threshold > 0]
    if not retained:
        return REFUSAL_MESSAGE

    passages = []
    for result in retained:
        if question is None:
            passages.append(result["document"])
        else:
            passages.extend(select_sentences(question, result["document"]))
    if not passages:
        return REFUSAL_MESSAGE
    return "D'apres le corpus : " + " ".join(passages)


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
        """Returns the best-ranked documents with a positive lexical score.

        A question with no term known to the corpus gives a zero vector: it
        returns no document rather than documents with a zero score.
        """
        if k < 1:
            raise ValueError("k must be greater than or equal to 1.")
        if not question.strip():
            return []

        question_vector = (
            self.vectorizer.transform([question]).toarray().astype("float32")
        )
        if not np.any(question_vector):
            return []
        faiss.normalize_L2(question_vector)

        result_count = min(k, len(self.documents))
        scores, indices = self.index.search(question_vector, result_count)

        return [
            {
                "source": self.document_ids[index],
                "score": float(score),
                "document": self.documents[index],
            }
            for score, index in zip(scores[0], indices[0])
            if index >= 0 and score > 0
        ]

    def repondre(
        self,
        question: str,
        k: int = 3,
        seuil_score: float = DEFAULT_THRESHOLD,
        min_coverage: float = DEFAULT_MIN_COVERAGE,
    ) -> dict:
        """Builds an extractive answer, or refuses if the corpus is not enough.

        Returns the answer text, the ranked documents, the status
        (answered, passage_without_answer or no_passage), the best score, the
        share of question terms covered by the passages, the missing terms
        and the sources actually used in the answer.
        """
        if seuil_score <= 0:
            raise ValueError("The refusal threshold must be strictly positive.")
        if not 0 <= min_coverage <= 1:
            raise ValueError("The minimum coverage must be between 0 and 1.")

        results = self.rechercher(question, k=k)
        best_score = results[0]["score"] if results else 0.0
        retained = [result for result in results if result["score"] >= seuil_score]

        used = [
            result for result in retained
            if select_sentences(question, result["document"])
        ]
        coverage, missing = support_check(
            question, [result["document"] for result in used]
        )

        if not retained:
            status, answer = NO_PASSAGE, REFUSAL_MESSAGE
        elif not used or coverage < min_coverage:
            status = PASSAGE_WITHOUT_ANSWER
            answer = UNSUPPORTED_MESSAGE.format(missing=", ".join(missing) or "-")
        else:
            status = ANSWERED
            answer = build_extractive_answer(used, threshold=seuil_score, question=question)

        return {
            "reponse": answer,
            "documents": results,
            "status": status,
            "refused": status != ANSWERED,
            "best_score": best_score,
            "coverage": round(coverage, 4),
            "missing_terms": missing,
            "used_sources": [result["source"] for result in used] if status == ANSWERED else [],
        }


def build_default_rag() -> LocalRAG:
    """Builds the engine with the project's teaching corpus."""
    return LocalRAG(DOCUMENTS_BY_ID)
