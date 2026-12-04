"""Lexical configuration shared by the local RAG demos."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


STOP_WORDS_FR = [
    "a", "au", "aux", "avec", "ce", "ces", "comment", "dans", "de",
    "des", "du", "elle", "en", "est", "et", "il", "la", "le", "les",
    "peut", "pour", "qu", "que", "quel", "quelle", "qui", "se", "son",
    "sur", "un", "une",
]


def build_lexical_vectorizer() -> FeatureUnion:
    """Combines words and character n-grams with NFKD normalisation."""
    return FeatureUnion([
        (
            "words",
            TfidfVectorizer(
                stop_words=STOP_WORDS_FR,
                strip_accents="unicode",
                ngram_range=(1, 2),
            ),
        ),
        (
            "characters",
            TfidfVectorizer(
                analyzer="char_wb",
                strip_accents="unicode",
                ngram_range=(3, 5),
            ),
        ),
    ])


def environment() -> dict:
    """Versions that the lexical metrics depend on, stored in the reports."""
    from importlib.metadata import version
    import platform

    return {
        "python": platform.python_version(),
        **{name: version(name) for name in ("numpy", "scikit-learn", "faiss-cpu")},
    }
