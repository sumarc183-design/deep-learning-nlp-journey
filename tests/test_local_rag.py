import pytest

from phase4_rag.src.local_rag import (
    ANSWERED,
    NO_PASSAGE,
    PASSAGE_WITHOUT_ANSWER,
    LocalRAG,
    build_default_rag,
    build_extractive_answer,
    question_terms,
)


def test_local_rag_returns_ranked_sources():
    rag = build_default_rag()

    results = rag.rechercher("Comment fonctionne le mecanisme d'attention ?", k=3)

    assert len(results) == 3
    assert results[0]["source"] == "attention"
    assert results[0]["score"] >= results[1]["score"]


def test_local_rag_refuses_a_question_outside_the_corpus():
    rag = build_default_rag()

    result = rag.repondre("Quel est le prix du Bitcoin aujourd'hui ?")

    assert result["refused"] is True
    assert result["status"] == NO_PASSAGE
    assert "pas assez d'information" in result["reponse"]


def test_local_rag_answer_only_uses_sources_above_threshold():
    rag = build_default_rag()

    result = rag.repondre(
        "Que combine le Retrieval-Augmented Generation pour produire une reponse ?",
        k=3,
        seuil_score=0.16,
    )

    assert result["refused"] is False
    assert result["status"] == ANSWERED
    assert result["documents"][0]["source"] == "rag"
    assert result["used_sources"] == ["rag"]
    assert "Le RAG" in result["reponse"]
    assert "sur-apprentissage" not in result["reponse"]


def test_question_without_known_term_returns_no_document():
    rag = build_default_rag()

    assert rag.rechercher("zzzz qqqq", k=3) == []
    result = rag.repondre("zzzz qqqq", seuil_score=0.01)
    assert result["status"] == NO_PASSAGE
    assert result["documents"] == []


def test_zero_score_documents_are_never_returned():
    rag = LocalRAG({
        "one": "Un document sur les reseaux de neurones.",
        "two": "Une recette de cuisine.",
    })

    results = rag.rechercher("reseaux de neurones", k=2)

    assert all(result["score"] > 0 for result in results)


def test_threshold_must_be_strictly_positive():
    rag = build_default_rag()

    with pytest.raises(ValueError, match="threshold"):
        rag.repondre("attention", seuil_score=0.0)


def test_extractive_answer_never_uses_a_zero_threshold():
    results = [{"source": "x", "score": 0.0, "document": "Texte."}]

    assert "pas assez d'information" in build_extractive_answer(results, threshold=0.0)


def test_near_scope_question_without_answer_is_not_answered():
    rag = build_default_rag()

    result = rag.repondre("Combien de parametres et quelle taille de vocabulaire a CamemBERT ?")

    assert result["best_score"] >= 0.16
    assert result["status"] == PASSAGE_WITHOUT_ANSWER
    assert result["refused"] is True
    assert "parametres" in result["missing_terms"]
    assert "Termes absents" in result["reponse"]


def test_question_needing_two_sources_uses_both():
    rag = build_default_rag()

    result = rag.repondre(
        "Quelle accuracy obtiennent la regression logistique avec 5000 avis "
        "et CamemBERT avec 200 avis sur Allocine ?"
    )

    assert result["status"] == ANSWERED
    assert set(result["used_sources"]) == {"bow_allocine", "camembert_comparison"}


def test_answer_keeps_only_sentences_with_question_terms():
    rag = LocalRAG({
        "doc": "Le LSTM lit une sequence mot par mot. La recette demande du chocolat.",
    })

    result = rag.repondre("Comment le LSTM lit-il une sequence ?", seuil_score=0.05)

    assert result["status"] == ANSWERED
    assert "LSTM" in result["reponse"]
    assert "chocolat" not in result["reponse"]


def test_question_terms_ignore_generic_question_words():
    assert question_terms("Combien de couches cachees comporte le reseau ?") == [
        "couches", "cachees", "comporte", "reseau",
    ]


def test_local_rag_clamps_k_to_the_corpus_size():
    rag = LocalRAG({"one": "Un document sur les reseaux de neurones."})

    results = rag.rechercher("reseaux de neurones", k=5)

    assert len(results) == 1
    assert results[0]["source"] == "one"


def test_local_rag_rejects_invalid_k():
    rag = build_default_rag()

    with pytest.raises(ValueError, match="k"):
        rag.rechercher("attention", k=0)
