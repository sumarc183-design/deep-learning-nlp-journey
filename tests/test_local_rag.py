import pytest

from phase4_rag.src.local_rag import LocalRAG, build_default_rag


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
    assert "pas assez d'information" in result["reponse"]


def test_local_rag_answer_only_uses_sources_above_threshold():
    rag = build_default_rag()

    result = rag.repondre(
        "Que combine le Retrieval-Augmented Generation pour produire une reponse ?",
        k=3,
        seuil_score=0.16,
    )

    assert result["refused"] is False
    assert result["documents"][0]["source"] == "rag"
    assert "Le RAG" in result["reponse"]
    assert "sur-apprentissage" not in result["reponse"]


def test_local_rag_clamps_k_to_the_corpus_size():
    rag = LocalRAG({"one": "Un document sur les reseaux de neurones."})

    results = rag.rechercher("reseaux de neurones", k=5)

    assert len(results) == 1
    assert results[0]["source"] == "one"


def test_local_rag_rejects_invalid_k():
    rag = build_default_rag()

    with pytest.raises(ValueError, match="k"):
        rag.rechercher("attention", k=0)
