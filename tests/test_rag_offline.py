def test_rag_retrieves_attention_document(load_script):
    rag = load_script("phase4_rag/exercices/01_rag_sans_cle_api.py")

    results = rag.rechercher("Comment fonctionne le mécanisme d'attention ?", k=2)

    assert len(results) == 2
    assert "attention" in results[0]["document"].lower()
    assert results[0]["score"] >= results[1]["score"]


def test_rag_refuses_question_outside_corpus(load_script):
    rag = load_script("phase4_rag/exercices/01_rag_sans_cle_api.py")
    results = rag.rechercher("Quel est le prix du Bitcoin aujourd'hui ?", k=2)

    answer = rag.generer_reponse_sans_llm(results)

    assert "pas assez d'information" in answer


def test_rag_refuses_when_no_document_is_available(load_script):
    rag = load_script("phase4_rag/exercices/01_rag_sans_cle_api.py")

    answer = rag.generer_reponse_sans_llm([])

    assert "pas assez d'information" in answer


def test_rag_prompt_contains_question_and_numbered_sources(load_script):
    rag = load_script("phase4_rag/exercices/01_rag_sans_cle_api.py")
    documents = rag.rechercher("Qu'est-ce que le RAG ?", k=2)

    prompt = rag.construire_prompt("Qu'est-ce que le RAG ?", documents)

    assert "[Document 1]" in prompt
    assert "[Document 2]" in prompt
    assert "Question : Qu'est-ce que le RAG ?" in prompt
