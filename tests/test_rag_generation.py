"""The optional generative pipeline, tested without an API key (stub LLM)."""


def _pipeline(load_script):
    return load_script("phase4_rag/src/02_rag_pipeline.py")


def test_refused_question_never_calls_the_llm(load_script):
    pipeline = _pipeline(load_script)
    calls = []

    result = pipeline.repondre_avec_rag(
        "Quel est le prix du Bitcoin aujourd'hui ?", generate=calls.append
    )

    assert result["status"] == "no_passage"
    assert calls == []


def test_cited_answer_is_returned(load_script):
    pipeline = _pipeline(load_script)

    result = pipeline.repondre_avec_rag(
        "Comment un LSTM conserve-t-il l'ordre des mots d'une sequence ?",
        generate=lambda prompt: "Le LSTM lit la sequence mot par mot avec un etat cache [Document 1].",
    )

    assert result["status"] == "answered"
    assert "lstm" in result["sources"]


def test_answer_without_valid_citations_is_withheld(load_script):
    pipeline = _pipeline(load_script)

    result = pipeline.repondre_avec_rag(
        "Comment un LSTM conserve-t-il l'ordre des mots d'une sequence ?",
        generate=lambda prompt: "Le LSTM utilise une attention multi-tetes [Document 7]. Il est rapide.",
    )

    assert result["status"] == "withheld"
    assert "[7]" in result["reponse"]
    assert "without a citation" in result["reponse"]


def test_prompt_is_printed_only_on_request(load_script, capsys):
    pipeline = _pipeline(load_script)
    answer = lambda prompt: pipeline.NO_INFORMATION  # noqa: E731

    pipeline.repondre_avec_rag("Comment un LSTM conserve-t-il l'ordre des mots ?", generate=answer)
    assert "Prompt sent" not in capsys.readouterr().out

    pipeline.repondre_avec_rag(
        "Comment un LSTM conserve-t-il l'ordre des mots ?", generate=answer, show_prompt=True
    )
    assert "Prompt sent" in capsys.readouterr().out


def test_citation_check_covers_the_form_not_the_truth(load_script):
    """Known limit, stated in the documentation: a false sentence with a valid
    citation passes."""
    pipeline = _pipeline(load_script)

    assert pipeline.verifier_citations("La tour Eiffel mesure 12 metres [Document 1].", 1) == []
