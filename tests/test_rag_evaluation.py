def test_retrieval_metrics_reward_first_relevant_source(load_script):
    evaluation = load_script("phase4_rag/evaluate_retrieval.py")

    metrics = evaluation.retrieval_metrics(
        retrieved_sources=["attention", "lstm", "rag"],
        expected_sources=["attention"],
        k=3,
    )

    assert metrics == {
        "precision_at_3": 0.3333,
        "recall_at_3": 1.0,
        "reciprocal_rank": 1.0,
    }


def test_annotated_dataset_retrieves_every_expected_source(load_script):
    evaluation = load_script("phase4_rag/evaluate_retrieval.py")

    results = evaluation.evaluate(k=3)

    assert results["summary"]["question_count"] == 24
    assert results["summary"]["mean_recall_at_3"] == 1.0
    assert results["summary"]["mrr"] == 1.0


def test_refusal_evaluation_separates_known_and_unknown_questions(load_script):
    evaluation = load_script("phase4_rag/evaluate_refusal.py")

    summary = evaluation.evaluate(threshold=0.16)["summary"]

    assert summary["in_scope_count"] == 24
    assert summary["out_of_scope_count"] == 10
    assert summary["in_scope_acceptance_rate"] == 1.0
    assert summary["out_of_scope_refusal_rate"] == 1.0
    assert summary["balanced_accuracy"] == 1.0
