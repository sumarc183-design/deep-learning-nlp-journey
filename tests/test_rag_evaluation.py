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
    assert results["summary"]["mrr"] >= 0.9
