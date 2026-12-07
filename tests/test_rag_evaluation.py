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

    result = evaluation.evaluate(threshold=0.16)
    summary = result["summary"]

    assert summary["in_scope_count"] == 24
    assert summary["out_of_scope_count"] == 10
    assert summary["calibrated_min_coverage"] == 0.6
    assert summary["in_scope_acceptance_rate"] >= 0.9
    assert summary["out_of_scope_refusal_rate"] == 1.0


def test_hard_questions_are_split_and_measured_on_the_test_half(load_script):
    evaluation = load_script("phase4_rag/evaluate_refusal.py")

    hard = evaluation.evaluate(threshold=0.16)["hard_questions"]
    test = hard["by_split"]["test"]
    before = hard["test_without_support_check"]

    assert test["answerable_count"] == 9
    assert test["unanswerable_count"] == 12
    # The support check refuses part of the near-scope questions that the
    # score threshold alone accepted, at the cost of few valid questions.
    assert before["refusal_rate"] == 0.0
    assert test["refusal_rate"] >= 0.5
    assert test["acceptance_rate"] >= 0.85


def test_fresh_questions_are_measured_but_never_used_for_calibration(load_script):
    evaluation = load_script("phase4_rag/evaluate_refusal.py")
    questions = evaluation.load_questions()
    fresh = [question for question in questions if question["split"] == "fresh"]
    others = [question for question in questions if question["split"] != "fresh"]

    assert len(fresh) == 36
    assert not {q["question"] for q in fresh} & {q["question"] for q in others}
    assert evaluation.calibrate_min_coverage(questions, 0.16) == (
        evaluation.calibrate_min_coverage(others, 0.16)
    )
