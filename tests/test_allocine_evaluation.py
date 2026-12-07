import json
from pathlib import Path

import pytest


def sample_results():
    return {
        "configuration": {
            "train_size": 200,
            "validation_size": 100,
            "test_size": 200,
            "seed": 42,
        },
        "pipelines": {
            "bow_logistic_regression": {
                "accuracy": 0.75,
                "precision_macro": 0.8,
                "recall_macro": 0.75,
                "f1_macro": 0.73,
                "confusion_matrix": [[1, 1], [0, 2]],
            },
            "camembert_classifier": {
                "validation_accuracy": 0.8,
                "accuracy": 1.0,
                "precision_macro": 1.0,
                "recall_macro": 1.0,
                "f1_macro": 1.0,
                "confusion_matrix": [[2, 0], [0, 2]],
            },
        },
    }


def test_classification_metrics_include_both_classes(load_script):
    module = load_script("phase3_transformers/exercices/allocine_evaluation.py")

    metrics = module.classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])

    assert metrics["accuracy"] == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert 0 <= metrics["f1_macro"] <= 1


def test_save_allocine_comparison_figure_writes_png(load_script):
    module = load_script("phase3_transformers/exercices/allocine_evaluation.py")
    output_path = Path(__file__).parent / ".generated_allocine_comparison.png"

    try:
        module.save_comparison_figure(sample_results(), output_path)
        assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        output_path.unlink(missing_ok=True)


def test_paired_bootstrap_difference_counts_discordant_pairs(load_script):
    evaluation = load_script("phase3_transformers/exercices/allocine_evaluation.py")

    labels = [1, 1, 0, 0, 1, 0, 1, 0]
    model_a = [1, 0, 0, 1, 1, 0, 0, 0]
    model_b = [1, 1, 0, 0, 1, 0, 1, 1]

    result = evaluation.paired_bootstrap_difference(labels, model_a, model_b, n_resamples=500)

    assert result["difference"] == 0.25
    assert result["only_a_correct"] == 1
    assert result["only_b_correct"] == 3
    assert result["ci95_low"] <= 0.25 <= result["ci95_high"]


def test_stored_run_is_reused_only_with_the_same_configuration(load_script, tmp_path):
    module = load_script("phase3_transformers/exercices/allocine_evaluation.py")
    identity = {"epochs": 3, "train_rows_sha256": module.rows_fingerprint([4, 2])}
    path = tmp_path / "train2_seed1.json"
    assert module.load_compatible_run(path, identity) is None

    path.write_text(json.dumps({"identity": identity, "train_rows": [4, 2]}), encoding="utf-8")
    assert module.load_compatible_run(path, identity)["train_rows"] == [4, 2]
    with pytest.raises(ValueError, match="epochs"):
        module.load_compatible_run(path, {**identity, "epochs": 5})

    path.write_text(json.dumps({"identity": identity, "train_rows": [2, 4]}), encoding="utf-8")
    with pytest.raises(ValueError, match="train_rows"):
        module.load_compatible_run(path, identity)

    path.write_text(json.dumps({"train_rows": [4, 2]}), encoding="utf-8")  # no identity recorded
    with pytest.raises(ValueError, match="another configuration"):
        module.load_compatible_run(path, identity)
