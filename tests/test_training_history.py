from pathlib import Path


SAMPLE_LOGS = [
    {"loss": 0.70, "learning_rate": 2e-5, "epoch": 1.0},
    {"eval_loss": 0.69, "eval_accuracy": 0.5, "epoch": 1.0},
    {"loss": 0.55, "learning_rate": 1e-5, "epoch": 2.0},
    {"eval_loss": 0.48, "eval_accuracy": 1.0, "epoch": 2.0},
    {"train_runtime": 12.0, "epoch": 2.0},
]


def test_extract_training_history_merges_logs_by_epoch(load_script):
    module = load_script("phase3_transformers/src/training_history.py")

    history = module.extract_training_history(SAMPLE_LOGS)

    assert history == [
        {
            "epoch": 1,
            "train_loss": 0.70,
            "learning_rate": 2e-5,
            "eval_loss": 0.69,
            "eval_accuracy": 0.5,
        },
        {
            "epoch": 2,
            "train_loss": 0.55,
            "learning_rate": 1e-5,
            "eval_loss": 0.48,
            "eval_accuracy": 1.0,
        },
    ]


def test_save_training_curve_writes_png(load_script):
    module = load_script("phase3_transformers/src/training_history.py")
    history = module.extract_training_history(SAMPLE_LOGS)
    output_path = Path(__file__).parent / ".generated_camembert_training_curve.png"

    try:
        module.save_training_curve(
            history,
            output_path,
            model_name="camembert-base",
            seed=42,
        )

        assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        output_path.unlink(missing_ok=True)
