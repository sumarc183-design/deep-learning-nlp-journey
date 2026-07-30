import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMMAND_TIMEOUT_SECONDS = 120

COMMAND_CASES = [
    ("phase1_fondamentaux/01_reseau_from_scratch_numpy.py", "Loss finale"),
    ("phase2_nlp_classique/src/01_bag_of_words_baseline.py", "Accuracy :"),
    ("phase3_transformers/src/01_attention_from_scratch.py", "Matrice des poids d'attention"),
    ("phase3_transformers/exercices/01_multi_head_attention_numpy.py", "Sortie concatenee des tetes"),
    ("phase4_rag/exercices/01_rag_sans_cle_api.py", "Je ne trouve pas assez d'information"),
]

FIGURE_COMMAND_CASES = [
    (
        "phase1_fondamentaux/01_reseau_from_scratch_numpy.py",
        [],
        "xor_loss_curve.png",
    ),
    (
        "phase4_rag/evaluate_retrieval.py",
        ["--no-write"],
        "rag_retrieval_metrics.png",
    ),
    (
        "phase4_rag/evaluate_refusal.py",
        ["--no-write"],
        "rag_refusal_metrics.png",
    ),
]


@pytest.mark.parametrize(("relative_path", "expected_output"), COMMAND_CASES)
def test_offline_script_runs_successfully(relative_path: str, expected_output: str):
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / relative_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=COMMAND_TIMEOUT_SECONDS,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert expected_output in completed.stdout


def test_rag_evaluation_command_runs_without_writing_results():
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "phase4_rag/evaluate_retrieval.py"),
            "--no-write",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=COMMAND_TIMEOUT_SECONDS,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Precision@3 moyenne : 0.333" in completed.stdout
    assert "Recall@3 moyenne : 1.000" in completed.stdout
    assert "MRR : 1.000" in completed.stdout


@pytest.mark.parametrize(
    ("relative_path", "extra_args", "output_name"),
    FIGURE_COMMAND_CASES,
)
def test_figure_command_writes_png(
    relative_path: str,
    extra_args: list[str],
    output_name: str,
):
    output_path = PROJECT_ROOT / "tests" / f".generated_{output_name}"
    try:
        completed = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / relative_path),
                *extra_args,
                "--save-figure",
                str(output_path),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=COMMAND_TIMEOUT_SECONDS,
            check=False,
        )

        assert completed.returncode == 0, completed.stderr
        assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        output_path.unlink(missing_ok=True)
