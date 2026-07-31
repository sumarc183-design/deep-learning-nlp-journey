from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_streamlit_overview_loads_without_exception():
    app = AppTest.from_file(APP_PATH).run(timeout=30)

    assert not app.exception
    assert app.title[0].value == "Deep Learning NLP Journey"
    assert [metric.label for metric in app.metric] == [
        "Phases réalisées",
        "CamemBERT · test Allociné",
        "Recall@3 · RAG",
        "Refus hors corpus",
    ]


def test_streamlit_rag_returns_a_corpus_answer():
    app = AppTest.from_file(APP_PATH).run(timeout=30)
    app.radio[0].set_value("RAG local").run(timeout=30)
    app.button[0].click().run(timeout=30)

    assert not app.exception
    assert app.success[0].value == "Réponse fondée sur le corpus local"
    assert any("D'apres le corpus" in block.value for block in app.markdown)


def test_streamlit_rag_metrics_view_loads_without_exception():
    app = AppTest.from_file(APP_PATH).run(timeout=30)
    app.radio[0].set_value("Expériences").run(timeout=30)
    app.selectbox[0].set_value("Retrieval et refus RAG").run(timeout=30)

    assert not app.exception
    assert [metric.label for metric in app.metric] == [
        "Precision@3",
        "Recall@3",
        "Balanced accuracy · refus",
    ]
