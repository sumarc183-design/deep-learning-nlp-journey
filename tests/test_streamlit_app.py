from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_streamlit_overview_loads_without_exception():
    app = AppTest.from_file(APP_PATH).run(timeout=30)

    assert not app.exception
    assert app.title[0].value == "Deep Learning NLP Journey"
    assert [metric.label for metric in app.metric] == [
        "Completed phases",
        "CamemBERT · Allociné test",
        "Recall@3 · RAG",
        "Out-of-corpus refusal",
    ]


def test_streamlit_rag_returns_a_corpus_answer():
    app = AppTest.from_file(APP_PATH).run(timeout=30)
    app.radio[0].set_value("Local RAG").run(timeout=30)
    app.button[0].click().run(timeout=30)

    assert not app.exception
    assert app.success[0].value == "Answer supported by the local corpus"
    assert any("D'apres le corpus" in block.value for block in app.markdown)


def test_streamlit_rag_refuses_a_question_without_known_term():
    app = AppTest.from_file(APP_PATH).run(timeout=30)
    app.radio[0].set_value("Local RAG").run(timeout=30)
    app.text_input[0].set_value("zzzz qqqq")
    app.slider[1].set_value(0.05)
    app.button[0].click().run(timeout=30)

    assert not app.exception
    assert not app.success
    assert "pas assez d'information" in app.warning[0].value
    assert not app.expander


def test_streamlit_rag_flags_a_passage_without_answer():
    app = AppTest.from_file(APP_PATH).run(timeout=30)
    app.radio[0].set_value("Local RAG").run(timeout=30)
    app.text_input[0].set_value("Combien de parametres et quelle taille de vocabulaire a CamemBERT ?")
    app.button[0].click().run(timeout=30)

    assert not app.exception
    assert app.warning[0].value == "Passage found, but no supported answer"
    assert app.expander


def test_streamlit_rag_metrics_view_loads_without_exception():
    app = AppTest.from_file(APP_PATH).run(timeout=30)
    app.radio[0].set_value("Experiments").run(timeout=30)
    app.selectbox[0].set_value("RAG retrieval and refusal").run(timeout=30)

    assert not app.exception
    assert [metric.label for metric in app.metric] == [
        "Precision@3",
        "Recall@3",
        "Balanced accuracy · refusal",
        "Near-scope refusal · test",
    ]


def test_cloud_entry_point_runs_the_same_app():
    cloud_entry = APP_PATH.parent / "streamlit_app" / "app.py"
    app = AppTest.from_file(cloud_entry).run(timeout=30)

    assert not app.exception
    assert app.title[0].value == "Deep Learning NLP Journey"
