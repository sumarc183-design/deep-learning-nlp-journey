"""Offline Streamlit interface of the Deep Learning NLP Journey project."""

import json
from pathlib import Path

import streamlit as st

from phase4_rag.src.local_rag import build_default_rag


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


st.set_page_config(
    page_title="Deep Learning NLP Journey",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #172033;
        --muted: #5b6474;
        --line: #dfe3e8;
        --surface: #ffffff;
        --accent: #087f5b;
        --warm: #b45309;
    }
    .stApp { background: #f6f7f9; color: var(--ink); }
    [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--line); }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 6px;
        padding: 14px 16px;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--ink); }
    .phase-row {
        display: grid;
        grid-template-columns: 90px minmax(160px, 1fr) minmax(220px, 2fr);
        gap: 16px;
        padding: 12px 0;
        border-bottom: 1px solid var(--line);
    }
    .phase-number { color: var(--accent); font-weight: 700; }
    .phase-name { color: var(--ink); font-weight: 650; }
    .phase-detail { color: var(--muted); }
    .source-label { color: var(--accent); font-weight: 700; }
    .method-note {
        border-left: 3px solid var(--warm);
        color: var(--muted);
        padding: 6px 12px;
        margin: 4px 0 20px;
    }
    h1, h2, h3 { letter-spacing: 0 !important; }
    h1 { font-size: 2rem !important; }
    h2 { font-size: 1.45rem !important; }
    h3 { font-size: 1.05rem !important; }
    @media (max-width: 700px) {
        .phase-row { grid-template-columns: 70px 1fr; gap: 8px; }
        .phase-detail { grid-column: 1 / -1; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_report(filename: str) -> dict:
    """Loads a JSON report versioned in the repository."""
    return json.loads((REPORTS / filename).read_text(encoding="utf-8"))


@st.cache_resource
def load_rag():
    """Builds the FAISS index only once per session."""
    return build_default_rag()


def percent(value: float) -> str:
    return f"{value * 100:.1f} %"


def show_header(section: str) -> None:
    st.title("Deep Learning NLP Journey")
    st.caption(f"Reproducible experimental path · {section}")


def render_overview() -> None:
    show_header("Summary")
    allocine = load_report("allocine_model_comparison.json")
    retrieval = load_report("rag_retrieval_metrics.json")["summary"]
    refusal = load_report("rag_refusal_metrics.json")["summary"]
    xor = load_report("xor_seed_results.json")["summary"]
    retrieval_k = retrieval["k"]
    recall = retrieval[f"mean_recall_at_{retrieval_k}"]

    cols = st.columns(4)
    cols[0].metric("Completed phases", "4 / 4")
    cols[1].metric(
        "CamemBERT · Allociné test",
        percent(allocine["pipelines"]["camembert_classifier"]["accuracy"]),
        "vs 77.5 % lexical pipeline",
    )
    cols[2].metric(
        f"Recall@{retrieval_k} · RAG",
        percent(recall),
        f"MRR {retrieval['mrr']:.3f}",
    )
    cols[3].metric(
        "Out-of-corpus refusal",
        percent(refusal["out_of_scope_refusal_rate"]),
        f"threshold {refusal['threshold']:.2f}",
    )

    st.subheader("Technical progression")
    phases = [
        ("Phase 1", "Fundamentals", f"NumPy XOR network · {xor['successful_runs']}/{xor['seed_count']} convergences"),
        ("Phase 2", "Classical NLP", "Bag of Words, TF-IDF, logistic regression and LSTM"),
        ("Phase 3", "Transformers", "NumPy attention and fine-tuned CamemBERT classifier"),
        ("Phase 4", "RAG", f"TF-IDF + FAISS · {retrieval['question_count']} annotated questions"),
    ]
    for number, name, detail in phases:
        st.markdown(
            f'<div class="phase-row"><div class="phase-number">{number}</div>'
            f'<div class="phase-name">{name}</div>'
            f'<div class="phase-detail">{detail}</div></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Comparison on Allociné")
    st.image(
        str(FIGURES / "allocine_model_comparison.png"),
        width="stretch",
    )


def render_experiments() -> None:
    show_header("Experiments")
    experiment = st.selectbox(
        "Result",
        [
            "Allociné classification",
            "Teaching CamemBERT fine-tuning",
            "XOR network stability",
            "RAG retrieval and refusal",
        ],
    )

    if experiment == "Allociné classification":
        data = load_report("allocine_model_comparison.json")
        lexical = data["pipelines"]["bow_logistic_regression"]
        camembert = data["pipelines"]["camembert_classifier"]
        st.markdown(
            '<div class="method-note">Same test split: Bag of Words + logistic regression '
            'pipeline against the fine-tuned CamemBERT classifier.</div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(3)
        cols[0].metric("Accuracy · lexical pipeline", percent(lexical["accuracy"]))
        cols[1].metric("Accuracy · CamemBERT", percent(camembert["accuracy"]))
        cols[2].metric("F1 macro · CamemBERT", f"{camembert['f1_macro']:.3f}")
        st.image(str(FIGURES / "allocine_model_comparison.png"), width="stretch")

    elif experiment == "Teaching CamemBERT fine-tuning":
        data = load_report("camembert_metrics.json")
        cols = st.columns(3)
        cols[0].metric("Accuracy validation", percent(data["validation_metrics"]["accuracy"]))
        cols[1].metric("Accuracy test", percent(data["metrics"]["accuracy"]))
        cols[2].metric("F1 macro test", f"{data['metrics']['f1_macro']:.3f}")
        left, right = st.columns(2)
        left.image(str(FIGURES / "camembert_training_curve.png"), width="stretch")
        right.image(str(FIGURES / "camembert_confusion_matrix.png"), width="stretch")

    elif experiment == "XOR network stability":
        data = load_report("xor_seed_results.json")["summary"]
        cols = st.columns(3)
        cols[0].metric("Convergences", f"{data['successful_runs']} / {data['seed_count']}")
        cols[1].metric("Mean final loss", f"{data['mean_final_loss']:.6f}")
        cols[2].metric("Loss standard deviation", f"{data['std_final_loss']:.6f}")
        left, right = st.columns(2)
        left.image(str(FIGURES / "xor_loss_curve.png"), width="stretch")
        right.image(str(FIGURES / "xor_seed_stability.png"), width="stretch")

    else:
        retrieval = load_report("rag_retrieval_metrics.json")["summary"]
        refusal = load_report("rag_refusal_metrics.json")["summary"]
        retrieval_k = retrieval["k"]
        precision = retrieval[f"mean_precision_at_{retrieval_k}"]
        recall = retrieval[f"mean_recall_at_{retrieval_k}"]
        hard_test = load_report("rag_refusal_metrics.json")["hard_questions"]["by_split"]["test"]
        st.markdown(
            '<div class="method-note">These metrics measure the extractive demo only '
            '(TF-IDF retrieval, score threshold and support check). The optional generative '
            'script is not evaluated. Near-scope questions are about the project but ask for '
            'a detail the corpus does not contain.</div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(4)
        cols[0].metric(f"Precision@{retrieval_k}", f"{precision:.3f}")
        cols[1].metric(f"Recall@{retrieval_k}", f"{recall:.3f}")
        cols[2].metric("Balanced accuracy · refusal", f"{refusal['balanced_accuracy']:.3f}")
        cols[3].metric(
            "Near-scope refusal · test",
            f"{round(hard_test['refusal_rate'] * hard_test['unanswerable_count'])}"
            f" / {hard_test['unanswerable_count']}",
        )
        left, right = st.columns(2)
        left.image(str(FIGURES / "rag_retrieval_metrics.png"), width="stretch")
        right.image(str(FIGURES / "rag_refusal_metrics.png"), width="stretch")


def render_rag() -> None:
    show_header("Local RAG")
    st.markdown(
        '<div class="method-note">TF-IDF lexical retrieval, FAISS index and local extractive '
        'answer. No LLM and no external service. The corpus and the answers are in French. '
        'An answer is given only if the passages cover enough of the question; a question on '
        'the project that asks for a detail absent from the corpus is refused, though not '
        'always (see Experiments).</div>',
        unsafe_allow_html=True,
    )

    with st.form("rag_query"):
        question = st.text_input(
            "Question (in French)",
            value="Que combine le Retrieval-Augmented Generation pour produire une réponse ?",
        )
        left, right = st.columns(2)
        top_k = left.slider("Documents returned", 1, 5, 3)
        # The threshold never goes down to 0: a zero score means no shared term.
        threshold = right.slider("Refusal threshold", 0.05, 0.5, 0.16, 0.01)
        submitted = st.form_submit_button("Query the corpus", type="primary")

    if submitted:
        result = load_rag().repondre(question, k=top_k, seuil_score=threshold)
        if result["status"] == "answered":
            st.success("Answer supported by the local corpus")
            st.write(result["reponse"])
            st.caption(
                f"Built from: {', '.join(result['used_sources'])} · "
                f"{result['coverage']:.0%} of the question terms covered"
            )
        elif result["status"] == "passage_without_answer":
            st.warning("Passage found, but no supported answer")
            st.write(result["reponse"])
        else:
            st.warning(result["reponse"])

        if not result["documents"]:
            st.caption("No document shares a term with this question.")
            return
        st.subheader("Ranked sources")
        for rank, source in enumerate(result["documents"], start=1):
            with st.expander(
                f"{rank}. {source['source']} · score {source['score']:.3f}",
                expanded=rank == 1,
            ):
                st.write(source["document"])


def render_glossary() -> None:
    show_header("Glossary")
    glossary = (ROOT / "docs" / "glossaire_technique.md").read_text(encoding="utf-8")
    glossary = glossary.replace("# Technical glossary and categories", "## Technical categories", 1)
    st.markdown(glossary)


st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "View",
    ["Summary", "Experiments", "Local RAG", "Glossary"],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.caption("Local execution · versioned data and metrics")

if page == "Summary":
    render_overview()
elif page == "Experiments":
    render_experiments()
elif page == "Local RAG":
    render_rag()
else:
    render_glossary()
