"""Interface Streamlit offline du projet Deep Learning NLP Journey."""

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
    """Charge un rapport JSON versionne dans le depot."""
    return json.loads((REPORTS / filename).read_text(encoding="utf-8"))


@st.cache_resource
def load_rag():
    """Construit une seule fois l'index FAISS pendant la session."""
    return build_default_rag()


def percent(value: float) -> str:
    return f"{value * 100:.1f} %"


def show_header(section: str) -> None:
    st.title("Deep Learning NLP Journey")
    st.caption(f"Parcours expérimental reproductible · {section}")


def render_overview() -> None:
    show_header("Synthèse")
    allocine = load_report("allocine_model_comparison.json")
    retrieval = load_report("rag_retrieval_metrics.json")["summary"]
    refusal = load_report("rag_refusal_metrics.json")["summary"]
    xor = load_report("xor_seed_results.json")["summary"]
    retrieval_k = retrieval["k"]
    recall = retrieval[f"mean_recall_at_{retrieval_k}"]

    cols = st.columns(4)
    cols[0].metric("Phases réalisées", "4 / 4")
    cols[1].metric(
        "CamemBERT · test Allociné",
        percent(allocine["pipelines"]["camembert_classifier"]["accuracy"]),
        "vs 77.5 % pipeline lexical",
    )
    cols[2].metric(
        f"Recall@{retrieval_k} · RAG",
        percent(recall),
        f"MRR {retrieval['mrr']:.3f}",
    )
    cols[3].metric(
        "Refus hors corpus",
        percent(refusal["out_of_scope_refusal_rate"]),
        f"seuil {refusal['threshold']:.2f}",
    )

    st.subheader("Progression technique")
    phases = [
        ("Phase 1", "Fondamentaux", f"Réseau XOR NumPy · {xor['successful_runs']}/{xor['seed_count']} convergences"),
        ("Phase 2", "NLP classique", "Bag of Words, TF-IDF, régression logistique et LSTM"),
        ("Phase 3", "Transformers", "Attention NumPy et classifieur CamemBERT fine-tuné"),
        ("Phase 4", "RAG", f"TF-IDF + FAISS · {retrieval['question_count']} questions annotées"),
    ]
    for number, name, detail in phases:
        st.markdown(
            f'<div class="phase-row"><div class="phase-number">{number}</div>'
            f'<div class="phase-name">{name}</div>'
            f'<div class="phase-detail">{detail}</div></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Comparaison sur Allociné")
    st.image(
        str(FIGURES / "allocine_model_comparison.png"),
        width="stretch",
    )


def render_experiments() -> None:
    show_header("Expériences")
    experiment = st.selectbox(
        "Résultat",
        [
            "Classification Allociné",
            "Fine-tuning CamemBERT pédagogique",
            "Stabilité du réseau XOR",
            "Retrieval et refus RAG",
        ],
    )

    if experiment == "Classification Allociné":
        data = load_report("allocine_model_comparison.json")
        lexical = data["pipelines"]["bow_logistic_regression"]
        camembert = data["pipelines"]["camembert_classifier"]
        st.markdown(
            '<div class="method-note">Même découpage de test : pipeline Bag of Words + '
            'régression logistique contre classifieur CamemBERT fine-tuné.</div>',
            unsafe_allow_html=True,
        )
        cols = st.columns(3)
        cols[0].metric("Accuracy · pipeline lexical", percent(lexical["accuracy"]))
        cols[1].metric("Accuracy · CamemBERT", percent(camembert["accuracy"]))
        cols[2].metric("F1 macro · CamemBERT", f"{camembert['f1_macro']:.3f}")
        st.image(str(FIGURES / "allocine_model_comparison.png"), width="stretch")

    elif experiment == "Fine-tuning CamemBERT pédagogique":
        data = load_report("camembert_metrics.json")
        cols = st.columns(3)
        cols[0].metric("Accuracy validation", percent(data["validation_metrics"]["accuracy"]))
        cols[1].metric("Accuracy test", percent(data["metrics"]["accuracy"]))
        cols[2].metric("F1 macro test", f"{data['metrics']['f1_macro']:.3f}")
        left, right = st.columns(2)
        left.image(str(FIGURES / "camembert_training_curve.png"), width="stretch")
        right.image(str(FIGURES / "camembert_confusion_matrix.png"), width="stretch")

    elif experiment == "Stabilité du réseau XOR":
        data = load_report("xor_seed_results.json")["summary"]
        cols = st.columns(3)
        cols[0].metric("Convergences", f"{data['successful_runs']} / {data['seed_count']}")
        cols[1].metric("Loss finale moyenne", f"{data['mean_final_loss']:.6f}")
        cols[2].metric("Écart-type de la loss", f"{data['std_final_loss']:.6f}")
        left, right = st.columns(2)
        left.image(str(FIGURES / "xor_loss_curve.png"), width="stretch")
        right.image(str(FIGURES / "xor_seed_stability.png"), width="stretch")

    else:
        retrieval = load_report("rag_retrieval_metrics.json")["summary"]
        refusal = load_report("rag_refusal_metrics.json")["summary"]
        retrieval_k = retrieval["k"]
        precision = retrieval[f"mean_precision_at_{retrieval_k}"]
        recall = retrieval[f"mean_recall_at_{retrieval_k}"]
        cols = st.columns(3)
        cols[0].metric(f"Precision@{retrieval_k}", f"{precision:.3f}")
        cols[1].metric(f"Recall@{retrieval_k}", f"{recall:.3f}")
        cols[2].metric("Balanced accuracy · refus", f"{refusal['balanced_accuracy']:.3f}")
        left, right = st.columns(2)
        left.image(str(FIGURES / "rag_retrieval_metrics.png"), width="stretch")
        right.image(str(FIGURES / "rag_refusal_metrics.png"), width="stretch")


def render_rag() -> None:
    show_header("RAG local")
    st.markdown(
        '<div class="method-note">Retrieval lexical TF-IDF, index FAISS et réponse '
        'extractive locale. Aucun LLM ni service externe.</div>',
        unsafe_allow_html=True,
    )

    with st.form("rag_query"):
        question = st.text_input(
            "Question",
            value="Que combine le Retrieval-Augmented Generation pour produire une réponse ?",
        )
        left, right = st.columns(2)
        top_k = left.slider("Documents retournés", 1, 5, 3)
        threshold = right.slider("Seuil de refus", 0.0, 0.5, 0.16, 0.01)
        submitted = st.form_submit_button("Interroger le corpus", type="primary")

    if submitted:
        result = load_rag().repondre(question, k=top_k, seuil_score=threshold)
        if result["refused"]:
            st.warning(result["reponse"])
        else:
            st.success("Réponse fondée sur le corpus local")
            st.write(result["reponse"])

        st.subheader("Sources classées")
        for rank, source in enumerate(result["documents"], start=1):
            with st.expander(
                f"{rank}. {source['source']} · score {source['score']:.3f}",
                expanded=rank == 1,
            ):
                st.write(source["document"])


def render_glossary() -> None:
    show_header("Glossaire")
    glossary = (ROOT / "docs" / "glossaire_technique.md").read_text(encoding="utf-8")
    glossary = glossary.replace("# Glossaire technique et catégories", "## Catégories techniques", 1)
    st.markdown(glossary)


st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Vue",
    ["Synthèse", "Expériences", "RAG local", "Glossaire"],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.caption("Exécution locale · données et métriques versionnées")

if page == "Synthèse":
    render_overview()
elif page == "Expériences":
    render_experiments()
elif page == "RAG local":
    render_rag()
else:
    render_glossary()
