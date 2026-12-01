# Technical glossary and categories

This glossary fixes the meaning of the terms used in the repository. It
separates data, representations, algorithms, architectures, models, indexes,
pipelines and measures, to avoid misleading shortcuts.

| Term | Correct category | Role in the project |
|---|---|---|
| Corpus / dataset | Data | Set of texts and labels used for training or evaluation. |
| Tokenizer | Preprocessing component | Splits the text into tokens and produces identifiers. It is not a classification model. |
| Bag of Words (BoW) | Lexical vector representation | Counts term occurrences. BoW alone predicts no class. |
| TF-IDF | Lexical weighting and vectorisation method | Produces sparse vectors based on terms and their rarity. They are not learnt embeddings. |
| Logistic regression | Linear statistical model / classification algorithm | Learns to predict positive or negative from the BoW vectors. |
| BoW + logistic regression | Classification pipeline | Chains the BoW representation and the linear classifier. |
| Embedding | Learnt dense vector representation | Encodes a token, a sentence or a document in a learnt vector space. |
| Sentence Transformer | Encoder model | Produces semantic embeddings of sentences or documents. |
| LSTM | Recurrent architecture | Defines recurrent cells and connections; the full LSTM classifier is a trained model. |
| Transformer | Neural architecture | Uses attention in particular; an architecture is not a trained checkpoint. |
| CamemBERT | Pre-trained Transformer language model | The checkpoint is adapted here with a classification head. |
| Fine-tuning | Training procedure | Adapts the parameters of a pre-trained model to a target task. |
| FAISS | Vector search library | Builds and queries an index of vectors. FAISS is neither a model nor an embedding. |
| FAISS index | Search data structure | Stores the vectors and returns their nearest neighbours. |
| Retrieval | Search component | Selects the relevant documents or passages before generation. |
| RAG | Pipeline or system | Combines retrieval, context building and generation. RAG is not a single model. |
| LLM | Generation model | Generates text from the retrieved prompt and context. |
| Loss | Objective function and optimisation value | Measures the differentiable error minimised during training. |
| Accuracy, precision, recall, F1, MRR, NDCG | Evaluation metrics | Measure classification or ranking; they are not optimised the same way as the loss. |
| Baseline | Experimental reference point | Can mean a complete simple pipeline, but its content must always be stated. |

## Naming used

In this repository, the Allociné comparison sets exactly:

1. the `Bag of Words + logistic regression` pipeline;
2. against the `fine-tuned CamemBERT` classifier.

For the local RAG, TF-IDF produces **lexical vectors**, FAISS indexes them,
the retrieval component returns the documents and a separate step produces
the answer. The term **semantic embedding** is reserved for vectors learnt by
an encoder such as Sentence Transformers.
