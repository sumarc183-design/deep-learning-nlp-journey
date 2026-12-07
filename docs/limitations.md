# System limitations and robustness

This document lists the known limitations of the Deep Learning NLP Journey
project. As it is a teaching project, the limitations are not only flaws:
they also point to what should be remembered technically.

## General principle

- The results of the teaching scripts must not be presented as production
  performance.
- The small corpora serve to understand the mechanisms, not to prove that one
  model is better.
- Each model must be compared with a simple baseline before being judged.
- A more complex model is not automatically better, especially with little
  data.

## Phase 1 - Fundamentals

**Goal**: understand forward pass, loss, backpropagation and gradient descent
on simple examples.

**Known limitations**:
- AND, OR and XOR are tiny problems;
- the results say nothing about performance on real data;
- the NumPy implementation is for teaching, not optimised;
- stability depends strongly on the learning rate and the initialisation.

**Key takeaways**:
- XOR shows why a hidden layer is needed;
- PyTorch automates the gradient computation, but does not replace
  understanding the mechanism;
- an architecture that is too simple underfits, a badly tuned configuration
  can diverge.

**To improve**:
- test stability on more realistic problems than XOR;
- put the results into a small comparison table.

## Phase 2 - Classical NLP

**Goal**: move from raw text to numerical representations and build
baselines.

**Known limitations**:
- the Bag of Words representation largely ignores word order;
- TF-IDF or BoW lexical representations depend heavily on the exact
  vocabulary;
- embeddings learnt from scratch need more data to be stable;
- the LSTM can be sensitive to the corpus size, padding, number of epochs and
  learning rate;
- scores on small Allociné samples can vary a lot: with 200 training reviews,
  the BoW accuracy ranges from 0.675 to 0.756 across five seeds.

**Key takeaways**:
- a simple baseline can be very strong;
- bigrams capture some negations or short expressions;
- word order becomes important as soon as one moves to sequential
  architectures.

**To improve**:
- add cross-validation or a documented fixed split;
- save the metrics of each experiment;
- compare precision, recall and F1, not just accuracy.

## Phase 3 - Transformers

**Goal**: understand attention, multi-head attention and the fine-tuning of a
pre-trained model.

**Known limitations**:
- the hand-coded attention remains a simplified version;
- CamemBERT fine-tuning can be expensive in time and resources;
- with very little data or a single epoch, CamemBERT can do worse than the
  BoW + logistic regression reference pipeline;
- the results depend on the tokenizer, max length, batch size and learning
  rate;
- Hugging Face models may download weights on the first run.

**Key takeaways**:
- Query, Key and Value are used to compute the relative importance of the
  tokens;
- several heads make it possible to capture several relations in parallel;
- pre-training brings a lot, but fine-tuning must be tuned and evaluated
  properly.

**To improve**:
- compare several training set sizes;
- go beyond 1,000 training reviews and three seeds on Allociné (the
  multi-seed study stops there on CPU);
- cross training samples and training seeds: today one seed changes both, so
  the study cannot tell which one explains the spread between runs;
- save the fine-tuned models clearly or explain why they are not versioned.

## Phase 4 - RAG

**Goal**: understand the separation between retrieval and generation.

**Known limitations**:
- the local corpus is small;
- FAISS shows the principle well, but does not handle a whole production
  document system on its own;
- TF-IDF is sensitive to the exact words;
- semantic embeddings can retrieve passages close in meaning but not always
  exact;
- the version without an API key produces an extractive or simulated answer,
  less fluent than a real LLM;
- the extractive engine refuses when the best score is below `0.16` or when
  the passages cover less than 60% of the question's terms; this lexical
  check misses many near-scope questions without an answer (it refuses 6 of
  12 in the held-out test half and 11 of 18 in the fresh set);
- a question that needs two sources is often answered from one only (both
  sources used in 6 of 12 such questions);
- the citation check of the optional generation covers the form of the
  citations, not their truth;
- the published RAG metrics cover the extractive engine only, not the
  optional generation with Anthropic.

**Key takeaways**:
- a reliable RAG depends as much on retrieval as on the prompt;
- the retrieved context must be cited or at least traceable;
- if retrieval is poor, the LLM can produce a convincing but wrong answer.

**To improve**:
- diversify the wordings beyond the current two questions per document;
- evaluate the semantic embeddings on the same annotated set as the TF-IDF
  retrieval;
- widen the out-of-corpus questions with more adversarial wordings;
- add a faithfulness evaluation;
- clearly separate the cited sources from the generated answer.

## Cross-cutting limitations

**Reproducibility**:
- the versioned experiments explicitly fix the seed `42`;
- some GPU computations can still vary with the hardware and the installed
  libraries;
- some scripts may download external datasets or models;
- the results may vary with CPU/GPU and dependency versions.

**Project structure**:
- the repo is organised as a learning path, not as a packaged Python library;
- the automated suite covers the deterministic local building blocks, but not
  the long trainings or the Hugging Face downloads;
- CI deliberately uses minimal dependencies and therefore does not validate
  the CamemBERT fine-tuning end to end.

**Portfolio presentation**:
- the README publishes XOR curves, a CamemBERT confusion matrix, the CamemBERT
  learning curves and the RAG retrieval metrics;
- the Streamlit interface makes the path easier to present, but it remains a
  single-user demo with no authentication; the online version on Streamlit
  Community Cloud runs the same offline interface.

## To do before a more solid version

- Progressively extend the tests of the important teaching functions.
- Increase the number of seeds with 1,000 training reviews (three so far).
- Centralise the results further in report files.
- Add multi-source questions and recalibrate the threshold on more data.
- Keep the pinned versions up to date when dependencies are upgraded.
- Add an interactive error analysis to the Streamlit demo.
