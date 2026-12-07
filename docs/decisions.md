# Technical decisions (ADR)

This document records the teaching and technical choices of the Deep Learning
NLP Journey project. The goal is to be able to explain the path in an
interview: what was done, why this order was chosen, and which alternatives
were deliberately rejected.

Updated as the project progressed, in phase order.

---

## Phase 1 - Deep learning fundamentals

### Start with a from-scratch network in NumPy

**Decision**: implement a small neural network by hand with NumPy before using
PyTorch.

**Why**: it forces an understanding of the basic building blocks: forward
pass, loss, gradients, backpropagation and gradient descent. PyTorch then
becomes clearer, because one knows what `loss.backward()` automates.

**Rejected alternative**: start directly with PyTorch. Faster to train a
model, but less effective for understanding the internal mechanisms.

### Use AND, OR and XOR as teaching problems

**Decision**: test the networks on simple logic gates.

**Why**: AND and OR show the linearly separable cases, while XOR shows why a
hidden layer and a non-linearity are needed. It is a short but very telling
example.

**Rejected alternative**: start directly with a text dataset. The link
between architecture, model capacity and learning would have been harder to
isolate.

### Compare model capacity and learning rate

**Decision**: vary the number of layers/neurons and the learning rate.

**Why**: these experiments show concretely that a model that is too simple
underfits, that a learning rate that is too low learns slowly, and that a
learning rate that is too high can make training unstable.

**Rejected alternative**: keep a single configuration that works. That would
have produced a working script, but a less instructive one.

---

## Phase 2 - Classical NLP

### Build a BoW + logistic regression baseline

**Decision**: start with a Bag of Words representation fed into a logistic
regression classifier.

**Why**: it is a simple, fast and interpretable baseline. It gives a point of
comparison before using more complex models such as LSTM or Transformers.

**Rejected alternative**: go straight to the CamemBERT classifier. Without a
reference pipeline, it would be hard to know whether a modern model really
brings a gain.

### Show embeddings learnt from scratch

**Decision**: include a script that explains embeddings before moving on to
sequence architectures.

**Why**: embeddings are the transition between a sparse Bag of Words-style
representation and a dense representation usable by neural networks.

**Rejected alternative**: use only pre-trained embeddings. That hides the
important idea: an embedding is a learnt representation.

### Add an LSTM for text classification

**Decision**: introduce an LSTM classifier after the BoW + logistic regression
pipeline.

**Why**: the LSTM makes it possible to explain what sequential models bring:
word order matters, notably for expressions such as "pas bon" (not good).

**Rejected alternative**: stay with the BoW + logistic regression pipeline
only. The baseline is useful, but it largely ignores the order and dynamics
of the sentence.

---

## Phase 3 - Transformers and fine-tuning

### Code attention by hand

**Decision**: implement the attention mechanism before using a pre-trained
model.

**Why**: it makes the role of the Query, Key and Value matrices concrete. The
Transformer is no longer a black box: one understands how each token can
weight the other tokens.

**Rejected alternative**: explain attention only in theory. The code makes the
dimensions, the matrix products and the normalisation easier to check.

### Add multi-head attention as an exercise

**Decision**: implement several attention heads in parallel.

**Why**: it shows that a Transformer can learn several kinds of relations
between tokens at the same time.

**Rejected alternative**: stick to a single head. Enough to understand the
principle, but incomplete to explain modern Transformers.

### Fine-tune CamemBERT

**Decision**: use CamemBERT for French text classification.

**Why**: CamemBERT is pre-trained on French, which makes it better suited than
a generic English model for French texts.

**Rejected alternative**: train a Transformer from scratch. Too expensive for
a teaching project and unnecessary to show fine-tuning.

---

## Phase 4 - RAG

### Build a minimal but complete RAG pipeline

**Decision**: implement indexing, retrieval, prompt building and optional
generation.

**Why**: RAG is more than an LLM call. One has to understand the steps:
represent the documents, retrieve the context, build the prompt, then answer
based on this context.

**Rejected alternative**: call an LLM directly with the whole question. That
does not show the separation between retrieval and generation.

### Use FAISS for vector search

**Decision**: index the representations with FAISS.

**Why**: FAISS is a standard tool for nearest-neighbour search in a vector
space. It makes it possible to explain concretely how a question is matched
with the documents.

**Rejected alternative**: write a Python loop that compares all the
distances. Simpler at first, but less representative of the tools used in
real retrieval systems.

### Provide a version without an API key

**Decision**: add local RAG exercises that work without calling an LLM
provider.

**Why**: the project must stay runnable even without an API key. It also
helps isolate the retrieval part from the generation part.

**Rejected alternative**: make the LLM call mandatory. That would have made
the project less reproducible and more dependent on external variables.

### Compare TF-IDF vectors and semantic embeddings

**Decision**: include a comparison between a lexical approach and a semantic
approach.

**Why**: TF-IDF is fast and interpretable, but depends on the exact words.
Semantic embeddings capture rephrasings better. The two approaches have
different strengths.

**Rejected alternative**: show only the embeddings. That would have hidden
the value of a simple lexical baseline.

---

## Cross-cutting practices

### Test the deterministic building blocks in CI

**Decision**: run in GitHub Actions a light suite covering NumPy attention,
dataset consistency and the local TF-IDF + FAISS RAG.

**Why**: these tests give fast, reproducible feedback without downloading any
large dataset or model.

**Rejected alternative**: run the CamemBERT fine-tuning in every CI run. It
would be slow, resource-hungry and fragile when the network is unavailable.

### Build the project as a progressive path

**Decision**: organise the repo in chronological phases rather than abstract
technical modules.

**Why**: the project is a learning path. The structure has to show the
progression: fundamentals, classical NLP, Transformers, RAG.

**Rejected alternative**: organise only by type of code (`models`, `data`,
`utils`). That would be closer to an application, but less readable to tell
the learning story.

### Keep exercises in each phase

**Decision**: add hands-on exercises on top of the main scripts.

**Why**: the exercises prove that the concepts were put into practice, not
just read or run.

**Rejected alternative**: keep only the final scripts. That would have made
the path less convincing.

### Refuse a passage that does not answer the question

**Decision**: on top of the `0.16` score threshold, the extractive engine
checks that the passages cover at least 60% of the question's content terms,
and reports "passage found, no supported answer" otherwise. Zero-score
documents are never used.

**Why**: questions on the project that ask for a missing detail ("how many
parameters does CamemBERT have?") scored well above the threshold and were
answered with an unrelated passage. The coverage threshold is chosen on a
calibration half; a held-out half measures it (6 of 12 such questions
refused, 8 of 9 answerable questions accepted). A fresh set of 36 questions,
frozen before the engine ran on them, gives 11 of 18 refused and 17 of 18
accepted; it must not be used to tune the engine.

**Rejected alternative**: raise the score threshold. Several of these
questions score higher than valid ones, so a higher threshold would refuse
valid questions first.

### Measure the CamemBERT gain over several seeds

**Decision**: keep the published one-run comparison on Allociné, and add a
study over two training sizes (five seeds with 200 reviews, three with
1,000) on a fixed 1,000-review test sample, with pinned Hugging Face revisions, the indices of every example,
per-example predictions and a paired bootstrap interval.

**Why**: one run with 200 training reviews and one seed cannot say how much
of the 13-point gain depends on the sample or the seed.

**Rejected alternative**: rerun only the original configuration with more
seeds. The training size matters as much as the seed for this comparison.

**Result**: the gain stays positive in every run, `+0.181` on average with
200 training reviews and `+0.092` with 1,000. Only three seeds were run
with 1,000 reviews, as each run takes about 50 to 75 minutes on CPU. A
finished run is reused only if its recorded configuration and splits match,
and only the requested sizes and seeds are summarised.
