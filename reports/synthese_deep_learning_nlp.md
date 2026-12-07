# Summary - Deep Learning NLP path

This report sums up the path followed in the `deep-learning-nlp-journey`
project.

## Overview

The project follows a progression in four phases:

1. deep learning fundamentals;
2. classical NLP;
3. Transformers and fine-tuning;
4. RAG.

The goal was not only to run scripts, but to understand what each building
block brings and what its limitations are.

## Phase 1 - Fundamentals

The first phase shows how a network learns from very simple data such as AND,
OR and XOR.

Key points:

- a network produces a prediction with a forward pass;
- the loss measures the error;
- backpropagation computes the gradients;
- gradient descent updates the weights;
- PyTorch automates the gradients with `loss.backward()`.

Important experiments:

- AND and OR are easy to learn;
- XOR needs a non-linear representation;
- too few neurons limit the model's capacity;
- a learning rate that is too small learns slowly;
- a learning rate that is too large can break learning;
- over five seeds, the XOR network converges five times to 100% accuracy, with
  a mean final loss of 0.001980 and a standard deviation of 0.000400.

## Phase 2 - Classical NLP

The second phase moves from simple numbers to text.

Key points:

- a model does not read words directly: it needs vectors;
- Bag of Words is a representation that turns a sentence into word counts;
- logistic regression gives a fast, interpretable baseline;
- embeddings learn a dense representation of words;
- an LSTM reads the words in order;
- bigrams help capture expressions such as `pas bon` (not good).

Experiment with Allociné:

- with 100 training examples, the BoW + logistic regression pipeline reaches
  about 74%;
- with 5000 training examples, it reaches about 89%;
- the words associated with positive and negative become more consistent as
  the dataset grows.

## Phase 3 - Transformers

The third phase introduces the central mechanism of Transformers: attention.

Key points:

- each token produces a Query, a Key and a Value;
- attention computes which tokens matter for each token;
- multi-head attention uses several heads in parallel;
- each head can learn a different kind of relation;
- CamemBERT is a model already pre-trained on French;
- fine-tuning adapts this model to a precise task.

Important experiment:

- CamemBERT fine-tuned on the small teaching corpus reaches 100% on the 20
  sentences of the balanced test set, with a matrix `[[10, 0], [0, 10]]` and a
  macro F1 of 1.000;
- validation accuracy goes from 0.50 to 0.90 at epoch 9 and stays stable,
  while the training and validation losses fall together;
- the final test, separate from the validation tracked per epoch, keeps an
  accuracy and a macro F1 of 1.000 on 20 sentences;
- this result is still on a small teaching set and does not measure
  generalisation performance;
- on Allociné with 200 training reviews and 3 epochs, CamemBERT reaches 90.5%
  accuracy and 0.904 macro F1 on 200 test reviews, against 77.5% and 0.772 for
  the BoW + logistic regression pipeline;
- over several seeds on 1,000 fixed test reviews, the gain stays positive in
  every run: +18.1 points on average with 200 training reviews, +9.2 with
  1,000, as BoW improves much more with more data;
- a more powerful model often needs more data, more time and finer tuning.

## Phase 4 - RAG

The fourth phase builds a retrieval-augmented generation system.

Pipeline:

1. turn the documents into vectors;
2. index the vectors with FAISS;
3. turn the question into a vector;
4. retrieve the closest documents;
5. build a prompt with these documents;
6. generate or simulate an answer based on the context.

Key points:

- retrieval and generation are two different building blocks;
- a good RAG must refuse to answer if the corpus does not contain the answer;
- TF-IDF is simple and fast but depends heavily on the exact words;
- semantic embeddings capture meaning better;
- the local mini chatbot makes it possible to test a RAG without an API key;
- the annotated evaluation finds the 24 expected sources in first place, with
  Recall@3 = 1.000 and MRR = 1.000;
- the extractive engine refuses the 10 off-topic questions and accepts 22
  of the 24 known ones; its support check refuses 6 of 12 near-scope
  questions without an answer in a held-out test half and 11 of 18 in a fresh
  set never used for tuning.

## Skills acquired

- Implement a simple neural network in NumPy.
- Understand the link between manual NumPy and PyTorch.
- Build an interpretable NLP baseline.
- Work with embeddings, LSTMs and Transformers.
- Fine-tune a Hugging Face model.
- Build a FAISS index.
- Compare retrieval on TF-IDF vectors and on semantic embeddings.
- Build a small local RAG system.

## Known limitations

- The small teaching corpora are not enough to evaluate complex models
  seriously.
- The results depend on the number of epochs, the learning rate and the volume
  of data.
- The local RAG without an LLM does not rephrase as well as a real generation
  model.
- The Hugging Face scripts may download models or datasets on the first run.

## Possible next steps

Keep evolving this portfolio demo:

- plug in a real personal corpus;
- add multi-source questions and recalibrate the threshold on more data;
- repeat the Allociné evaluation over several sizes and several seeds;
- enrich the Streamlit interface with an interactive error analysis;
- confirm stability on more realistic problems and datasets.
