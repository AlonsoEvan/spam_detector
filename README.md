# AT&T Spam Detector

A Deep Learning project for SMS spam detection using both a custom **LSTM** model and **BERT-based transfer learning**.

## Project overview

The goal of this project is to classify SMS messages into two categories:

- **ham**: legitimate messages
- **spam**: unwanted, promotional, or fraudulent messages

The project explores two different approaches:
- a baseline **LSTM** model trained on cleaned SMS data,
- a **BERT** classifier fine-tuned through transfer learning.

Because the dataset is imbalanced, the evaluation does not rely on accuracy alone. Special attention is given to **F1-score**, **ROC-AUC**, **PR-AUC**, threshold selection, and error analysis.

## Dataset

The project uses the well-known **SMS Spam Collection** dataset.

Main characteristics:
- **5,572 SMS messages**
- 2 main columns:
  - `type`: target label (`ham` / `spam`)
  - `text`: SMS content
- imbalanced distribution:
  - around **86% ham**
  - around **14% spam**

## Workflow

The project is organized into the following main steps:

1. **Exploratory Data Analysis**
   - dataset structure
   - missing values
   - class distribution

2. **Text preprocessing**
   - lowercasing
   - replacement of URLs, emails, phone numbers, numbers, money amounts, and emojis with dedicated tokens
   - punctuation normalization
   - message length extraction

3. **Train / validation / test split**
   - stratified split to preserve class balance

4. **LSTM modeling**
   - tokenization and padding
   - embedding layer + LSTM
   - training with class weights and callbacks

5. **BERT modeling**
   - transfer learning with `bert_tiny_en_uncased` / `bert_small_en_uncased`
   - fine-tuning experiments for SMS classification

6. **Evaluation**
   - classification report
   - confusion matrix
   - ROC-AUC and PR-AUC
   - threshold optimization

7. **Error analysis**
   - false positives
   - false negatives
   - qualitative review of difficult cases

## Models

### 1. LSTM
A first sequential Deep Learning baseline built with:
- `Tokenizer`
- `Embedding`
- `LSTM`
- `Dense(sigmoid)`

### 2. BERT
A transformer-based approach using pre-trained models from `keras_nlp`:
- `bert_tiny_en_uncased`
- `bert_small_en_uncased`

## Evaluation metrics

Given the class imbalance, the following metrics are used:
- **Accuracy**
- **Precision**
- **Recall**
- **F1-score**
- **ROC-AUC**
- **PR-AUC**

Threshold tuning is also performed to improve the balance between false positives and false negatives.

## Main results

You can summarize your results here, for example:

- **LSTM**: `F1 = ...`, `ROC-AUC = ...`, `PR-AUC = ...`
- **BERT**: `F1 = ...`, `ROC-AUC = ...`, `PR-AUC = ...`

Example conclusion:
> The LSTM model provides a strong baseline, while BERT allows us to test whether transfer learning improves performance on short and noisy SMS messages.

## Tech stack

- Python
- Pandas
- NumPy
- Matplotlib / Seaborn
- Scikit-learn
- TensorFlow / Keras
- KerasNLP

## Repository structure

```bash
.
├── data/
├── notebook/
├── models/
├── README.md
└── requirements.txt