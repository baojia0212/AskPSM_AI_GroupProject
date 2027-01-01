# PSM Smart Hub: evaluation summary

## Data

332 phrases, 21 intents (min 10 [wifi], max 34 [balik_kampung_bus] per intent).

## 1. Model selection (no leakage)

Held-out test: 83 phrases (25%). Cross-validation: 5-fold x 3 repeats on the other 249 phrases only.

| model | cv_accuracy | cv_accuracy_std | cv_f1_macro | cv_f1_macro_std |
|---|---|---|---|---|
| Linear SVM (balanced) | 0.745 | 0.067 | 0.715 | 0.080 |
| Linear SVM | 0.743 | 0.068 | 0.714 | 0.079 |
| Logistic Regression (balanced) | 0.733 | 0.062 | 0.696 | 0.077 |
| Logistic Regression | 0.728 | 0.062 | 0.689 | 0.079 |
| Naive Bayes | 0.681 | 0.059 | 0.633 | 0.073 |
| k-Nearest Neighbours | 0.642 | 0.063 | 0.583 | 0.072 |

Selected model: **Linear SVM (balanced)**. Held-out accuracy **77.1%** (95% bootstrap CI 67.5% to 85.5%), macro F1 0.766, 19 misclassified (see 1_misclassified.csv).

Caution: these intents have fewer than 3 test phrases, so their scores are unreliable: surau. Prefer the cross-validation figures.

Note: 'Linear SVM (balanced)' is defined only in evaluate.py. Add it to candidate_models() in chatbot.py before using it in the app.

## 2. Independent test set

31 in-scope and 12 out-of-scope questions from test_questions.csv.

- Classifier-only accuracy on in-scope questions (ignoring the threshold): **96.8%**
- At the current threshold 0.45: answered correctly 87.1%, answered wrongly 0.0%, rejected 12.9%; out-of-scope rejected **83.3%**
- Threshold with the best balance: **0.30**

Caution: fewer than 15 out-of-scope questions, so the rejection rate is only a rough estimate.

Note: a rejected in-scope question is not always a failure, because the app then tries the PDF documents.

| threshold | answered_correctly | answered_wrongly | in_scope_rejected | oos_rejected |
|---|---|---|---|---|
| 0.05 | 0.97 | 0.03 | 0.00 | 0.00 |
| 0.10 | 0.97 | 0.03 | 0.00 | 0.00 |
| 0.15 | 0.97 | 0.03 | 0.00 | 0.00 |
| 0.20 | 0.97 | 0.03 | 0.00 | 0.42 |
| 0.25 | 0.97 | 0.03 | 0.00 | 0.58 |
| 0.30 | 0.97 | 0.03 | 0.00 | 0.75 |
| 0.35 | 0.94 | 0.03 | 0.03 | 0.75 |
| 0.40 | 0.90 | 0.00 | 0.10 | 0.75 |
| 0.45 | 0.87 | 0.00 | 0.13 | 0.83 |
| 0.50 | 0.77 | 0.00 | 0.23 | 0.92 |
| 0.55 | 0.65 | 0.00 | 0.35 | 1.00 |
| 0.60 | 0.48 | 0.00 | 0.52 | 1.00 |
| 0.65 | 0.29 | 0.00 | 0.71 | 1.00 |
| 0.70 | 0.19 | 0.00 | 0.81 | 1.00 |
| 0.75 | 0.06 | 0.00 | 0.94 | 1.00 |
| 0.80 | 0.00 | 0.00 | 1.00 | 1.00 |
| 0.85 | 0.00 | 0.00 | 1.00 | 1.00 |
| 0.90 | 0.00 | 0.00 | 1.00 | 1.00 |
| 0.95 | 0.00 | 0.00 | 1.00 | 1.00 |

## 3. RAG retrieval

22 questions over 3 PDF(s), 6 text pages. Pages sent to Gemini per question: up to 4.

| retrieval | n_answerable | hit@1 | hit@2 | hit@4 | MRR | unanswerable_rejected |
|---|---|---|---|---|---|---|
| with BM<->EN glossary | 17 | 0.88 | 1.00 | 1.00 | 0.94 | 0.20 |
| without glossary | 17 | 0.88 | 1.00 | 1.00 | 0.94 | 0.20 |

By question language (with glossary):

| lang | n | hit@1 | hit@4 |
|---|---|---|---|
| en | 9 | 0.89 | 1.00 |
| ms | 8 | 0.88 | 1.00 |
