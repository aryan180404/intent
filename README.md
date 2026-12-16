# Intent Recognition Assistant with Out-of-Scope Detection

**Aryan Agarwal, College of Engineering Pune (COEP)**

> **Prototype.** This is a student prototype by Aryan Agarwal (College of Engineering Pune, COEP), built to demonstrate capability. It is not a production system. Data: CLINC150 (see *Dataset*).

**Live demo: [aryan180404.github.io/intent](https://aryan180404.github.io/intent/)** (runs entirely in your browser)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aryan180404/intent/blob/main/intent_recognition_clinc150.ipynb)

A virtual assistant's "understanding layer", trained on the CLINC150 dataset. Given a message, it predicts one of **150 intents** across 10 domains (banking, credit cards, travel, work, home, kitchen and dining, auto and commute, utility, small talk, meta), **or recognises that the message is out of scope** and politely declines instead of guessing. A chat front end lets you talk to any trained model, and an action layer makes the assistant actually answer.

## How a request flows
1. **Understand:** the model predicts the intent and its confidence. If the confidence is below a tuned threshold, the message is treated as out of scope.
2. **Act:** the action layer handles the intent using a demo bank account (balances, transfers, transactions, bills, credit card) and working tools (time, date, timers, alarms, calculator, unit conversion, coin flips, dice, spelling, shopping and to-do lists, reminders).
3. **Reply:** for example, "transfer 5000 to my savings account" → *Moved ₹5,000.00 from checking to savings.*

## What the notebook covers
1. **Exploratory data analysis:** checks for missing values (real, empty and placeholder), handles them, removes duplicates and leakage between splits, validates the split (or creates a stratified one) and plots distributions and vocabulary.
2. **Classic machine learning:** naive Bayes, logistic regression, linear support vector machine, k-nearest neighbours and random forest, on word and character features.
3. **Neural networks trained from scratch** in PyTorch: feedforward, word-embedding, bidirectional long short-term memory, convolutional and transformer networks.
4. **Pretrained transformers:** a sentence-embedding model with logistic regression, and fine-tuned RoBERTa (switchable to BERT or DistilBERT).
5. **Model comparison** of accuracy, out-of-scope recall, speed and size. The best model is chosen on the validation set, never the test set.
6. **Threshold analysis:** the trade-off between rejecting off-topic messages and wrongly rejecting valid requests.
7. **Error analysis:** actual compared with predicted, the most confident mistakes, the most common confusions and a domain confusion matrix.
8. **Error metrics:** error rate, mean squared error (Brier score), root mean squared error, mean absolute error, log loss, the Brier skill score (the classification equivalent of R²) and calibration.
9. **Chat front end** (Gradio) with the action layer.

## Results (test set: 5,498 sentences, 1,000 of them out of scope)
These results come from a run on a processor only. The pretrained transformers need a graphics card and Hugging Face access, so they appear when the notebook runs in Google Colab.

| Model | Overall accuracy | In-scope accuracy | Out-of-scope recall | Milliseconds per sentence |
|---|---|---|---|---|
| Logistic regression | 87.4% | 87.3% | 88.3% | 0.06 |
| Linear support vector machine | 85.4% | 85.3% | 85.8% | 0.09 |
| Convolutional neural network | 82.5% | 82.8% | 81.4% | 0.08 |
| Feedforward neural network | 82.3% | 80.4% | 90.5% | 0.12 |
| Word-embedding network | 81.8% | 79.4% | 92.6% | 0.01 |
| Naive Bayes | 81.7% | 80.3% | 88.4% | 0.09 |
| Random forest | 80.3% | 78.3% | 89.0% | 0.10 |
| Bidirectional long short-term memory network | 77.2% | 73.6% | 93.1% | 0.10 |
| Transformer (trained from scratch) | 74.8% | 71.2% | 91.1% | 0.16 |
| K-nearest neighbours | 72.8% | 70.0% | 85.7% | 0.61 |

**Key findings**
- With only 100 examples per intent, **logistic regression beats every network trained from scratch**, and it is fast and small.
- **Most errors are valid requests wrongly rejected as out of scope**, not intents confused with each other. For the shipped browser model, **71% of errors (519 of 729 on the 5,500-sentence test set)** are valid requests wrongly rejected; 117 pick the wrong intent and 93 accept an off-topic message. The confidence threshold controls this trade-off, and choosing it is a product decision.
- Pretrained transformers bring outside knowledge of language and usually improve both in-scope accuracy and out-of-scope detection.

## Live demo
The chat page in `docs/` is hosted free on GitHub Pages. The trained logistic regression model is exported to a small file (`docs/model.json`, weights stored as 8-bit integers) and runs in JavaScript, so there is no server and nothing typed leaves the browser. The JavaScript version reproduces the Python model's predictions exactly on every test sentence checked (86.8% overall accuracy, 90.7% of off-topic messages caught). Note that these browser figures (86.8% overall, 85.9% in-scope, 90.7% out-of-scope recall) were scored on the original 5,500-sentence test set, before duplicates and leaked sentences were removed, whereas the results table above uses the de-duplicated 5,498-sentence test set (logistic regression: 87.4% overall, 88.3% out-of-scope recall). The two are therefore not directly comparable. The `app/` folder has the same assistant as a Python Gradio app for running locally.

```bash
cd app && pip install -r requirements.txt && python app.py
```

## How to run
**Google Colab (recommended):** click the badge above, then **Runtime → Change runtime type → T4 GPU**, add a first cell with `!pip install -q gradio`, and choose **Runtime → Run all**. This takes about 15 to 25 minutes.

**Windows (PowerShell), from inside the project folder:**
```powershell
powershell -ExecutionPolicy Bypass -File setup_windows.ps1
.\.venv\Scripts\python.exe -m jupyter notebook intent_recognition_clinc150.ipynb
```

**macOS or Linux:**
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyter notebook intent_recognition_clinc150.ipynb
```
The dataset downloads automatically from the official repository into `data/`. On a laptop processor everything runs except transformer fine-tuning, which is skipped unless you set `FORCE_FINE_TUNE_ON_CPU = True`.

## Dataset
Larson et al. (2019), *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*, Empirical Methods in Natural Language Processing conference ([github.com/clinc/oos-eval](https://github.com/clinc/oos-eval)), released under the Creative Commons Attribution 3.0 licence. 23,700 sentences: 150 intents with 100 training, 20 validation and 30 test sentences each, plus 1,200 out-of-scope sentences.
