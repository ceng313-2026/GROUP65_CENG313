# GROUP65_CENG313 — Fake or Real: The Impostor Hunt in Texts

|||
|-|-|
|**Member**|Yakup Furkan Konuk|
|**Student ID**|22118080089|
|**GitHub**|furkan-konuk|
|**Group ID**|65 (Light, 1 student)|
|**Kaggle competition**|[Fake or Real: The Impostor Hunt in Texts](https://www.kaggle.com/competitions/fake-or-real-the-impostor-hunt)|

## 1. The competition

The data consists of pairs of LLM-generated summaries of articles from ESO's *The Messenger* journal.
In each pair, one summary was produced by a correctly working LLM (**real**) and the other by a
maliciously modified LLM (**fake**: e.g. hallucinated topics, odd tone, gibberish or non-Latin characters).
The goal is to predict which file of the pair (`1` or `2`) is the real one.

* **Input:** `train/article_XXXX/file_1.txt`, `file_2.txt` (+ the same for `test/`)
* **Labels:** `train.csv` → `id, real_text_id`
* **Metric:** accuracy
* **Submission:** CSV with columns `id, real_text_id`

## 2. Approach

### Assignment 1 — EDA & baselines (`assignment1_eda_baseline.ipynb`)

* **EDA:** label balance, example pairs, per-text statistics (length, vocabulary richness,
Latin/non-ASCII character ratios, punctuation, exclamation marks), paired real-vs-fake comparison,
non-Latin character analysis, frequent words, train/test comparison.
* **Baselines** (5-fold stratified CV on train):

  1. Random guess
  2. Majority class
  3. Rule: the text with the higher share of Latin letters is real (idea adapted from the organizers' baseline notebook: https://www.kaggle.com/code/dawidx/baseline-solution; own implementation)
  4. Logistic regression on hand-crafted feature differences `f(text_1) − f(text_2)`
  5. Logistic regression on character n-gram TF-IDF differences
* Models 4–5 use **swap augmentation**: swapping the two texts negates the features and flips the label,
doubling the small training set.

### Assignment 2 — proposed solution (`assignment2_solution.ipynb`)

Starting point: the best Assignment 1 baseline (TF-IDF-diff LogReg) has CV 0.937 but only 0.871 on Kaggle, and all of
its remaining errors are on near-copy pairs (the fake is a light paraphrase of the real text). We tried four ideas,
each evaluated with the same 5-fold CV and with a Kaggle late submission:

* **Part A — perplexity features:** a pre-trained GPT-2 measures how natural each text is (mean token log-probability
  and related statistics). Real texts are more natural in 66% of the pairs, but the signal is weak (rule: CV 0.663) and
  does not complement TF-IDF → not used.
* **Part B — unlabeled test texts:** fitting the TF-IDF vocabulary on the train **and** test texts gave a small Kaggle
  gain; self-training on pseudo-labels did not help → test vocabulary kept.
* **Part C — word-level differences:** aligning the two texts and describing only the changed words. A model gated to
  near-copy pairs had the best CV (0.947) but overfitted to 16 training pairs and lost ~2 points on Kaggle → not used.
* **Part D — sentence embeddings:** `all-MiniLM-L6-v2` meaning vectors + strongly regularised logistic regression.
  Weak alone, but useful as a second opinion where TF-IDF is unsure.

**Final model:** average of the predicted probabilities of (1) TF-IDF-diff LogReg with the test vocabulary and
(2) Embedding-diff LogReg (C = 0.1), both with swap augmentation.

GPT-2 (MIT) and all-MiniLM-L6-v2 (Apache-2.0) are publicly and freely available (allowed by the competition rules,
Section 7.C). They are used only as fixed feature extractors and are not trained on the competition data.

## 3. Results

### Assignment 1 — baselines

|Model|5-fold CV accuracy|Kaggle public|Kaggle private|
|-|-|-|-|
|Random guess|0.505 ± 0.092|–|–|
|Majority class|0.516 ± 0.021|–|–|
|Latin-ratio rule|0.611 ± 0.118|–|–|
|Feature-diff LogReg|0.895 ± 0.067|–|–|
|TF-IDF-diff LogReg (best baseline)|0.937 ± 0.021|0.87136|0.87030|

### Assignment 2 — proposed solution

|Model|5-fold CV accuracy|Kaggle public|Kaggle private|
|-|-|-|-|
|Perplexity rule (GPT-2)|0.663 ± 0.086|–|–|
|TF-IDF + self-training|0.926 ± 0.042|0.87344|0.87030|
|Gated TF-IDF + word-diff|0.947 ± 0.047|0.85062|0.85494|
|TF-IDF + test vocabulary|0.937 ± 0.021|0.87344|0.87713|
|Embedding-diff LogReg|0.853 ± 0.061|–|–|
|**Final: TF-IDF (test vocabulary) + Embedding-diff average**|**0.937 ± 0.021**|**0.87759**|**0.88737**|

The final model improves on the best baseline by +0.006 public and **+0.017 private** (about 10 more correct test pairs
on the private part). With only 95 training pairs, CV cannot rank similar models (the best CV model was the worst on
Kaggle), so models were compared on the Kaggle late submissions; because the final model was chosen after seeing these
scores, its score is slightly optimistic.

Dataset: 95 labelled training pairs, 1,068 test pairs. Main EDA findings: fake texts are usually longer,
contain exclamation marks and line breaks, sometimes include Cyrillic/Arabic letters or drift off-topic;
the hardest fakes are near-copies of the real text with only a few words changed.

## 4. Repository layout

```
GROUP65_CENG313/
├── README.md
├── requirements.txt
├── .gitignore
├── assignment1_eda_baseline.ipynb
├── assignment2_solution.ipynb      (Assignment 2)
├── src/
│   ├── __init__.py
│   ├── data.py      # loading the article pairs + labels
│   ├── models.py    # baselines, A2 models (self-training, gated, embedding, average) + cross-validation
│   └── utils.py     # text features, perplexity, word-diff and embedding features, submission writer
├── data/            # NOT committed (Kaggle rules)
└── submissions/     # Kaggle submission screenshots
```

## 5. How to run

1. Join the competition on Kaggle and accept the rules.
2. Kaggle → Settings → API → **Create New Token** → downloads `kaggle.json`.
3. Open `assignment1_eda_baseline.ipynb` or `assignment2_solution.ipynb` in Google Colab
(File → Open notebook → GitHub → paste this repo's URL).
4. **Runtime → Run all**.
When asked, upload `kaggle.json`; the data is downloaded into `data/` automatically.
5. Assignment 1 writes `submission.csv`; Assignment 2 writes its submissions to `data/` (final: `data/sub_a2_final.csv`).
Submit them on Kaggle (max 3 per day).

**Assignment 2 notes:** the notebook downloads GPT-2 (~550 MB) and all-MiniLM-L6-v2 (~90 MB) from Hugging Face on the
first run. Scoring all texts with GPT-2 takes about 15 minutes on a laptop CPU; GPT-2 scores and embeddings are cached in
`data/lm_scores_gpt2.csv` and `data/emb_minilm.npz`, so later runs take a few minutes. No GPU is needed.

To run locally instead: `pip install -r requirements.txt`, put the Kaggle files under `data/`, and run the notebook.

`data/` is not committed (see `.gitignore`).

## 6. Progress log

|Date|Work|
|-|-|
|2026-10|Topic selected (group 65, light).|
|2026-11-09|Repository structure, data loader, feature extraction, baseline models.|
|2026-11-09|EDA run on full data, baseline CV results.|
|2026-11-09|First Kaggle submission.|
|2026-12-07|A2 Part A: GPT-2 perplexity features.|
|2026-12-07|A2 Part B: TF-IDF with test vocabulary, self-training.|
|2026-12-08|A2 Part B: Kaggle late submissions (test vocabulary best so far).|
|2026-12-08|A2 Part C: word-level difference features, gated model; Kaggle submission.|
|2026-12-08|A2 Part D: sentence embeddings, average model.|
|2026-12-09|A2: embedding average on Kaggle (best); final model, comparison, error analysis and conclusion.|

## 7. Kaggle submission history

|Date|Model|Public score|Private score|
|-|-|-|-|
|2026-11-09|A1: TF-IDF char n-gram LogReg|0.87136|0.87030|
|2026-12-08|A2: TF-IDF + test vocabulary|0.87344|0.87713|
|2026-12-08|A2: TF-IDF + self-training|0.87344|0.87030|
|2026-12-08|A2: gated TF-IDF + word-diff|0.85062|0.85494|
|2026-12-09|**A2 final: TF-IDF + embedding average**|**0.87759**|**0.88737**|

Competition closed — evaluated with a Kaggle late submission.

Assignment 1:

![Kaggle late submission](submissions/kaggle_late_submission.png)

Assignment 2:

![Kaggle late submissions, Assignment 2](submissions/kaggle_a2_submissions.png)
