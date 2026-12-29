"""Baseline models for the pairwise task "which of the two texts is real?".

Every model follows the same tiny interface:
    model.fit(df)              # df has text_1, text_2, real_text_id
    model.predict(df) -> array of 1 / 2 (the predicted real_text_id)

Key idea for the ML baselines: we build features as   f(text_1) - f(text_2).
If we swap the two texts, the features flip sign and the label flips too.
We use this symmetry to double the (very small) training set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import get_target
from .utils import features_frame, latin_char_ratio


def _to_real_id(prob_first_is_real: np.ndarray) -> np.ndarray:
    return np.where(prob_first_is_real >= 0.5, 1, 2)


# ----------------------------------------------------------------------------
# 1) Trivial baselines
# ----------------------------------------------------------------------------
class RandomBaseline:
    """Coin flip. Any real model must beat ~50%."""

    name = "Random guess"

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, df):
        return self

    def predict(self, df):
        rng = np.random.default_rng(self.seed)
        return rng.integers(1, 3, size=len(df))


class MajorityBaseline:
    """Always predict the most frequent label seen in training."""

    name = "Majority class"

    def fit(self, df):
        self.label_ = int(df["real_text_id"].mode()[0])
        return self

    def predict(self, df):
        return np.full(len(df), self.label_)


# ----------------------------------------------------------------------------
# 2) Rule-based baseline (idea from the organizers' public notebook)
# ----------------------------------------------------------------------------
class LatinRatioBaseline:
    """The text with the higher share of Latin letters is predicted as real."""

    name = "Rule: higher Latin-char ratio"

    def fit(self, df):
        return self

    def predict(self, df):
        r1 = df["text_1"].map(latin_char_ratio).values
        r2 = df["text_2"].map(latin_char_ratio).values
        return np.where(r1 >= r2, 1, 2)


# ----------------------------------------------------------------------------
# 3) Hand-crafted features + Logistic Regression
# ----------------------------------------------------------------------------
class FeatureDiffLR:
    """Logistic Regression on differences of simple text statistics."""

    name = "LogReg on handcrafted feature differences"

    def __init__(self, C: float = 1.0):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))

    @staticmethod
    def _diff(df) -> np.ndarray:
        f1 = features_frame(df["text_1"])
        f2 = features_frame(df["text_2"])
        return (f1 - f2).values

    def fit(self, df):
        X = self._diff(df)
        y = get_target(df)
        # symmetry augmentation: swapped pair -> negated features, flipped label
        self.model.fit(np.vstack([X, -X]), np.concatenate([y, 1 - y]))
        return self

    def predict_proba_first(self, df):
        return self.model.predict_proba(self._diff(df))[:, 1]

    def predict(self, df):
        return _to_real_id(self.predict_proba_first(df))

    def feature_importance(self) -> pd.Series:
        cols = features_frame(["x"]).columns
        coefs = self.model[-1].coef_[0]
        return pd.Series(coefs, index=cols).sort_values(key=np.abs, ascending=False)


# ----------------------------------------------------------------------------
# 4) TF-IDF (character n-grams) + Logistic Regression
# ----------------------------------------------------------------------------
class TfidfDiffLR:
    """TF-IDF vectors of both texts, the model sees vec(text_1) - vec(text_2)."""

    name = "LogReg on TF-IDF char n-gram differences"

    def __init__(self, C: float = 5.0, analyzer: str = "char_wb", ngram_range=(2, 4),
                 extra_texts=None):
        self.vectorizer = TfidfVectorizer(
            analyzer=analyzer, ngram_range=ngram_range, min_df=2, sublinear_tf=True
        )
        self.clf = LogisticRegression(C=C, max_iter=5000)
        # Assignment 2: optional unlabeled texts (e.g. the test set) used only to build
        # the TF-IDF vocabulary and IDF weights -- their labels are never used.
        self.extra_texts = extra_texts

    def _diff(self, df):
        return self.vectorizer.transform(df["text_1"]) - self.vectorizer.transform(df["text_2"])

    def fit(self, df):
        corpus = pd.concat([df["text_1"], df["text_2"]])
        if self.extra_texts is not None:
            corpus = pd.concat([corpus, pd.Series(list(self.extra_texts))])
        self.vectorizer.fit(corpus)
        X = self._diff(df)
        y = get_target(df)
        from scipy.sparse import vstack

        self.clf.fit(vstack([X, -X]), np.concatenate([y, 1 - y]))
        return self

    def predict_proba_first(self, df):
        return self.clf.predict_proba(self._diff(df))[:, 1]

    def predict(self, df):
        return _to_real_id(self.predict_proba_first(df))


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def cross_validate(model_factory, df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> dict:
    """Stratified K-fold accuracy (the competition metric is plain accuracy)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    oof = np.zeros(len(df), dtype=int)
    for tr_idx, va_idx in skf.split(df, df["real_text_id"]):
        model = model_factory().fit(df.iloc[tr_idx])
        pred = model.predict(df.iloc[va_idx])
        oof[va_idx] = pred
        scores.append(np.mean(pred == df["real_text_id"].values[va_idx]))
    return {"mean": float(np.mean(scores)), "std": float(np.std(scores)), "folds": scores, "oof": oof}


ALL_BASELINES = {
    "random": RandomBaseline,
    "majority": MajorityBaseline,
    "latin_rule": LatinRatioBaseline,
    "feature_lr": FeatureDiffLR,
    "tfidf_lr": TfidfDiffLR,
}


# ----------------------------------------------------------------------------
# Assignment 2: language-model based models
# The pair DataFrame must already contain the LM columns
# (see src.utils.attach_text_scores), e.g. lm_mean_logprob_1 / lm_mean_logprob_2.
# ----------------------------------------------------------------------------
class PerplexityRule:
    """No training: the text that the language model finds more natural is real.

    An empty text cannot be scored (NaN); it is treated as the least natural one.
    """

    name = "Rule: lower perplexity (GPT-2)"

    def __init__(self, column: str = "lm_mean_logprob"):
        self.column = column

    def fit(self, df):
        return self

    def predict(self, df):
        s1 = df[f"{self.column}_1"].fillna(-np.inf).values
        s2 = df[f"{self.column}_2"].fillna(-np.inf).values
        return np.where(s1 >= s2, 1, 2)


class SelfTrainingTfidf:
    """TF-IDF-diff LogReg that also learns from the *unlabeled* test pairs (self-training).

    1. Build the TF-IDF vocabulary from the training texts **and** the unlabeled texts,
       so n-grams that only appear in the test set get a representation.
    2. Train on the labeled pairs.
    3. Predict the unlabeled pairs; keep the most confident fraction (`keep`) and add them
       to the training data with their predicted label ("pseudo-labels").
    4. Retrain; repeat for `rounds` rounds (pseudo-labels are re-predicted every round).

    The test labels are never used -- only the test *texts*, which every participant has.
    """

    name = "Self-training TF-IDF LogReg (+ unlabeled test pairs)"

    def __init__(self, unlabeled: pd.DataFrame, rounds: int = 2, keep: float = 0.5, C: float = 5.0):
        self.unlabeled, self.rounds, self.keep, self.C = unlabeled, rounds, keep, C
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                          min_df=2, sublinear_tf=True)

    def _diff(self, df):
        return self.vectorizer.transform(df["text_1"]) - self.vectorizer.transform(df["text_2"])

    def _train(self, X, y):
        from scipy.sparse import vstack
        return LogisticRegression(C=self.C, max_iter=5000).fit(vstack([X, -X]), np.concatenate([y, 1 - y]))

    def fit(self, df):
        from scipy.sparse import vstack
        u = self.unlabeled
        self.vectorizer.fit(pd.concat([df["text_1"], df["text_2"], u["text_1"], u["text_2"]]))
        X, y = self._diff(df), get_target(df)
        Xu = self._diff(u)
        self.clf = self._train(X, y)
        self.n_pseudo_ = 0
        for _ in range(self.rounds):
            p = self.clf.predict_proba(Xu)[:, 1]
            margin = np.abs(p - 0.5)
            sel = margin >= np.quantile(margin, 1 - self.keep)
            self.clf = self._train(vstack([X, Xu[sel]]), np.concatenate([y, (p[sel] >= 0.5).astype(int)]))
            self.n_pseudo_ = int(sel.sum())
        return self

    def predict_proba_first(self, df):
        return self.clf.predict_proba(self._diff(df))[:, 1]

    def predict(self, df):
        return _to_real_id(self.predict_proba_first(df))


class WordDiffLR:
    """Logistic regression on the word-level difference features (src.utils.word_diff_table)."""

    name = "Word-diff LogReg"

    def __init__(self, counts, C: float = 0.5):
        from .utils import DIFF_FEATURES
        self.counts, self.cols = counts, DIFF_FEATURES
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))

    def _X(self, df):
        from .utils import word_diff_table
        return word_diff_table(df, self.counts)[self.cols].values

    def fit(self, df):
        X, y = self._X(df), get_target(df)
        self.model.fit(np.vstack([X, -X]), np.concatenate([y, 1 - y]))
        return self

    def predict_proba_first(self, df):
        return self.model.predict_proba(self._X(df))[:, 1]

    def predict(self, df):
        return _to_real_id(self.predict_proba_first(df))


class GatedModel:
    """Use TF-IDF (+ test vocabulary) everywhere, but for near-copy pairs
    (word similarity above `threshold`) average it with the word-diff model.

    Motivation: TF-IDF is almost perfect on pairs whose texts are clearly different,
    but weak on pairs where the fake is a light paraphrase of the real text.
    """

    name = "Gated: TF-IDF + word-diff on near-copies"

    def __init__(self, extra_texts, counts, threshold: float = 0.5, weight: float = 0.5):
        self.extra_texts, self.counts = extra_texts, counts
        self.threshold, self.weight = threshold, weight

    def fit(self, df):
        self.tfidf = TfidfDiffLR(extra_texts=self.extra_texts).fit(df)
        self.diff = WordDiffLR(self.counts).fit(df)
        return self

    def predict_proba_first(self, df):
        from .utils import word_diff_table
        p_t = self.tfidf.predict_proba_first(df)
        p_d = self.diff.predict_proba_first(df)
        near = word_diff_table(df, self.counts)["sim"].values > self.threshold
        return np.where(near, (1 - self.weight) * p_t + self.weight * p_d, p_t)

    def predict(self, df):
        return _to_real_id(self.predict_proba_first(df))


# ----------------------------------------------------------------------------
# Assignment 2: embedding-based models
# The pair DataFrame must carry the embeddings as columns "emb_1" / "emb_2"
# (one numpy vector per row), see the notebook.
# ----------------------------------------------------------------------------
def _emb(df, k):
    return np.stack(df[f"emb_{k}"].values)


class CentroidRule:
    """No training on labels: the text whose meaning is closer to the "typical" text of the
    corpus (the mean embedding of all texts, train and test) is predicted as real.

    Off-topic fakes (dinosaurs, children's stories ...) should be far from the centroid.
    """

    name = "Rule: closer to corpus centroid (embeddings)"

    def __init__(self, centroid):
        self.c = centroid / np.linalg.norm(centroid)

    def fit(self, df):
        return self

    def predict(self, df):
        return np.where(_emb(df, 1) @ self.c >= _emb(df, 2) @ self.c, 1, 2)


class EmbDiffLR:
    """Logistic regression on the difference of the two embeddings (strongly regularised)."""

    name = "Embedding-diff LogReg"

    def __init__(self, C: float = 0.1):
        self.clf = LogisticRegression(C=C, max_iter=5000)

    def fit(self, df):
        X, y = _emb(df, 1) - _emb(df, 2), get_target(df)
        self.clf.fit(np.vstack([X, -X]), np.concatenate([y, 1 - y]))
        return self

    def predict_proba_first(self, df):
        return self.clf.predict_proba(_emb(df, 1) - _emb(df, 2))[:, 1]

    def predict(self, df):
        return _to_real_id(self.predict_proba_first(df))


class AverageModel:
    """Average the predicted probabilities of several models (soft voting)."""

    def __init__(self, makers, weights=None, name="Average"):
        self.makers, self.weights, self.name = makers, weights, name

    def fit(self, df):
        self.models = [m().fit(df) for m in self.makers]
        return self

    def predict_proba_first(self, df):
        P = np.stack([m.predict_proba_first(df) for m in self.models])
        w = np.ones(len(P)) if self.weights is None else np.asarray(self.weights, float)
        return (w[:, None] * P).sum(0) / w.sum()

    def predict(self, df):
        return _to_real_id(self.predict_proba_first(df))
