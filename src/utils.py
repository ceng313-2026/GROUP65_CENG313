"""Generic helpers: hand-crafted text features, seeding, submission writing."""
from __future__ import annotations

import random
import re
import string
import unicodedata

import numpy as np
import pandas as pd

ASCII_LETTERS = set(string.ascii_letters)
WORD_RE = re.compile(r"[A-Za-z']+")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def latin_char_ratio(text: str) -> float:
    """Share of alphabetic characters that are plain Latin (a-z, A-Z).

    This is the organizers' character-level baseline idea: corrupted LLM outputs
    often contain letters from other scripts (Cyrillic, CJK, accented words...).
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c in ASCII_LETTERS for c in letters) / len(letters)


def text_features(text: str) -> dict:
    """Simple, interpretable statistics of one text."""
    words = text.split()
    n_chars = len(text)
    n_words = len(words)
    alpha_words = WORD_RE.findall(text)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    non_ascii = sum(ord(c) > 127 for c in text)
    return {
        "n_chars": n_chars,
        "n_words": n_words,
        "n_sentences": len(sentences),
        "avg_word_len": np.mean([len(w) for w in alpha_words]) if alpha_words else 0.0,
        "avg_sent_len": n_words / max(len(sentences), 1),
        "type_token_ratio": len({w.lower() for w in alpha_words}) / max(len(alpha_words), 1),
        "latin_ratio": latin_char_ratio(text),
        "non_ascii_ratio": non_ascii / max(n_chars, 1),
        "digit_ratio": sum(c.isdigit() for c in text) / max(n_chars, 1),
        "punct_ratio": sum(c in string.punctuation for c in text) / max(n_chars, 1),
        "upper_ratio": sum(c.isupper() for c in text) / max(n_chars, 1),
        "exclam_count": text.count("!"),
        "newline_count": text.count("\n"),
        "symbol_ratio": sum(unicodedata.category(c).startswith("S") for c in text) / max(n_chars, 1),
    }


def features_frame(texts) -> pd.DataFrame:
    return pd.DataFrame([text_features(t) for t in texts])


def save_submission(ids, real_text_id, path: str = "submission.csv") -> pd.DataFrame:
    """Write a Kaggle submission file with columns: id, real_text_id (1 or 2)."""
    sub = pd.DataFrame({"id": ids, "real_text_id": np.asarray(real_text_id, dtype=int)})
    sub.to_csv(path, index=False)
    return sub


# ----------------------------------------------------------------------------
# Assignment 2: language-model (perplexity) features
# ----------------------------------------------------------------------------
LM_FEATURES = ["lm_mean_logprob", "lm_std_logprob", "lm_p05_logprob", "lm_frac_surprise"]


def load_causal_lm(model_name: str = "gpt2"):
    """Load a pre-trained causal language model and its tokenizer (CPU is enough).

    The model is only used to *read* texts (no training), so it runs in eval mode
    and scoring is done without gradients.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def lm_scores_one(text: str, tokenizer, model, max_tokens: int = 512) -> dict:
    """How "natural" one text looks to the language model.

    For every token the model gives the log-probability of that token given the
    previous ones. Fluent, coherent text gets high (close to 0) log-probabilities;
    random words, wrong terms or broken grammar get very negative ones.

    Returns
      lm_mean_logprob  : average token log-probability (= -log perplexity); higher = more natural
      lm_std_logprob   : how uneven the text is (sudden surprising tokens raise it)
      lm_p05_logprob   : the 5% most surprising tokens (low tail)
      lm_frac_surprise : share of tokens with log-probability below -10 (very unexpected)
      lm_n_tokens      : number of tokens that were scored
    """
    import torch

    empty = {k: np.nan for k in LM_FEATURES} | {"lm_n_tokens": 0}
    if not text or not text.strip():
        return empty
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][: max_tokens - 1]
    start = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    ids = torch.tensor([[start] + ids])
    if ids.shape[1] < 2:
        return empty
    with torch.no_grad():
        logits = model(ids).logits[0, :-1].float()
        logprobs = torch.log_softmax(logits, dim=-1)
        token_lp = logprobs.gather(1, ids[0, 1:].unsqueeze(1)).squeeze(1).cpu().numpy()
    return {
        "lm_mean_logprob": float(token_lp.mean()),
        "lm_std_logprob": float(token_lp.std()),
        "lm_p05_logprob": float(np.percentile(token_lp, 5)),
        "lm_frac_surprise": float((token_lp < -10).mean()),
        "lm_n_tokens": int(len(token_lp)),
    }


def compute_lm_scores(splits: dict, cache_path: str, model_name: str = "gpt2",
                      max_tokens: int = 512, tokenizer=None, model=None) -> pd.DataFrame:
    """Score every text of every split once and cache the result as CSV.

    `splits` maps a split name to its pair DataFrame, e.g. {"train": train, "test": test}.
    Scoring ~2,300 texts takes 10-30 minutes on a laptop CPU, so the result is saved
    to `cache_path` (inside data/, which is not committed) and simply re-loaded
    on the next run.
    """
    import os
    from tqdm.auto import tqdm

    if os.path.exists(cache_path):
        return pd.read_csv(cache_path)
    if model is None:
        tokenizer, model = load_causal_lm(model_name)
    rows = []
    for split, df in splits.items():
        for _, r in tqdm(df.iterrows(), total=len(df), desc=f"LM scores ({split})"):
            for k in (1, 2):
                rows.append({"split": split, "id": r["id"], "file": k,
                             **lm_scores_one(r[f"text_{k}"], tokenizer, model, max_tokens)})
    scores = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    scores.to_csv(cache_path, index=False)
    return scores


def attach_text_scores(df: pd.DataFrame, scores: pd.DataFrame, split: str,
                       columns=None) -> pd.DataFrame:
    """Add per-text scores to the pair table as <column>_1 and <column>_2."""
    columns = columns or [c for c in scores.columns if c not in ("split", "id", "file")]
    s = scores[scores["split"] == split]
    out = df.copy()
    for k in (1, 2):
        part = s[s["file"] == k][["id", *columns]].rename(columns={c: f"{c}_{k}" for c in columns})
        out = out.merge(part, on="id", how="left")
    return out


# ----------------------------------------------------------------------------
# Assignment 2: word-level difference ("diff") features for near-copy pairs
# ----------------------------------------------------------------------------
import difflib
from collections import Counter

DIFF_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*|\d[\d.,]*")
_BRITISH_RE = re.compile(r"(?:[^aeiou]re|our|ise|ised|ising|isation|yse|lled|lling)$")
DIFF_FEATURES = ["n", "wlen", "cap", "acr", "dig", "rare", "logf", "brit"]
_diff_cache: dict = {}


def corpus_word_counts(texts) -> Counter:
    """Lower-cased word counts over a corpus (used to tell common words from rare ones)."""
    return Counter(w.lower() for t in texts for w in DIFF_TOKEN_RE.findall(t))


def _side_features(words, counts: Counter, total: int) -> dict:
    """Statistics of the words that appear only on one side of a pair."""
    if not words:
        return dict.fromkeys(DIFF_FEATURES, 0.0)
    lw = [w.lower() for w in words]
    logf = np.array([np.log((counts[w] + 1) / total) for w in lw])
    long_words = [w for w in lw if len(w) > 4]
    return {
        "n": np.log1p(len(words)),                                         # how much was changed
        "wlen": float(np.mean([len(w) for w in words])),                    # word length
        "cap": float(np.mean([w[0].isupper() for w in words])),             # names / proper nouns
        "acr": float(np.mean([len(w) >= 2 and w.isupper() for w in words])),  # acronyms (AO, VLT)
        "dig": float(np.mean([any(c.isdigit() for c in w) for w in words])),  # numbers
        "rare": float(np.mean(logf < np.log(3 / total))),                   # words seen < 3 times in the corpus
        "logf": float(logf.mean()),                                         # average word frequency (log)
        "brit": float(np.mean([bool(_BRITISH_RE.search(w)) for w in long_words])) if long_words else 0.0,
    }


def word_diff_features(text_a: str, text_b: str, counts: Counter) -> dict:
    """Align two texts word by word and describe only the parts that differ.

    Returns `sim` (share of matching words, 0..1) and, for every statistic in
    DIFF_FEATURES, the value for text_a's changed words minus text_b's changed words.
    """
    key = (text_a, text_b)
    if key in _diff_cache:
        return _diff_cache[key]
    A, B = DIFF_TOKEN_RE.findall(text_a), DIFF_TOKEN_RE.findall(text_b)
    sm = difflib.SequenceMatcher(None, [w.lower() for w in A], [w.lower() for w in B], autojunk=False)
    only_a, only_b = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "equal":
            only_a += A[i1:i2]
            only_b += B[j1:j2]
    total = max(sum(counts.values()), 1)
    fa, fb = _side_features(only_a, counts, total), _side_features(only_b, counts, total)
    out = {k: fa[k] - fb[k] for k in DIFF_FEATURES}
    out["sim"] = sm.ratio() if (A and B) else 0.0
    _diff_cache[key] = out
    return out


def word_diff_table(df: pd.DataFrame, counts: Counter) -> pd.DataFrame:
    return pd.DataFrame([word_diff_features(a, b, counts) for a, b in zip(df["text_1"], df["text_2"])],
                        index=df.index)


# ----------------------------------------------------------------------------
# Assignment 2: sentence embeddings (meaning vectors)
# ----------------------------------------------------------------------------
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def compute_text_embeddings(splits: dict, cache_path: str, model_name: str = EMB_MODEL,
                            model=None, batch_size: int = 32) -> dict:
    """Encode every text of every split into a fixed-size "meaning" vector and cache it.

    Uses a pre-trained sentence encoder (default: all-MiniLM-L6-v2, 384 dimensions,
    ~90 MB). Vectors are L2-normalised, so the dot product of two vectors is their
    cosine similarity. The model reads at most its first 256 word pieces of a text.

    Returns a dict with arrays "split", "id", "file_no" and "emb" (n_texts x dim),
    saved as a compressed .npz file in data/ (not committed).
    """
    import os

    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name, device="cpu")
    keys, texts = [], []
    for split, df in splits.items():
        for _, r in df.iterrows():
            for k in (1, 2):
                keys.append((split, int(r["id"]), k))
                texts.append(r[f"text_{k}"])
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                       normalize_embeddings=True, convert_to_numpy=True)
    store = {"split": np.array([k[0] for k in keys]), "id": np.array([k[1] for k in keys]),
             "file_no": np.array([k[2] for k in keys]), "emb": np.asarray(emb, dtype=np.float32)}
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.savez_compressed(cache_path, **store)
    return store


def pair_embeddings(df: pd.DataFrame, store: dict, split: str):
    """Return (E1, E2): the embedding of text_1 and text_2 for every row of df, in order."""
    index = {(s, int(i), int(f)): n for n, (s, i, f) in
             enumerate(zip(store["split"], store["id"], store["file_no"]))}
    e1 = np.stack([store["emb"][index[(split, int(i), 1)]] for i in df["id"]])
    e2 = np.stack([store["emb"][index[(split, int(i), 2)]] for i in df["id"]])
    return e1, e2
