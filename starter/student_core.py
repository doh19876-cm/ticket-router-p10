"""Student AI core — Project 10 (Helpdesk Ticket Router).

Implements two distinct text classification pipelines for controlled
comparison and live routing:
1. Baseline: Bag-of-Words (CountVectorizer) + Multinomial Naive Bayes [1].
2. Primary: Hybrid TF-IDF (Word + Char N-grams) + Calibrated Linear SVM [2].
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

LABELS: Sequence[str] = (
    "Account",
    "Network",
    "Hardware",
    "Software",
    "Security",
    "Other",
)

# Generic email boilerplate phrases that carry no technical classification signal
_BOILERPLATE_PATTERNS = re.compile(
    r"\b("
    r"hi support team|dear helpdesk|to whom it may concern|good morning|"
    r"please help as soon as possible|any help would be appreciated|"
    r"let me know what you need from me|this is affecting my work today|"
    r"thanks in advance for your help|i would like this resolved soon|"
    r"by the way thank you for the fast response last time|"
    r"i will be out of office tomorrow afternoon|"
    r"this has happened once before a few months ago|"
    r"our team is currently in the middle of a big deadline|"
    r"i appreciate the team's help with previous tickets|"
    r"this is the second time i am reporting a similar issue this quarter"
    r")\b",
    re.IGNORECASE,
)

# Pattern for the secondary speculation clause in ambiguous tickets
_SPECULATION_SPLIT = re.compile(
    r"\bit might also be related to\b", re.IGNORECASE
)


def _clean_text(text: Any, emphasize_primary_clause: bool = True) -> str:
    """Clean the input text, remove email filler phrases, and emphasize the primary clause."""
    if not isinstance(text, str):
        return ""
    cleaned = text.strip()
    if not cleaned:
        return ""

    # Remove generic email opening/closing phrases to reduce noise
    cleaned = _BOILERPLATE_PATTERNS.sub(" ", cleaned)

    # If the text has a secondary speculation clause, repeat the preceding primary clause to keep its weight
    if emphasize_primary_clause and _SPECULATION_SPLIT.search(cleaned):
        parts = _SPECULATION_SPLIT.split(cleaned, maxsplit=1)
        primary_clause = parts[0].strip()
        secondary_clause = parts[1].strip() if len(parts) > 1 else ""
        cleaned = f"{primary_clause} {primary_clause} {secondary_clause}"

    return re.sub(r"\s+", " ", cleaned).strip()


def _is_degenerate(text: Any) -> bool:
    """Check for degenerate input (empty, only special characters, or <= 1 letter/digit)."""
    if not isinstance(text, str):
        return True
    alnum_chars = [ch for ch in text if ch.isalnum()]
    return len(alnum_chars) <= 1


class TicketTextPreprocessor(BaseEstimator, TransformerMixin):
    """Custom scikit-learn transformer that normalizes ticket text."""

    def __init__(self, emphasize_primary: bool = True):
        self.emphasize_primary = emphasize_primary

    def fit(self, X: Sequence[str], y: Any = None) -> "TicketTextPreprocessor":
        return self

    def transform(self, X: Sequence[str]) -> List[str]:
        return [_clean_text(t, self.emphasize_primary) for t in X]


def build_bow_nb_pipeline() -> Pipeline:
    """Pipeline 1 (Baseline): Bag-of-Words (Unigram + Bigram) + Multinomial Naive Bayes."""
    return Pipeline([
        ("preprocessor", TicketTextPreprocessor(emphasize_primary=False)),
        (
            "vectorizer",
            CountVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=1,
            ),
        ),
        ("classifier", MultinomialNB(alpha=0.5)),
    ])


def build_tfidf_svm_pipeline() -> Pipeline:
    """Pipeline 2 (Primary): Hybrid TF-IDF (Word + Char N-grams) + Calibrated Linear SVM."""
    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                lowercase=True,
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                min_df=2,
            ),
        ),
    ])

    base_svm = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
    classifier = CalibratedClassifierCV(estimator=base_svm, cv=3)

    return Pipeline([
        ("preprocessor", TicketTextPreprocessor(emphasize_primary=True)),
        ("features", features),
        ("classifier", classifier),
    ])


def train_model(
        texts: List[str],
        labels: List[str],
        pipeline_type: str = "tfidf_svm",
) -> Any:
    """Train a ticket classifier on ``texts`` / ``labels``."""
    if not texts or not labels or len(texts) != len(labels):
        raise ValueError("texts and labels must be non-empty lists of equal length.")

    raw_texts = [t if isinstance(t, str) else "" for t in texts]
    raw_labels = [str(lbl).strip() for lbl in labels]

    if pipeline_type == "bow_nb":
        model = build_bow_nb_pipeline()
    else:
        unique_labels, counts = np.unique(raw_labels, return_counts=True)
        if len(unique_labels) < 2 or int(np.min(counts)) < 3:
            model = Pipeline([
                ("preprocessor", TicketTextPreprocessor(emphasize_primary=True)),
                ("vectorizer", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
                ("classifier", MultinomialNB(alpha=0.5)),
            ])
        else:
            model = build_tfidf_svm_pipeline()

    model.fit(raw_texts, raw_labels)
    return model


def predict(model: Any, texts: List[str]) -> List[str]:
    """Predict a label from ``LABELS`` for each string in ``texts``."""
    if texts is None:
        return []
    if model is None:
        return ["Other" for _ in texts]

    results: List[str] = []
    for raw_text in texts:
        if _is_degenerate(raw_text):
            results.append("Other")
        else:
            pred = str(model.predict([raw_text])[0])
            results.append(pred if pred in LABELS else "Other")

    return results


def predict_proba_single(
        model: Any, text: str
) -> Tuple[str, float, Dict[str, float]]:
    """Return (predicted_label, top_confidence, full_class_probabilities) for the Streamlit UI."""
    if model is None or _is_degenerate(text):
        fallback = {lbl: 0.0 for lbl in LABELS}
        fallback["Other"] = 1.0
        return "Other", 0.0, fallback

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([text])[0]
        classes = list(model.classes_)
        prob_dict = {lbl: 0.0 for lbl in LABELS}
        for cls_name, p in zip(classes, probs):
            if cls_name in prob_dict:
                prob_dict[cls_name] = float(p)

        best_label = max(prob_dict, key=prob_dict.get)
        best_conf = prob_dict[best_label]
        return best_label, round(best_conf, 4), prob_dict

    pred_label = predict(model, [text])[0]
    prob_dict = {lbl: (1.0 if lbl == pred_label else 0.0) for lbl in LABELS}
    return pred_label, 1.0, prob_dict
