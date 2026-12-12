"""Unicode character n-grams and a multinomial Naive Bayes model."""
from collections import Counter, defaultdict
import json
from math import log
from pathlib import Path
import unicodedata


def normalize(text):
    clean = []
    for c in unicodedata.normalize("NFC", text.casefold()):
        if c.isalpha() or unicodedata.category(c).startswith("M"):
            clean.append(c)
        else:
            clean.append(" ")
    return " ".join("".join(clean).split())


def features(text):
    counts = Counter()
    for word in normalize(text).split():
        padded = "^" + word + "$"
        counts.update(word)
        for n in (2, 3, 4):
            counts.update(padded[i:i+n] for i in range(len(padded)-n+1))
    return counts


def read_rows(path):
    """Reject malformed labels, empty rows and normalized duplicates."""
    rows = []
    seen = set()
    for i, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        label, _, text = line.partition("\t")
        norm = normalize(text)
        if not label.strip() or not norm or "\t" in text or label.strip() == "Unknown":
            raise ValueError(f"{path}, line {i}: expected language, tab and text.")
        if norm in seen:
            raise ValueError(f"{path}, line {i}: duplicate sentence.")
        seen.add(norm)
        rows.append((label.strip(), text))
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


class Detector:
    def __init__(self, counts, alpha=0.2):
        if len(counts) < 2 or not 0 < alpha <= 100:
            raise ValueError("Use two or more languages and positive smoothing up to 100.")
        self.counts = counts
        self.alpha = alpha
        self.vocab = set().union(*counts.values())
        if not self.vocab or not all(counts.values()):
            raise ValueError("Every language needs training features.")
        self.log_norm = {label: log(sum(c.values()) + alpha * len(self.vocab))
                         for label, c in counts.items()}

    @classmethod
    def fit(cls, rows, alpha=0.2):
        counts = defaultdict(Counter)
        for label, sentence in rows:
            counts[label].update(features(sentence))
        return cls(dict(counts), alpha)

    def rank(self, text):
        letters = [c for c in normalize(text) if c.isalpha()]
        if len(letters) < 3 or sum(c in self.vocab for c in letters) < 0.5 * len(letters):
            return []
        obs = {k: v for k, v in features(text).items() if k in self.vocab}
        if not any(len(k) > 1 for k in obs):
            return []
        total = sum(obs.values())
        scores = []
        # Equal class priors cancel when comparing log likelihoods.
        for label, counts in self.counts.items():
            score = sum(n * (log(counts.get(key, 0) + self.alpha) - self.log_norm[label])
                        for key, n in obs.items())
            scores.append((label, score / total))
        return sorted(scores, key=lambda item: (-item[1], item[0]))

    def predict(self, text):
        results = self.rank(text)
        if not results or results[0][1] == results[1][1]:
            return "Unknown"
        return results[0][0]

    def save(self, path):
        payload = {"version": 1, "alpha": self.alpha, "counts": self.counts}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True),
                              encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("Unsupported model format.")
        return cls(data["counts"], data["alpha"])


def evaluate(model, training, test):
    seen = {normalize(sentence) for _, sentence in training}
    if any(normalize(text) in seen for _, text in test):
        raise ValueError("Training and test sets overlap.")
    if set(model.counts) != {label for label, _ in test}:
        raise ValueError("Test labels must match the training languages.")
    matrix = defaultdict(Counter)
    errors = []
    for label, sentence in test:
        guess = model.predict(sentence)
        matrix[label][guess] += 1
        if guess != label:
            errors.append((label, guess, sentence))
    return matrix, errors
