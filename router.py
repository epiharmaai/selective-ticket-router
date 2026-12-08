"""Train and evaluate a selective English support-ticket classifier."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

HERE = Path(__file__).resolve().parent
REVIEW = "review"
REVIEW_COST = 1
MISROUTE_COST = 4


def load_data():
    splits = {key: [] for key in ("train", "valid", "test", "challenge")}
    seen = set()
    for line in (HERE / "tickets.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        split, label, ticket = line.split("|", 2)
        normalized = " ".join(ticket.casefold().split())
        if normalized in seen:
            raise ValueError(f"Duplicate ticket across dataset: {ticket}")
        seen.add(normalized)
        splits[split].append((label, ticket))
    return splits


def fit(rows):
    if any(label == REVIEW for label, _ in rows):
        raise ValueError("Review is a decision, not a training class")
    model = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])),
        ("classifier", LogisticRegression(C=8.0, max_iter=500, random_state=7)),
    ])
    model.fit([ticket for _, ticket in rows], [label for label, _ in rows])
    return model


def score(model, tickets):
    proba = model.predict_proba(tickets)
    best = proba.argmax(axis=1)
    return list(zip(model.classes_[best], proba.max(axis=1)))


def decide(candidate, confidence, threshold):
    return str(candidate) if confidence >= threshold else REVIEW


def measure(rows, scores, threshold):
    decisions = [decide(candidate, confidence, threshold) for candidate, confidence in scores]
    truth = [label for label, _ in rows]
    routed = sum(label != REVIEW for label in decisions)
    wrong = sum(pred != REVIEW and pred != label for pred, label in zip(decisions, truth, strict=True))
    ood = sum(label == REVIEW for label in truth)
    ood_routed = sum(label == REVIEW and pred != REVIEW for pred, label in zip(decisions, truth, strict=True))
    reviewed = len(rows) - routed
    return {
        "tickets": len(rows), "routed": routed, "reviewed": reviewed,
        "misrouted": wrong, "coverage": routed / len(rows),
        "accuracy_if_routed": (routed - wrong) / routed if routed else None,
        "review_gold": ood, "review_gold_misrouted": ood_routed,
        "total_cost": MISROUTE_COST * wrong + REVIEW_COST * reviewed,
    }


def select_threshold(rows, scores):
    # With >=, these boundaries enumerate every possible policy on validation.
    candidates = sorted({0.0, *(float(np.nextafter(s, np.inf)) for _, s in scores)})
    return min(candidates, key=lambda threshold: (measure(rows, scores, threshold)["total_cost"], -threshold))


def run():
    splits = load_data()
    model = fit(splits["train"])
    validation = splits["valid"]
    threshold = select_threshold(validation, score(model, [x for _, x in validation]))
    return splits, model, threshold


def benchmark(splits, model, threshold):
    report = {
        "split_sizes": {key: len(rows) for key, rows in splits.items()},
        "validation_threshold": threshold,
        "cost": {"review": REVIEW_COST, "misroute": MISROUTE_COST},
    }
    for key in ("valid", "test", "challenge"):
        rows = splits[key]
        scores = score(model, [x for _, x in rows])
        report[key] = {
            "always_route": measure(rows, scores, 0.0),
            "selective": measure(rows, scores, threshold),
            "always_review": measure(rows, scores, 1.01),
        }
        if key != "valid":
            report[f"{key}_misroutes"] = [
                {"ticket": ticket, "gold": label, "routed_to": str(candidate), "max_probability": float(p)}
                for (label, ticket), (candidate, p) in zip(rows, scores, strict=True)
                if decide(candidate, p, threshold) not in (REVIEW, label)
            ]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--text")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.text is not None and not args.text.strip():
        parser.error("--text must not be blank")
    splits, model, threshold = run()
    if args.evaluate:
        result = benchmark(splits, model, threshold)
    else:
        candidate, p = score(model, [args.text])[0]
        result = {"decision": decide(candidate, p, threshold), "candidate": str(candidate),
                  "max_probability": float(p), "threshold": threshold}
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
