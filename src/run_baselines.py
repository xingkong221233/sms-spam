import argparse
import os
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.common import (RESULTS_DIR, compute_metrics, ensure_dirs, load_split,
                        save_classification_report, save_confusion_matrix,
                        save_json, set_seed)

TOKEN_PATTERN = r"(?u)\b\w+\b"


def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                           token_pattern=TOKEN_PATTERN)


def build_models(balanced):
    cw = "balanced" if balanced else None
    nb_prior = [0.5, 0.5] if balanced else None
    return [
        ("tfidf_nb", "TF-IDF + NaiveBayes",
         Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB(alpha=1.0, class_prior=nb_prior))])),
        ("tfidf_lr", "TF-IDF + LogisticRegression",
         Pipeline([("tfidf", tfidf()),
                   ("clf", LogisticRegression(max_iter=2000, C=1.0, class_weight=cw))])),
        ("tfidf_svm", "TF-IDF + LinearSVC",
         Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(C=1.0, class_weight=cw))])),
    ]


def positive_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balanced", action="store_true",
                        help="use class_weight='balanced' for LR/SVM")
    parser.add_argument("--tag", type=str, default="",
                        help="output name suffix, e.g. _balanced")
    args = parser.parse_args()
    set_seed(args.seed)
    ensure_dirs()

    datasets = {name: load_split(name) for name in ("train", "val", "test")}
    y_train = datasets["train"]["label_id"].tolist()

    for name, display, pipe in build_models(args.balanced):
        if args.balanced:
            display += " (balanced)"
        name += args.tag
        start = time.time()
        pipe.fit(datasets["train"]["text"], y_train)
        train_seconds = time.time() - start

        y_val = datasets["val"]["label_id"].tolist()
        pred_val = pipe.predict(datasets["val"]["text"]).tolist()

        y_test = datasets["test"]["label_id"].tolist()
        pred_test = pipe.predict(datasets["test"]["text"]).tolist()
        score_test = positive_scores(pipe, datasets["test"]["text"]).tolist()

        val_m = compute_metrics(y_val, pred_val)
        test_m = compute_metrics(y_test, pred_test, score_test)
        result = {"model": display, "balanced": args.balanced,
                  "train_seconds": round(train_seconds, 2),
                  "val_f1": round(val_m["f1"], 4)}
        result.update(test_m)
        save_json(result, os.path.join(RESULTS_DIR, "metrics_%s.json" % name))
        save_confusion_matrix(test_m, os.path.join(RESULTS_DIR, "cm_%s.png" % name),
                              "Confusion matrix: " + display)
        save_classification_report(y_test, pred_test,
                                   os.path.join(RESULTS_DIR, "report_%s.txt" % name))
        print("%-28s val_f1=%.4f test_acc=%.4f test_f1=%.4f (%.2fs)" % (
            display, val_m["f1"], test_m["accuracy"], test_m["f1"], train_seconds))


if __name__ == "__main__":
    main()