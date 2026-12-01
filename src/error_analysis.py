import argparse
import os
from argparse import Namespace

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.common import MODELS_DIR, RESULTS_DIR, load_split
from src.run_baselines import build_models
from src.textcnn import SMSDataset, Vocab, build_model, tokenize

NN_DEFAULTS = Namespace(emb_dim=100, num_filters=100, hidden_dim=128, dropout=0.5)


def nn_predict(model_name, tag, vocab, test_df, max_len):
    path = os.path.join(MODELS_DIR, tag + "_best.pt")
    if not os.path.exists(path):
        print("skip (no checkpoint):", path)
        return None, None
    model = build_model(model_name, len(vocab), NN_DEFAULTS)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    loader = DataLoader(SMSDataset(test_df, vocab, max_len), batch_size=64)
    probs = []
    with torch.no_grad():
        for ids, _ in loader:
            probs.extend(torch.softmax(model(ids), dim=1)[:, 1].tolist())
    return [int(p >= 0.5) for p in probs], probs


def truncate(text, n=110):
    return text if len(text) <= n else text[:n] + "..."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--hard-votes", type=int, default=3,
                        help="a sample is 'hard' if at least this many models get it wrong")
    args = parser.parse_args()

    train_df, test_df = load_split("train"), load_split("test")
    y_true = test_df["label_id"].astype(int).tolist()
    vocab = Vocab([tokenize(t) for t in train_df["text"]], min_freq=1)

    predictions, probs = {}, {}
    for model_name in ("lstm", "cnn"):
        pred, prob = nn_predict(model_name, model_name, vocab, test_df, args.max_len)
        if pred is not None:
            predictions[model_name] = pred
            probs[model_name] = prob

    for name, display, pipe in build_models(False):
        pipe.fit(train_df["text"], train_df["label_id"].tolist())
        predictions[display] = pipe.predict(test_df["text"]).tolist()

    rows = []
    for model, pred in predictions.items():
        fn = sum(1 for t, p in zip(y_true, pred) if t == 1 and p == 0)
        fp = sum(1 for t, p in zip(y_true, pred) if t == 0 and p == 1)
        rows.append({"model": model, "FN(spam->ham)": fn,
                     "FP(ham->spam)": fp, "total_errors": fn + fp})
        if model in probs:
            err = test_df[["text", "label_id"]].copy()
            err["pred"] = pred
            err["prob_spam"] = probs[model]
            err = err[err["label_id"] != err["pred"]]
            err["error_type"] = ["FN" if t == 1 else "FP" for t in err["label_id"]]
            err.to_csv(os.path.join(RESULTS_DIR, "errors_%s.csv" % model), index=False)

    summary = pd.DataFrame(rows).sort_values("total_errors")
    print(summary.to_string(index=False))

    vote_matrix = pd.DataFrame({m: [int(t != p) for t, p in zip(y_true, pred)]
                                for m, pred in predictions.items()})
    votes = vote_matrix.sum(axis=1)
    hard_mask = votes >= args.hard_votes
    hard = test_df.loc[hard_mask, ["label_id", "text"]].copy()
    for m, pred in predictions.items():
        hard[m] = [p for p, keep in zip(pred, hard_mask) if keep]
    hard.insert(0, "wrong_votes", votes[hard_mask].tolist())
    hard = hard.sort_values("wrong_votes", ascending=False)
    hard.to_csv(os.path.join(RESULTS_DIR, "hard_samples.csv"), index=False)

    lines = ["# Error analysis", "", "## Error counts per model", "", "```",
             summary.to_string(index=False), "```", "",
             "## Hard samples (wrong by >= %d models): %d" % (args.hard_votes, len(hard)), ""]
    for _, row in hard.head(15).iterrows():
        lines.append("- truth=%s wrong_votes=%d | %s" % (
            "spam" if row["label_id"] == 1 else "ham", row["wrong_votes"],
            truncate(row["text"])))
    lines.append("")
    lines.append("Full lists: results/errors_lstm.csv, results/errors_cnn.csv, results/hard_samples.csv")
    with open(os.path.join(RESULTS_DIR, "error_analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("hard samples:", len(hard), "| saved results/error_analysis.md")


if __name__ == "__main__":
    main()