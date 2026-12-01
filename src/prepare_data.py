import argparse
import os

import pandas as pd
from sklearn.model_selection import train_test_split

from src.common import (PROCESSED_DIR, RAW_DIR, RESULTS_DIR, ensure_dirs,
                        save_json, set_seed)


def load_raw():
    # 手写解析：文本里含双引号，CSV 解析器会误判引号语法
    candidates = [os.path.join(RAW_DIR, "sms.tsv"),
                  os.path.join(RAW_DIR, "SMSSpamCollection")]
    for path in candidates:
        if os.path.exists(path):
            rows = []
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.rstrip("\r\n")
                    if not line:
                        continue
                    label, _, text = line.partition("\t")
                    rows.append((label, text))
            df = pd.DataFrame(rows, columns=["label", "text"])
            return df, path
    raise FileNotFoundError("No raw data found under " + RAW_DIR +
                            " (expect sms.tsv or SMSSpamCollection)")


def clean(df):
    n_raw = len(df)
    df = df.copy()
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])]
    df["text"] = (df["text"].str.replace("\r", " ", regex=False)
                  .str.replace(r"\s+", " ", regex=True).str.strip())
    df = df[df["text"] != ""]
    n_before_dedup = len(df)
    df = df.drop_duplicates(subset="text", keep="first")
    n_dup = n_before_dedup - len(df)
    conflicts = df.groupby("text")["label"].nunique()
    bad = conflicts[conflicts > 1].index
    df = df[~df["text"].isin(bad)]
    df["label_id"] = (df["label"] == "spam").astype(int)
    stats = {
        "raw_rows": n_raw,
        "duplicates_removed": int(n_dup),
        "conflicting_labels_removed": int(len(bad)),
        "clean_rows": int(len(df)),
    }
    return df, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.1)
    args = parser.parse_args()
    set_seed(args.seed)
    ensure_dirs()

    df, path = load_raw()
    df, stats = clean(df)
    print("source:", path)
    print("clean:", stats)

    token_len = df["text"].str.split().str.len()
    pct = {p: int(token_len.quantile(p / 100.0)) for p in (50, 90, 95, 99)}
    stats["token_len_percentiles"] = {str(k): v for k, v in pct.items()}
    stats["class_counts"] = {k: int(v) for k, v in df["label"].value_counts().items()}
    print("token length p50/p90/p95/p99:", pct)
    print("class counts:", stats["class_counts"])

    rest_size = args.val_size + args.test_size
    train_df, rest = train_test_split(df, test_size=rest_size,
                                      stratify=df["label_id"], random_state=args.seed)
    val_df, test_df = train_test_split(rest, test_size=args.test_size / rest_size,
                                       stratify=rest["label_id"], random_state=args.seed)

    cols = ["label", "label_id", "text"]
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        out = os.path.join(PROCESSED_DIR, name + ".csv")
        part[cols].to_csv(out, index=False)
        stats[name + "_size"] = int(len(part))
        stats[name + "_spam_ratio"] = round(float(part["label_id"].mean()), 4)
        print(name, len(part), "spam ratio", round(float(part["label_id"].mean()), 4))

    save_json(stats, os.path.join(RESULTS_DIR, "data_stats.json"))


if __name__ == "__main__":
    main()