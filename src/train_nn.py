import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.common import (MODELS_DIR, RESULTS_DIR, compute_metrics, ensure_dirs,
                        load_split, plot_curves, save_classification_report,
                        save_confusion_matrix, save_json, set_seed)
from src.textcnn import SMSDataset, Vocab, build_model, tokenize


def evaluate(model, loader):
    model.eval()
    ys, preds, probs = [], [], []
    with torch.no_grad():
        for ids, y in loader:
            logits = model(ids)
            prob = torch.softmax(logits, dim=1)[:, 1]
            ys.extend(y.tolist())
            preds.extend(logits.argmax(dim=1).tolist())
            probs.extend(prob.tolist())
    return ys, preds, probs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["cnn", "lstm"], default="cnn")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--emb-dim", type=int, default=100)
    p.add_argument("--num-filters", type=int, default=100)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--min-freq", type=int, default=1)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--weighted", action="store_true", help="class-balanced loss")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", type=str, default=None, help="output name suffix")
    args = p.parse_args()

    ensure_dirs()
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    tag = args.tag or args.model

    train_df, val_df, test_df = load_split("train"), load_split("val"), load_split("test")
    vocab = Vocab([tokenize(t) for t in train_df["text"]], min_freq=args.min_freq)
    print("train/val/test:", len(train_df), len(val_df), len(test_df), "| vocab:", len(vocab))

    train_ds = SMSDataset(train_df, vocab, args.max_len)
    val_ds = SMSDataset(val_df, vocab, args.max_len)
    test_ds = SMSDataset(test_df, vocab, args.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    model = build_model(args.model, len(vocab), args)
    n_params = sum(param.numel() for param in model.parameters())
    print("model:", args.model, "| params:", n_params)

    weight = None
    if args.weighted:
        n_pos = int(train_df["label_id"].sum())
        n_neg = len(train_df) - n_pos
        weight = torch.tensor([len(train_df) / (2.0 * n_neg),
                               len(train_df) / (2.0 * n_pos)])
        print("class weights:", [round(w, 3) for w in weight.tolist()])
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "val_f1": [], "val_acc": []}
    best_f1, best_epoch = -1.0, -1
    best_path = os.path.join(MODELS_DIR, tag + "_best.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(ids), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        y_val, pred_val, _ = evaluate(model, val_loader)
        m_val = compute_metrics(y_val, pred_val)
        history["train_loss"].append(round(total_loss / len(train_ds), 4))
        history["val_f1"].append(round(m_val["f1"], 4))
        history["val_acc"].append(round(m_val["accuracy"], 4))
        improved = m_val["f1"] > best_f1
        if improved:
            best_f1, best_epoch = m_val["f1"], epoch
            torch.save(model.state_dict(), best_path)
        print("epoch %d | loss %.4f | val_acc %.4f | val_f1 %.4f%s" % (
            epoch, history["train_loss"][-1], m_val["accuracy"], m_val["f1"],
            " *" if improved else ""))
        if epoch - best_epoch >= args.patience:
            print("early stop at epoch", epoch)
            break

    model.load_state_dict(torch.load(best_path))
    y_test, pred_test, prob_test = evaluate(model, test_loader)
    metrics = compute_metrics(y_test, pred_test, prob_test)

    result = {"model": tag, "params": int(n_params), "best_epoch": best_epoch,
              "weighted": args.weighted, "config": vars(args)}
    result.update(metrics)
    save_json(result, os.path.join(RESULTS_DIR, "metrics_%s.json" % tag))
    save_confusion_matrix(metrics, os.path.join(RESULTS_DIR, "cm_%s.png" % tag),
                          "Confusion matrix: " + tag)
    save_classification_report(y_test, pred_test,
                               os.path.join(RESULTS_DIR, "report_%s.txt" % tag))
    plot_curves(history, os.path.join(RESULTS_DIR, "curve_%s.png" % tag),
                "Training: " + tag)
    save_json(history, os.path.join(RESULTS_DIR, "history_%s.json" % tag))
    print("test:", {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()