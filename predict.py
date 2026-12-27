"""Score new URLs or log sequences with the saved detectors.

Usage:  python predict.py input.csv [output.csv]

The input needs a column `url` or a column `events` (for example "E5 E22 E5 E11").
The output has the same rows plus: score (0 to 1) and alert (0 or 1).
URLs are only read as strings; nothing is ever opened.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"


class CharCNN(nn.Module):                     # same model as in notebook 02
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel_size=5)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 1)

    def forward(self, x, lengths=None):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.fc(self.drop(h.max(dim=2).values)).squeeze(1)


class LogGRU(nn.Module):                      # same model as in notebook 04
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 16, padding_idx=0)
        self.rnn = nn.GRU(16, 64, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        return self.fc(h[-1]).squeeze(1)


def _load(model_class, filename):
    ckpt = torch.load(MODELS / filename, map_location="cpu")
    model = model_class(len(ckpt["vocab"]) + 2)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()                              # switches dropout off
    return {"model": model, "vocab": ckpt["vocab"], "L": ckpt["L"], "threshold": ckpt["threshold"]}


def _score(m, token_lists, batch=1024):
    """Encode, pad to L, run the model and return probabilities."""
    X = np.zeros((len(token_lists), m["L"]), dtype=np.int64)       # 0 = padding
    n = np.ones(len(token_lists), dtype=np.int64)
    for i, tokens in enumerate(token_lists):
        ids = [m["vocab"].get(t, 1) for t in tokens[:m["L"]]] or [1]   # 1 = unknown
        X[i, :len(ids)] = ids
        n[i] = len(ids)
    X, n, scores = torch.from_numpy(X), torch.from_numpy(n), []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            logits = m["model"](X[i:i + batch], n[i:i + batch]).numpy().astype(np.float64)
            scores.append(1 / (1 + np.exp(-logits)))
    return np.concatenate(scores) if scores else np.array([])


def load_url_model():
    return _load(CharCNN, "url_cnn.pt")


def load_log_model():
    return _load(LogGRU, "log_gru.pt")


def score_urls(m, urls):
    return _score(m, [str(u).strip() for u in urls])


def score_events(m, sequences):
    return _score(m, [re.findall(r"E\d+", str(s)) for s in sequences])


def main():
    ap = argparse.ArgumentParser(description="Score URLs or log sequences")
    ap.add_argument("input")
    ap.add_argument("output", nargs="?", help="default: <input>_scored.csv")
    args = ap.parse_args()
    src = Path(args.input)
    out = Path(args.output) if args.output else src.with_name(src.stem + "_scored.csv")

    df = pd.read_csv(src, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    columns = {c.strip().lower(): c for c in df.columns}
    if "url" in columns:
        m = load_url_model()
        df["score"] = score_urls(m, df[columns["url"]])
    elif "events" in columns:
        m = load_log_model()
        df["score"] = score_events(m, df[columns["events"]])
    else:
        raise SystemExit("The CSV needs a column 'url' or a column 'events'")

    df["alert"] = (df["score"] >= m["threshold"]).astype(int)
    df["score"] = df["score"].round(6)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"{len(df)} rows scored, {df['alert'].sum()} alerts, threshold {m['threshold']:.4f} -> {out}")


if __name__ == "__main__":
    main()
