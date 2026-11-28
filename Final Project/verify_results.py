"""Verify published deepfake test predictions without private dataset media."""
import csv
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

root = Path(__file__).resolve().parent

def rows(file):
    with (root / file).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))

def check(data, name, col, threshold, expected):
    labels = [int(row["label"]) for row in data]
    probs = [float(row[col]) for row in data]
    pred = [int(p >= threshold) for p in probs]
    correct = sum(a == b for a, b in zip(labels, pred))
    assert correct == expected, f"{name}: {correct} != {expected}"
    print(f"{name:27} {correct}/280 ({accuracy_score(labels, pred):.4%}), "
          f"F1={f1_score(labels, pred):.4f}, AUC={roc_auc_score(labels, probs):.4f}")

initial = rows("results/initial/FINAL_TEST_PREDICTIONS.csv")
upgrade = rows("results/upgrade/UPGRADE_EXPLORATORY_TEST_PREDICTIONS.csv")
assert len(initial) == len(upgrade) == 280
assert [(r["video"], r["label"]) for r in initial] == [(r["video"], r["label"]) for r in upgrade]
assert sum(int(row["label"]) for row in initial) == 140
check(initial, "Initial CNN-only", "cnn_probability", 0.5, 265)
check(initial, "Initial CNN-LSTM", "lstm_probability", 0.5, 267)
check(initial, "Initial frozen ensemble", "selected_probability", 0.575, 265)
check(upgrade, "Upgrade CNN-only", "CNN-only_p", 0.5, 267)
check(upgrade, "Upgrade BiLSTM", "BiLSTM_seed42_p", 0.5, 267)
check(upgrade, "Upgrade TemporalConv", "TemporalConv_seed42_p", 0.5, 268)
check(upgrade, "Upgrade validation-selected", "Upgrade_val_selected_p", 0.4, 268)
print("Verified. The upgrade used a previously inspected test set (exploratory).")
