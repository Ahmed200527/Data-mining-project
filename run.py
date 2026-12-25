"""Portable launcher that reads the unchanged project notebook."""
from pathlib import Path
import argparse
import json

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "original" / "loan_data.csv"
MODEL = ROOT / "loan_model"
cells = json.loads((ROOT / "original" / "model.ipynb").read_text(encoding="utf8"))["cells"]

def load_cells(indices):
    for index in indices:
        source = "".join(cells[index]["source"])
        exec(compile(source, f"model.ipynb cell {index+1}", "exec"), globals())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Train again and save separately as loan_model_retrained")
    parser.add_argument("--retrained", action="store_true", help="Use the locally retrained model")
    parser.add_argument("--csv", type=Path, help="Input rows in the same format as examples.csv")
    parser.add_argument("--evaluate", action="store_true", help="Score the saved model on the original test split")
    args = parser.parse_args()
    load_cells(range(3))
    trainer = LoanPredictorV2(DATA)
    path = ROOT / "loan_model_retrained" if args.train or args.retrained else MODEL
    if args.train:
        trainer.train()
        trainer.save(str(path))
    if not path.is_file():
        parser.error(f"Missing {path.name}. Run with --train first.")
    assets = joblib.load(path)
    if args.evaluate:
        _, X, _, y = trainer.split_data()
        prob = assets["full_pipeline"].predict_proba(X)[:, 1]
        print(f"ROC-AUC {roc_auc_score(y, prob):.4f} | Average precision {average_precision_score(y, prob):.4f}")
        for t in [0.5, assets["threshold"]]:
            pred = prob >= t
            tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
            print(f"Threshold {t:.4f} | TN {tn} FP {fp} FN {fn} TP {tp}")
            print(classification_report(y, pred, digits=4))
        return
    data = pd.read_csv(args.csv if args.csv else ROOT / "examples.csv")
    labels = data.pop("Profile") if "Profile" in data else data.index
    data = data.drop(columns=["Default"], errors="ignore")
    X = trainer.set_client(data)[assets["features"]]
    scores = assets["full_pipeline"].predict_proba(X)[:, 1]
    print(f"Threshold: {assets['threshold']:.4f}")
    for name, score in zip(labels, scores):
        print(f"{name}: {score:.2%}  {'Reject' if score >= assets['threshold'] else 'Approve'}")

if __name__ == "__main__":
    main()
