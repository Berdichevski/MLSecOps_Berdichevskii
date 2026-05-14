from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


def code(source: str):
    return nbf.v4.new_code_cell(dedent(source).strip())


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }

    nb["cells"] = [
        code(
            """
            from pathlib import Path
            import json

            import pandas as pd

            from security_classifier.data import drop_duplicate_events, read_events_csv
            from security_classifier.labeling import LABEL_TO_ID, add_weak_labels

            pd.set_option("display.max_colwidth", 120)
            DATA_PATH = Path("../data/raw/http.csv") if Path("../data/raw/http.csv").exists() else Path("data/raw/http.csv")
            REPORTS_DIR = Path("../reports") if Path("../reports").exists() else Path("reports")
            """
        ),
        code(
            """
            df_raw, load_report = read_events_csv(DATA_PATH)
            pd.DataFrame([load_report.__dict__])
            """
        ),
        code("df_raw.head()"),
        code(
            """
            missing = (
                df_raw.replace("", pd.NA)
                .isna()
                .sum()
                .sort_values(ascending=False)
                .rename_axis("column")
                .reset_index(name="missing_count")
            )
            missing["missing_share"] = (missing["missing_count"] / len(df_raw)).round(4)
            missing
            """
        ),
        code(
            """
            df = drop_duplicate_events(df_raw)
            pd.DataFrame({
                "metric": ["rows_loaded", "duplicate_feature_rows", "rows_after_dedup"],
                "value": [len(df_raw), len(df_raw) - len(df), len(df)],
            })
            """
        ),
        code(
            """
            labeled = add_weak_labels(df)
            label_distribution = (
                labeled["label_name"]
                .value_counts()
                .rename_axis("label_name")
                .reset_index(name="count")
            )
            label_distribution["share"] = (label_distribution["count"] / len(labeled)).round(4)
            label_distribution
            """
        ),
        code("LABEL_TO_ID"),
        code(
            """
            examples = (
                labeled.sort_values(["label_name", "EVENT_ID"])
                .groupby("label_name")
                .head(2)[["label_name", "MATCHED_VARIABLE_SRC", "MATCHED_VARIABLE_NAME", "MATCHED_VARIABLE_VALUE"]]
            )
            examples
            """
        ),
        code(
            """
            metrics_path = REPORTS_DIR / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            summary = pd.DataFrame([
                {
                    "threshold": metrics["binary_threshold"]["threshold"],
                    "attack_precision": metrics["binary_threshold"]["precision"],
                    "attack_recall": metrics["binary_threshold"]["recall"],
                    "attack_f1": metrics["binary_threshold"]["f1"],
                    "target_min_recall": metrics["binary_threshold"]["target_min_recall"],
                }
            ])
            summary.round(4)
            """
        ),
        code(
            """
            pd.DataFrame(
                metrics["binary_confusion_matrix"],
                index=["true_benign", "true_attack"],
                columns=["pred_benign", "pred_attack"],
            )
            """
        ),
        code(
            """
            report = pd.DataFrame(metrics["binary_classification_report"]).T
            report[["precision", "recall", "f1-score", "support"]].round(4)
            """
        ),
    ]

    path = Path("notebooks/01_eda_and_baseline.ipynb")
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    print(path)


if __name__ == "__main__":
    main()
