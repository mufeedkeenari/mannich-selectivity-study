"""Compare catalyst and publication holdouts for Mannich selectivity prediction."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
import os
from pathlib import Path

# A single BLAS thread is sufficient for these small kernel matrices.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from dataset import FEATURES, SOURCE_SHA, balanced_folds, prepare
from model import predict

MODELS = ("training_median", "context_only", "additive", "interaction")
MODEL_LABELS = ("Training median", "Context only", "Additive", "With interaction")
VALIDATIONS = (
    ("row", "source_row", "mannich-row:"),
    ("catalyst", "catalyst_parent", "mannich-v1:"),
    ("publication", "publication", "mannich-paper:"),
)
# Exact reaction conditions, substrates and catalyst class must agree.
CONTEXT = [key for key in FEATURES if key not in ("catalyst", "axial")] + ["publication"]


def validate(rows, unit, salt):
    folds = np.array(balanced_folds((str(row[unit]) for row in rows), salt))
    values = {model: np.full(len(rows), np.nan) for model in MODELS}
    overlaps = Counter()
    fold_sizes = []
    for fold in range(5):
        train = [row for row, i in zip(rows, folds) if i != fold]
        test = [row for row, i in zip(rows, folds) if i == fold]
        fold_sizes.append(len(test))
        for key in ("catalyst_parent", "publication"):
            seen = {row[key] for row in train}
            overlaps[key] += sum(row[key] in seen for row in test)

        for model, predicted in predict(train, test).items():
            values[model][folds == fold] = predicted

    observed = np.array([row["ee"] for row in rows])
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["catalyst_parent"]].append(i)
    errors = {}
    for model, predicted in values.items():
        if not np.isfinite(predicted).all():
            raise ValueError("A held-out record did not receive a finite prediction.")
        absolute = abs(observed - predicted)
        errors[model] = {
            "row_mae_pp": float(absolute.mean()),
            "catalyst_macro_mae_pp": float(np.mean([absolute[ids].mean() for ids in groups.values()])),
        }
    details = {"fold_rows": fold_sizes, "test_rows_with_training_overlap": dict(overlaps),
               "error": errors}
    return details, folds, values


def matched_catalyst_changes(rows, folds, predictions):
    """Score catalyst substitutions with both outcomes withheld in the same fold."""
    contexts = defaultdict(list)
    for i, (row, fold) in enumerate(zip(rows, folds)):
        contexts[(*[row[key] for key in CONTEXT], int(fold))].append(i)

    pairs = []
    for indices in contexts.values():
        valid = [(i, j) for i, j in combinations(indices, 2)
                 if rows[i]["catalyst_parent"] != rows[j]["catalyst_parent"]]
        if not valid:
            continue
        context_id = len(pairs) + 1
        pairs.append([
            {
                "context": context_id, "fold": int(folds[i]), "publication": rows[i]["publication"],
                "source_row_a": rows[i]["source_row"], "source_row_b": rows[j]["source_row"],
                "observed_change_pp": rows[j]["ee"] - rows[i]["ee"],
                **{f"{name}_change_pp": float(pred[j] - pred[i]) for name, pred in predictions.items()},
            } for i, j in valid
        ])

    def error(group, model):
        return np.mean([abs(row[f"{model}_change_pp"] - row["observed_change_pp"]) for row in group])

    flattened = [row for group in pairs for row in group]
    large = [row for row in flattened if abs(row["observed_change_pp"]) >= 10]
    statistics = {}
    for model in MODELS:
        correct = sum(
            abs(row[f"{model}_change_pp"]) > 1e-8
            and row[f"{model}_change_pp"] * row["observed_change_pp"] > 0 for row in large
        )
        statistics[model] = {
            "context_macro_change_mae_pp": float(np.mean([error(group, model) for group in pairs])),
            "large_change_direction_correct": int(correct),
        }
    summary = {"fold_contexts": len(pairs), "pairs": len(flattened), "pairs_with_at_least_10_pp_change": len(large),
               "models": statistics}
    return summary, flattened


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(report, pairs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#9ca9af", "#627d87", "#c17240", "#017671")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    width = .19
    ticks = np.arange(len(VALIDATIONS))
    for i, (key, label, color) in enumerate(zip(MODELS, MODEL_LABELS, colors)):
        errors = [report["validation"][split]["error"][key]["catalyst_macro_mae_pp"]
                  for split, _, _ in VALIDATIONS]
        axes[0].bar(ticks + (i - 1.5) * width, errors, width, label=label, color=color)
    axes[0].set_xticks(ticks, ["Reaction row", "Catalyst parent", "Publication"])
    axes[0].set(ylabel="Catalyst-averaged MAE (pp)", title="Selectivity prediction")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.26)

    ax = axes[1]
    x = [pair["observed_change_pp"] for pair in pairs]
    y = [pair["interaction_change_pp"] for pair in pairs]
    bound = max(abs(value) for value in x + y) * 1.06
    ax.plot([-bound, bound], [-bound, bound], color="#9ca9af", linestyle="--", lw=1, label="Exact agreement")
    ax.axhline(0, color="#bdc6cb", lw=1, zorder=0)
    ax.axvline(0, color="#bdc6cb", lw=1, zorder=0)
    ax.scatter(x, y, color=colors[-1], alpha=.56, s=19, linewidths=0,
               label=f"Interaction model (n = {len(pairs)})")
    ax.set(xlim=(-bound, bound), ylim=(-bound, bound),
           xlabel="Measured change in |ee| (pp)", ylabel="Predicted change in |ee| (pp)",
           title="Matched catalyst substitutions")
    ax.legend(frameon=False, fontsize=8.5)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Transferring Mannich reaction selectivity to new catalysts", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned ChemAgents mannich_dataset.csv")
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()

    try:
        rows, counts = prepare(args.source)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    report = {
        "dataset_sha256": SOURCE_SHA, "filter_counts": counts, "retained_rows": len(rows),
        "catalyst_parents": len({row["catalyst_parent"] for row in rows}),
        "publications": len({row["publication"] for row in rows}),
        "catalyst_class_counts": dict(Counter(row["catalyst_class"] for row in rows)),
        "validation": {},
    }
    estimates = []
    for name, unit, salt in VALIDATIONS:
        print(f"Running five folds split by {name}...", flush=True)
        report["validation"][name], folds, predictions = validate(rows, unit, salt)
        estimates.extend(
            {"source_row": row["source_row"], "publication": row["publication"],
             "catalyst_parent": row["catalyst_parent"], "split": name,
             "fold": int(folds[i]), "observed_abs_ee_pct": row["ee"],
             **{key: float(values[i]) for key, values in predictions.items()}}
            for i, row in enumerate(rows)
        )
        if name == "catalyst":
            report["matched_catalyst_changes"], pairs = matched_catalyst_changes(rows, folds, predictions)

    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "predictions.csv", estimates)
    write_table(args.output / "matched-catalyst-changes.csv", pairs)
    plot(report, pairs, args.output / "selectivity-transfer.png")
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "results.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
