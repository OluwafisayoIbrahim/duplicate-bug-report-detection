
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "results" / "methodology_audit"

BOOTSTRAPS = 5000
SEED = 42

METRICS = [
    "hit_at_1",
    "hit_at_5",
    "hit_at_10",
    "reciprocal_rank",
]

COMPARISONS = [
    ("eclipse", "unrestricted", "hybrid",
     "unrestricted", "minilm"),

    ("eclipse", "unrestricted", "idf_hybrid_w0.3",
     "unrestricted", "hybrid"),

    ("eclipse", "unrestricted", "idf_hybrid_w0.3",
     "unrestricted", "jaccard_hybrid_w0.3"),

    ("issuedupes", "unrestricted", "hybrid",
     "unrestricted", "minilm"),

    ("issuedupes", "unrestricted", "idf_hybrid_w0.3",
     "unrestricted", "hybrid"),

    ("issuedupes", "same_repository", "idf_hybrid_w0.3",
     "same_repository", "hybrid"),

    ("issuedupes", "same_repository", "hybrid",
     "unrestricted", "hybrid"),
]


def compare(df, dataset, mode_a, method_a, mode_b, method_b):
    a = df[
        (df["mode"] == mode_a) &
        (df["method"] == method_a)
    ].set_index("query_id")

    b = df[
        (df["mode"] == mode_b) &
        (df["method"] == method_b)
    ].set_index("query_id")

    if a.index.has_duplicates or b.index.has_duplicates:
        raise ValueError("Duplicate query IDs")

    if set(a.index) != set(b.index):
        raise ValueError("Different query populations")

    a = a.sort_index()
    b = b.reindex(a.index)

    if not (
        a["group_id"].astype(str).to_numpy()
        == b["group_id"].astype(str).to_numpy()
    ).all():
        raise ValueError("Mismatched duplicate groups")

    codes, unique_groups = pd.factorize(
        a["group_id"].astype(str), sort=True
    )

    n_groups = len(unique_groups)
    sizes = np.bincount(codes, minlength=n_groups)

    rng = np.random.default_rng(SEED)

    print(
        f"\n{dataset}: {mode_a}/{method_a}"
        f" vs {mode_b}/{method_b}"
    )

    rank_a = a["group_first_relevant_rank"].to_numpy()
    rank_b = b["group_first_relevant_rank"].to_numpy()

    print(
        f"Queries={len(a)} Groups={n_groups} "
        f"Improved={(rank_a < rank_b).sum()} "
        f"Regressed={(rank_a > rank_b).sum()} "
        f"Unchanged={(rank_a == rank_b).sum()}"
    )

    rows = []

    for metric in METRICS:
        column = f"group_{metric}"

        differences = (
            a[column].to_numpy(dtype=float)
            - b[column].to_numpy(dtype=float)
        )

        group_sums = np.bincount(
            codes,
            weights=differences,
            minlength=n_groups,
        )

        samples = np.empty(BOOTSTRAPS)

        for iteration in range(BOOTSTRAPS):
            selected = rng.integers(
                0, n_groups, size=n_groups
            )

            samples[iteration] = (
                group_sums[selected].sum()
                / sizes[selected].sum()
            )

        low, high = np.percentile(
            samples, [2.5, 97.5]
        )

        delta = differences.mean()

        print(
            f"{metric}: {delta:+.5f} "
            f"95% CI [{low:+.5f}, {high:+.5f}]"
        )

        rows.append({
            "dataset": dataset,
            "treatment_mode": mode_a,
            "treatment_method": method_a,
            "control_mode": mode_b,
            "control_method": method_b,
            "relevance_definition": "full_graph_component",
            "metric": metric,
            "queries": len(a),
            "groups": n_groups,
            "delta": delta,
            "ci_lower": low,
            "ci_upper": high,
        })

    return rows


def main():
    results = []

    for dataset in ("eclipse", "issuedupes"):
        path = DATA_DIR / f"{dataset}_sensitivity_queries.csv"

        df = pd.read_csv(
            path,
            dtype={"query_id": str, "group_id": str},
        )

        comparisons = [
            item for item in COMPARISONS
            if item[0] == dataset
        ]

        for _, mode_a, method_a, mode_b, method_b in comparisons:
            results.extend(
                compare(
                    df, dataset,
                    mode_a, method_a,
                    mode_b, method_b,
                )
            )

    output = DATA_DIR / "relevance_sensitivity_bootstrap.csv"

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

    pd.DataFrame(results).to_csv(output, index=False)

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
