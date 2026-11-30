
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import prepare_benchmark


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "methodology_audit"


def audit_dataset(dataset):
    issues, queries, eligible, relevant = (
        prepare_benchmark(dataset, split="test")
    )

    issues = issues.copy()
    issues["issue_id"] = issues["issue_id"].astype(str)
    issues["group_id"] = issues["group_id"].astype(str)

    times = issues["created_at"].to_numpy(
        dtype="datetime64[ns]"
    )

    ids = issues["issue_id"].to_numpy()
    groups = issues["group_id"].to_numpy()

    id_to_index = {
        issue_id: i
        for i, issue_id in enumerate(ids)
    }

    group_indices = defaultdict(list)

    for i, group in enumerate(groups):
        group_indices[group].append(i)

    group_indices = {
        group: np.asarray(indices, dtype=np.int64)
        for group, indices in group_indices.items()
    }

    records = []

    for query in eligible.itertuples(index=False):
        query_id = str(query.issue_id)
        query_idx = id_to_index[query_id]
        query_time = times[query_idx]
        group = groups[query_idx]

        indices = group_indices[group]
        
        earlier_indices = indices[
            times[indices] < query_time
        ]

        earlier_group_ids = {
            ids[i] for i in earlier_indices
        }

        direct_ids = {
            str(x) for x in relevant[query_id]
        }

        if not direct_ids.issubset(earlier_group_ids):
            raise ValueError(
                "Direct relevant IDs fall outside the "
                f"earlier duplicate component: {query_id}"
            )

        additional = earlier_group_ids - direct_ids

        records.append({
            "dataset": dataset,
            "query_id": query_id,
            "group_id": group,
            "direct_earlier": len(direct_ids),
            "group_earlier": len(earlier_group_ids),
            "additional_group_earlier": len(additional),
            "has_additional": int(bool(additional)),
        })

    frame = pd.DataFrame(records)

    summary = {
        "dataset": dataset,
        "eligible_queries": len(frame),
        "queries_with_additional": int(
            frame["has_additional"].sum()
        ),
        "fraction_with_additional": float(
            frame["has_additional"].mean()
        ),
        "direct_relevance_assignments": int(
            frame["direct_earlier"].sum()
        ),
        "additional_group_assignments": int(
            frame["additional_group_earlier"].sum()
        ),
        "mean_direct_earlier": float(
            frame["direct_earlier"].mean()
        ),
        "mean_group_earlier": float(
            frame["group_earlier"].mean()
        ),
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)

    frame.to_csv(
        OUTPUT / f"{dataset}_relevance_audit.csv",
        index=False,
    )

    print(f"\n{'=' * 65}")
    print(dataset.upper())
    print("=" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


def main():
    summaries = [
        audit_dataset(dataset)
        for dataset in ("eclipse", "issuedupes")
    ]

    pd.DataFrame(summaries).to_csv(
        OUTPUT / "relevance_audit_summary.csv",
        index=False,
    )

    print("\nMethodology audit saved to:", OUTPUT)


if __name__ == "__main__":
    main()
