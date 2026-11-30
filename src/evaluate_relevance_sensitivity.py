
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm.auto import tqdm

from src.evaluate_final_test import (
    load_config,
    prepare_data,
    get_embedding_cache,
    hash_directory,
    repository,
    calculate_metrics,
)
from src.evaluate_hybrid import MODEL_PATHS, get_ranks
from src.evaluate_entity_retrieval import load_entities, jaccard
from src.evaluate_entity_idf import (
    build_idf_weights,
    weighted_jaccard,
    rerank_with_scores,
)


ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "final_test"
OUTPUT = ROOT / "results" / "methodology_audit"


def build_group_index(issues):
    groups = defaultdict(list)

    for idx, group_id in enumerate(
        issues["group_id"].astype(str)
    ):
        groups[group_id].append(idx)

    return {
        key: np.asarray(values, dtype=np.int64)
        for key, values in groups.items()
    }


def get_relevance_sets(
    query_id,
    query_idx,
    candidate_indices,
    issues,
    ids,
    timestamps,
    relevant,
    group_index,
):
    direct_ids = {
        str(x) for x in relevant[query_id]
    }

    query_group = str(
        issues.iloc[query_idx]["group_id"]
    )

    query_time = timestamps[query_idx]

    group_members = group_index[query_group]

    earlier_group_members = group_members[
        timestamps[group_members] < query_time
    ]

    candidate_lookup = {
        int(global_idx): local_idx
        for local_idx, global_idx
        in enumerate(candidate_indices)
    }

    id_to_global = {
        issue_id: i
        for i, issue_id in enumerate(ids)
    }

    direct_global = {
        id_to_global[issue_id]
        for issue_id in direct_ids
    }

    group_global = set(
        int(x) for x in earlier_group_members
    )

    if not direct_global.issubset(group_global):
        raise ValueError(
            f"Direct links outside duplicate group: {query_id}"
        )

    direct_local = np.asarray(
        sorted(
            candidate_lookup[i]
            for i in direct_global
            if i in candidate_lookup
        ),
        dtype=np.int64,
    )

    group_local = np.asarray(
        sorted(
            candidate_lookup[i]
            for i in group_global
            if i in candidate_lookup
        ),
        dtype=np.int64,
    )

    return direct_local, group_local


def load_existing_results(dataset):
    path = FINAL / f"{dataset}_final_queries.csv"

    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype={
            "query_id": str,
            "group_id": str,
        },
    )


def evaluate_dataset(dataset, settings, config, config_hash):
    prepared = prepare_data(dataset)

    (
        issues,
        queries,
        eligible,
        relevant,
        ids,
        timestamps,
        cutoff_time,
        fitting_indices,
    ) = prepared

    model_name = settings["model_name"]
    model_path = ROOT / settings["model_path"]

    if not model_path.is_dir():
        raise FileNotFoundError(model_path)

    configured_path = Path(MODEL_PATHS[model_name])

    if configured_path.resolve() != model_path.resolve():
        raise ValueError("Frozen model path mismatch.")

    model_hash = hash_directory(model_path)

    embeddings, embedding_path = get_embedding_cache(
        dataset,
        model_name,
        issues,
        model_hash,
        config_hash,
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        norm="l2",
        min_df=1,
        dtype=np.float32,
    )

    vectorizer.fit(
        issues.iloc[fitting_indices]["text"].tolist()
    )

    matrix = vectorizer.transform(
        issues["text"].tolist()
    )

    entities = load_entities(
        issues,
        dataset=dataset,
    )

    idf_weights, unseen_weight = build_idf_weights(
        entities,
        fitting_indices,
    )

    group_index = build_group_index(issues)

    id_to_idx = {
        str(issue_id): idx
        for idx, issue_id in enumerate(ids)
    }

    repos = (
        np.array([repository(x) for x in ids])
        if dataset == "issuedupes"
        else None
    )

    records = []

    for query in tqdm(
        eligible.itertuples(index=False),
        total=len(eligible),
        desc=f"Relevance sensitivity: {dataset}",
    ):
        query_id = str(query.issue_id)
        query_idx = id_to_idx[query_id]

        cutoff = int(
            np.searchsorted(
                timestamps,
                timestamps[query_idx],
                side="left",
            )
        )

        if cutoff <= 0:
            raise ValueError("Empty candidate pool.")

        for mode in settings["candidate_modes"]:
            if mode == "unrestricted":
                candidate_indices = np.arange(
                    cutoff,
                    dtype=np.int64,
                )

            elif mode == "same_repository":
                candidate_indices = np.flatnonzero(
                    repos[:cutoff] == repos[query_idx]
                )

            else:
                raise ValueError(
                    f"Unknown candidate mode: {mode}"
                )

            if len(candidate_indices) == 0:
                raise ValueError(
                    f"Empty pool: {query_id}, {mode}"
                )

            if not np.all(
                timestamps[candidate_indices]
                < timestamps[query_idx]
            ):
                raise ValueError(
                    "Chronological eligibility violation."
                )

            direct_local, group_local = get_relevance_sets(
                query_id,
                query_idx,
                candidate_indices,
                issues,
                ids,
                timestamps,
                relevant,
                group_index,
            )

            if len(direct_local) == 0:
                raise ValueError(
                    f"Direct relevance missing: {query_id}, {mode}"
                )

            if len(group_local) < len(direct_local):
                raise ValueError(
                    "Connected-component relevance smaller "
                    "than direct-link relevance."
                )

            lexical_scores = (
                matrix[candidate_indices]
                @ matrix[query_idx].T
            ).toarray().ravel()

            semantic_scores = np.asarray(
                embeddings[candidate_indices]
                @ embeddings[query_idx]
            ).ravel()

            lexical_ranks = get_ranks(lexical_scores)
            semantic_ranks = get_ranks(semantic_scores)

            fusion = config["fusion"]

            fused_scores = (
                fusion["lexical_weight"]
                / (fusion["rrf_k"] + lexical_ranks)
                + fusion["semantic_weight"]
                / (fusion["rrf_k"] + semantic_ranks)
            )

            hybrid_ranks = get_ranks(fused_scores)

            rankings = {
                "minilm": semantic_ranks,
                "hybrid": hybrid_ranks,
            }

            methods = settings["methods"]

            if any("hybrid_w0.3" in m for m in methods):
                top_k = min(
                    config["entity_reranking"]["top_k"],
                    len(candidate_indices),
                )

                top_local = np.argsort(
                    hybrid_ranks,
                    kind="stable",
                )[:top_k]

                query_entities = entities[query_idx]

                ordinary_scores = np.array([
                    jaccard(
                        query_entities,
                        entities[int(candidate_indices[i])],
                    )
                    for i in top_local
                ])

                idf_scores = np.array([
                    weighted_jaccard(
                        query_entities,
                        entities[int(candidate_indices[i])],
                        idf_weights,
                        unseen_weight,
                    )
                    for i in top_local
                ])

                weight = config[
                    "entity_reranking"
                ]["weight"]

                rankings["jaccard_hybrid_w0.3"] = (
                    rerank_with_scores(
                        hybrid_ranks,
                        ordinary_scores,
                        weight,
                    )
                )

                rankings["idf_hybrid_w0.3"] = (
                    rerank_with_scores(
                        hybrid_ranks,
                        idf_scores,
                        weight,
                    )
                )

            for method in methods:
                ranks = rankings[method]

                direct_metrics = calculate_metrics(
                    ranks, direct_local
                )

                group_metrics = calculate_metrics(
                    ranks, group_local
                )

                records.append({
                    "dataset": dataset,
                    "query_id": query_id,
                    "group_id": str(
                        issues.iloc[query_idx]["group_id"]
                    ),
                    "mode": mode,
                    "method": method,
                    "candidate_count": len(candidate_indices),
                    "direct_relevant_count": len(direct_local),
                    "group_relevant_count": len(group_local),
                    "additional_relevant_count": (
                        len(group_local) - len(direct_local)
                    ),
                    "direct_first_relevant_rank":
                        direct_metrics["first_relevant_rank"],
                    "group_first_relevant_rank":
                        group_metrics["first_relevant_rank"],
                    **{
                        f"direct_{key}": value
                        for key, value in direct_metrics.items()
                        if key != "first_relevant_rank"
                    },
                    **{
                        f"group_{key}": value
                        for key, value in group_metrics.items()
                        if key != "first_relevant_rank"
                    },
                })

    frame = pd.DataFrame(records)

    validate_against_frozen(dataset, frame)

    return frame


def validate_against_frozen(dataset, frame):
    original = load_existing_results(dataset)

    keys = ["query_id", "mode", "method"]

    if original.duplicated(keys).any():
        raise ValueError("Duplicate frozen rows.")

    if frame.duplicated(keys).any():
        raise ValueError("Duplicate sensitivity rows.")

    merged = frame.merge(
        original,
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():
        raise ValueError(
            "Sensitivity and frozen query sets differ."
        )

    if (
        merged["direct_first_relevant_rank"]
        != merged["first_relevant_rank"]
    ).any():
        raise ValueError(
            "Direct-link rankings differ from frozen test."
        )

    for name in (
        "hit_at_1",
        "hit_at_5",
        "hit_at_10",
        "reciprocal_rank",
    ):
        expected = merged[name].to_numpy(dtype=float)
        observed = merged[
            f"direct_{name}"
        ].to_numpy(dtype=float)

        if not np.allclose(
            expected,
            observed,
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError(
                f"Frozen comparison failed: {dataset}, {name}"
            )

    print(
        f"\nPASS: {dataset} exactly reproduces "
        f"{len(frame)} frozen query-method results."
    )


def summarize(frame):
    rows = []

    for (dataset, mode, method), part in frame.groupby(
        ["dataset", "mode", "method"],
        sort=False,
    ):
        row = {
            "dataset": dataset,
            "mode": mode,
            "method": method,
            "queries": len(part),
            "queries_with_additional": int(
                part["additional_relevant_count"].gt(0).sum()
            ),
        }

        for label, prefix in (
            ("direct", "direct"),
            ("group", "group"),
        ):
            row[f"{label}_Hit1"] = part[
                f"{prefix}_hit_at_1"
            ].mean()

            row[f"{label}_Hit5"] = part[
                f"{prefix}_hit_at_5"
            ].mean()

            row[f"{label}_Hit10"] = part[
                f"{prefix}_hit_at_10"
            ].mean()

            row[f"{label}_MRR"] = part[
                f"{prefix}_reciprocal_rank"
            ].mean()

        row["delta_MRR"] = (
            row["group_MRR"] - row["direct_MRR"]
        )

        row["delta_Hit1"] = (
            row["group_Hit1"] - row["direct_Hit1"]
        )

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["eclipse", "issuedupes", "both"],
        default="both",
    )

    args = parser.parse_args()

    config, config_hash = load_config()

    datasets = (
        list(config["datasets"])
        if args.dataset == "both"
        else [args.dataset]
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for dataset in datasets:
        query_output = (
            OUTPUT / f"{dataset}_sensitivity_queries.csv"
        )

        summary_output = (
            OUTPUT / f"{dataset}_sensitivity_summary.csv"
        )

        if query_output.exists() or summary_output.exists():
            raise FileExistsError(
                "Sensitivity output already exists. "
                "Do not overwrite an earlier result."
            )

        frame = evaluate_dataset(
            dataset,
            config["datasets"][dataset],
            config,
            config_hash,
        )

        summary = summarize(frame)

        frame.to_csv(query_output, index=False)
        summary.to_csv(summary_output, index=False)

        print(f"\n{dataset.upper()} SENSITIVITY")
        print("-" * 90)

        print(
            summary[
                [
                    "mode",
                    "method",
                    "queries",
                    "direct_MRR",
                    "group_MRR",
                    "delta_MRR",
                    "direct_Hit1",
                    "group_Hit1",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}",
            )
        )

        print("\nSaved:", query_output)
        print("Saved:", summary_output)


if __name__ == "__main__":
    main()
