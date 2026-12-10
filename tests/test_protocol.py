import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import analyze_final_test as bootstrap
from src import evaluate, evaluate_final_test as final
from src.evaluate_entity_idf import build_idf_weights, rerank_with_scores
from src.evaluate_hybrid import get_ranks
from src.evaluate_relevance_sensitivity import build_group_index, get_relevance_sets


class ProtocolTests(unittest.TestCase):
    def test_imports_are_model_free(self):
        for module in ("torch", "transformers", "sentence_transformers"):
            self.assertNotIn(module, sys.modules)

    def test_chronology_labels_and_fitting(self):
        # Reverse input order, put a timestamp tie across the nominal 80% split.
        ids = ["A#1", "b#1", "a#2", "a#3", "a#4", "a#5", "a#6", "a#7", "a#8", "b#9"]
        reports = pd.DataFrame({
            "issue_id": ids, "group_id": ["g"] * 10,
            "text": ["common dev"] * 7 + ["testonly"] * 3,
            "created_at": pd.to_datetime([1, 2, 3, 4, 5, 6, 7, 8, 8, 9], unit="D"),
        })
        links = [("a#7", "A#1"), ("a#7", "a#8"), ("a#7", "b#9"), ("a#8", "b#1")]
        with tempfile.TemporaryDirectory() as tmp, patch.object(evaluate, "PROCESSED", Path(tmp)):
            reports.iloc[::-1].to_csv(Path(tmp, "issuedupes_issues_grouped.csv"), index=False)
            pd.DataFrame(links, columns=["source_id", "target_id"]).to_csv(
                Path(tmp, "issuedupes_direct_links.csv"), index=False)
            prepared = final.prepare_data("issuedupes")
            # Exercise the real scoring loop with tiny vectors and no checkpoint IO.
            config, signature = final.load_config()
            model_dir = Path(tmp, "checkpoint")
            model_dir.mkdir()
            settings = dict(config["datasets"]["issuedupes"], model_path="checkpoint")
            vectors = np.eye(len(ids), dtype=np.float32)
            entities = [{"dev"}] * 7 + [{"testonly"}] * 3
            with (
                patch.object(final, "ROOT", Path(tmp)),
                patch.dict(final.MODEL_PATHS, {settings["model_name"]: model_dir}),
                patch.object(final, "get_embedding_cache", return_value=(vectors, Path(tmp, "vectors.npy"))),
                patch.object(final, "load_entities", return_value=entities),
                patch.object(final, "sha256_file", return_value="fixture"),
                patch.object(final, "fit_tfidf", wraps=final.fit_tfidf) as tfidf_fit,
                patch.object(final, "build_idf_weights", wraps=build_idf_weights) as entity_fit,
            ):
                scored, _ = final.evaluate_dataset("issuedupes", settings, config, signature, prepared)
            for fitter in (tfidf_fit, entity_fit):
                np.testing.assert_array_equal(fitter.call_args.args[1], range(7))
            local_scores = scored[scored["mode"] == "same_repository"]
            self.assertEqual(set(local_scores.query_id), {"a#7"})
            self.assertEqual(set(local_scores.candidate_count), {6})
            self.assertEqual(set(scored[scored.query_id == "b#9"].candidate_count), {9})
        issues, _, _, relevant, ordered, times, _, fit = prepared
        self.assertEqual(list(ordered), ids)
        self.assertEqual(relevant["a#7"], {"A#1"})
        np.testing.assert_array_equal(fit, np.arange(7))
        matrix = final.fit_tfidf(issues, fit)
        self.assertEqual(matrix[7:].nnz, 0)
        self.assertGreater(matrix[:7].nnz, 0)
        weights, unseen = build_idf_weights([{"dev"}] * 7 + [{"testonly"}] * 3, fit)
        self.assertEqual(weights, {"dev": 1.0})
        self.assertAlmostEqual(unseen, np.log(8) + 1)
        repos = np.array([final.repository(x) for x in ordered])
        all_candidates = final.candidates(times, 7, "unrestricted", repos)
        np.testing.assert_array_equal(all_candidates, range(7))
        local = final.candidates(times, 7, "same_repository", repos)
        np.testing.assert_array_equal(local, [0, 2, 3, 4, 5, 6])
        direct, component = get_relevance_sets(
            "a#7", 7, local, issues, ordered, times, relevant, build_group_index(issues))
        np.testing.assert_array_equal(direct, [0])
        np.testing.assert_array_equal(component, range(6))
        audit = final.audit_dataset("issuedupes", prepared)
        self.assertEqual(set(audit["uncovered_query_ids"]), {"a#8", "b#9"})

    def test_metrics_fusion_and_window(self):
        config, _ = final.load_config()
        for rank in (1, 2, 5, 6, 10, 11):
            self.assertEqual(final.calculate_metrics(np.array([20, rank]), [0, 1]), {
                "first_relevant_rank": rank, "hit_at_1": int(rank == 1),
                "hit_at_5": int(rank <= 5), "hit_at_10": int(rank <= 10),
                "reciprocal_rank": 1 / rank,
            })
        np.testing.assert_array_equal(get_ranks(np.array([1, 2, 2])), [3, 1, 2])
        lex = np.arange(1, 61)
        sem = np.roll(lex, 1)
        expected = sorted(range(60), key=lambda i: -(0.05/(60+lex[i]) + 0.95/(60+sem[i])))
        fused = final.fused_ranks(lex, sem, config["fusion"])
        np.testing.assert_array_equal(fused[expected], lex)
        similarity = np.zeros(50)
        similarity[-1] = 1
        reranked = rerank_with_scores(sem, similarity, 0.3)
        self.assertLess(reranked[sem == 50].item(), 50)
        np.testing.assert_array_equal(reranked[sem > 50], sem[sem > 50])
        np.testing.assert_array_equal(np.sort(reranked), lex)

    def test_paired_cluster_intervals(self):
        rows = []
        for method, ranks in [("control", [2, 2, 1]), ("treat", [1, 1, 2])]:
            for query, rank in enumerate(ranks):
                rows.append(dict(query_id=str(query), group_id="AAB"[query], dataset="d",
                                 mode="m", method=method,
                                 **final.calculate_metrics(np.array([rank]), [0])))
        frame = pd.DataFrame(rows).iloc[::-1]
        args = ("d", "m", "treat", "control")
        with patch.object(bootstrap, "N_BOOTSTRAPS", 12):
            actual = bootstrap.compare(frame, *args)
            self.assertEqual(actual, bootstrap.compare(frame.iloc[::-1], *args))
        rng = np.random.default_rng(42)
        for row, deltas in zip(actual, ([1, 1, -1], [0]*3, [0]*3, [.5, .5, -.5]), strict=True):
            populations = [deltas[:2], deltas[2:]]
            samples = [np.mean([x for i in rng.integers(2, size=2) for x in populations[i]])
                       for _ in range(12)]
            np.testing.assert_allclose([row["ci_lower"], row["ci_upper"]],
                                       np.percentile(samples, [2.5, 97.5]))
            self.assertAlmostEqual(row["delta"], np.mean(deltas))
            self.assertEqual((row["groups"], row["queries"]), (2, 3))
        for broken in (frame.iloc[1:], pd.concat([frame, frame.iloc[:1]]),
                       frame.assign(group_id=["wrong"] + frame.group_id.tolist()[1:])):
            with self.assertRaises(ValueError):
                bootstrap.compare(broken, *args)
