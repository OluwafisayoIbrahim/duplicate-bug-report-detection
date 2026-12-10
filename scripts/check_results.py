"""Read-only checks on the frozen release. Run from the repository root."""
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

FINAL = Path("results/final_test")
AUDIT = Path("results/methodology_audit")
METRICS = {"Hit1": "hit_at_1", "Hit5": "hit_at_5", "Hit10": "hit_at_10", "MRR": "reciprocal_rank"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def json_file(path):
    return json.loads(path.read_bytes())


def close(actual, expected, context):
    assert math.isclose(float(actual), expected, abs_tol=1e-12), (context, actual, expected)


def check_metrics(row, prefix=""):
    rank = int(row[prefix + "first_relevant_rank"])
    assert 1 <= rank <= int(row["candidate_count"]), row
    for k in (1, 5, 10):
        assert int(row[f"{prefix}hit_at_{k}"]) == int(rank <= k), row
    close(row[prefix + "reciprocal_rank"], 1 / rank, row["query_id"])


def check_dataset(dataset, settings, manifest):
    groups = defaultdict(dict)
    for row in rows(FINAL / f"{dataset}_final_queries.csv"):
        key = row["mode"], row["method"]
        query = row["query_id"]
        assert row["dataset"] == dataset and query and row["group_id"], row
        assert query not in groups[key], (key, query)
        check_metrics(row)
        groups[key][query] = row

    expected = {(m, s) for m in settings["candidate_modes"] for s in settings["methods"]}
    assert groups.keys() == expected, dataset
    population = groups["unrestricted", "minilm"]
    assert len(population) == manifest["audits"][dataset]["eligible_test_queries"]
    for key, records in groups.items():
        assert records.keys() == population.keys(), key
        assert all(r["group_id"] == population[q]["group_id"] for q, r in records.items()), key

    audit = {}
    for row in rows(AUDIT / f"{dataset}_relevance_audit.csv"):
        query = row["query_id"]
        assert query not in audit and row["dataset"] == dataset
        assert row["group_id"] == population[query]["group_id"]
        direct, component = int(row["direct_earlier"]), int(row["group_earlier"])
        assert 0 < direct <= component
        assert int(row["additional_group_earlier"]) == component - direct
        assert int(row["has_additional"]) == int(component > direct)
        audit[query] = row
    assert audit.keys() == population.keys()
    summary, = (r for r in rows(AUDIT / "relevance_audit_summary.csv") if r["dataset"] == dataset)
    additional = sum(int(r["has_additional"]) for r in audit.values())
    assert len(audit) == int(summary["eligible_queries"])
    assert additional == int(summary["queries_with_additional"])
    close(summary["fraction_with_additional"], additional / len(audit), dataset)
    for label, column in [("direct", "direct_earlier"), ("group", "group_earlier")]:
        close(summary[f"mean_{label}_earlier"], fmean(int(r[column]) for r in audit.values()), dataset)

    sensitivity = defaultdict(dict)
    for row in rows(AUDIT / f"{dataset}_sensitivity_queries.csv"):
        key = row["mode"], row["method"]
        query = row["query_id"]
        assert query not in sensitivity[key], (key, query)
        base = groups[key][query]
        assert all(row[k] == base[k] for k in ("dataset", "candidate_count", "group_id"))
        for name in ("first_relevant_rank", *METRICS.values()):
            assert row["direct_" + name] == base[name], (key, query, name)
        check_metrics(row, "group_")
        direct, component = int(row["direct_relevant_count"]), int(row["group_relevant_count"])
        assert 0 < direct <= component <= int(row["candidate_count"])
        assert int(row["additional_relevant_count"]) == component - direct
        if key[0] == "unrestricted":
            assert direct == int(audit[query]["direct_earlier"])
            assert component == int(audit[query]["group_earlier"])
        assert int(row["group_first_relevant_rank"]) <= int(base["first_relevant_rank"])
        sensitivity[key][query] = row

    for table, records, prefixes in [
        (FINAL / f"{dataset}_final_summary.csv", groups, [""]),
        (AUDIT / f"{dataset}_sensitivity_summary.csv", sensitivity, ["direct_", "group_"]),
    ]:
        seen = set()
        for row in rows(table):
            key = row["mode"], row["method"]
            assert key not in seen and row["dataset"] == dataset
            seen.add(key)
            samples = records[key]
            assert samples.keys() == population.keys() and int(row["queries"]) == len(samples)
            for prefix in prefixes:
                for label, metric in METRICS.items():
                    close(row[prefix + label], fmean(float(x[prefix + metric]) for x in samples.values()), key)
            if not prefixes[0]:
                close(row["mean_candidates"], fmean(int(x["candidate_count"]) for x in samples.values()), key)
        assert seen == expected, table
    return groups, sensitivity


def check_bootstrap(table, datasets, component):
    seen = set()
    for row in rows(table):
        dataset = row["dataset"]
        if component:
            assert row["relevance_definition"] == "full_graph_component"
            a = row["treatment_mode"], row["treatment_method"]
            b = row["control_mode"], row["control_method"]
            metric = "group_" + row["metric"]
            assert row["metric"] in METRICS.values()
        else:
            a = row["mode"], row["treatment"]
            b = tuple(row["control"].split(":")) if ":" in row["control"] else (a[0], row["control"])
            metric = METRICS[row["metric"].replace("@", "")]
        key = dataset, a, b, metric
        assert key not in seen, key
        seen.add(key)
        treatment = datasets[dataset][int(component)][a]
        control = datasets[dataset][int(component)][b]
        assert treatment.keys() == control.keys()
        assert int(row["queries"]) == len(treatment)
        assert int(row["groups"]) == len({x["group_id"] for x in treatment.values()})
        close(row["delta"], fmean(float(r[metric]) - float(control[q][metric])
                                  for q, r in treatment.items()), key)
        assert -1 <= float(row["ci_lower"]) <= float(row["ci_upper"]) <= 1, key


def main():
    config_path = Path("configs/final_test.json")
    signature = hashlib.sha256(config_path.read_bytes()).hexdigest()
    config = json_file(config_path)
    manifest = json_file(FINAL / "final_test_manifest.json")
    assert signature == manifest["config_sha256"] == json_file(FINAL / "experiment_manifest.json")["configuration_sha256"]
    datasets = {}
    for dataset, settings in config["datasets"].items():
        info = manifest["datasets"][dataset]
        assert info["model_path"] == settings["model_path"]
        for field in ("issues", "links", "model", "embedding"):
            assert re.fullmatch("[0-9a-f]{64}", info[field + "_sha256"]), (dataset, field)
        datasets[dataset] = check_dataset(dataset, settings, manifest)
    check_bootstrap(FINAL / "final_test_bootstrap.csv", datasets, False)
    check_bootstrap(AUDIT / "relevance_sensitivity_bootstrap.csv", datasets, True)

    # Compare canonical Git text bytes across LF and CRLF checkouts.
    for name, expected in json_file(Path("ci/result_hashes.json")).items():
        content = Path(name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(content).hexdigest() == expected, f"Frozen artifact changed: {name}"
    print("Verified final-test and audit artifacts. External data, model and cache fingerprints are metadata only.")


if __name__ == "__main__":
    main()
