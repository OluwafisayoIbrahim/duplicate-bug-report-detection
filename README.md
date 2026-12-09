# Duplicate Bug Report Detection Using NLP and Transformer Models

This is a research project on duplicate bug report detection framed as a **chronological retrieval problem**: given a new report, rank earlier reports that may describe the same problem. It compares lexical retrieval, dataset-specific MiniLM fine-tuning, lexical-semantic fusion, technical-entity reranking, and repository-aware candidate selection on Eclipse Platform and IssueDupesLite.

The models are uploaded on Hugging Face here: [MiniLM Eclipse Pilot](https://huggingface.co/OluwafisayoIbrahim/duplicate-bug-minilm-eclipse-pilot), [MiniLM IssueDupesLite Pilot](https://huggingface.co/OluwafisayoIbrahim/duplicate-bug-minilm-issuedupes-pilot), [MiniLM IssuesDupes 1epoch](https://huggingface.co/OluwafisayoIbrahim/duplicate-bug-minilm-issuedupes-1epoch). 

## Research at a glance

- **Fusion improves some retrieval measures, but uncertainty matters.** On the primary test, hybrid MRR is 0.3088 for Eclipse and 0.7153 for IssueDupesLite. Its MRR differences from MiniLM have bootstrap intervals that include zero.
- **Entity matching does not generalize uniformly.** IDF hybrid reaches 0.3123 MRR on Eclipse but falls below hybrid on IssueDupesLite, both unrestricted and within repositories.
- **Candidate scope has a large effect.** Same-repository hybrid reaches 0.8291 MRR on IssueDupesLite, compared with 0.7153 unrestricted, while reducing the mean pool from 17,267.29 to 14.29 reports.
- **Labels affect the apparent difficulty.** Earlier component members expand relevance for 40.02% of Eclipse queries and 8.06% of IssueDupesLite queries. This is a retrospective sensitivity analysis, separate from the primary benchmark.

The evidence is in [final-test artifacts](results/final_test/) and [methodology audits](results/methodology_audit/). This repository evaluates ranking among queries with known earlier duplicates; it does not evaluate duplicate/nonduplicate classification.

## Problem and research questions

Duplicate reports fragment discussion and increase triage work. Exact vocabulary can identify a shared exception or configuration key, while semantic similarity can connect differently worded descriptions. These signals can also promote superficially similar reports. I evaluate their contribution rather than assuming that combining them always helps.

| Question | Experiment |
| --- | --- |
| RQ1: Does lexical-semantic fusion improve ranking? | TF-IDF and MiniLM baselines; validation fusion sweep; frozen weighted RRF on test |
| RQ2: Does technical-entity matching help across datasets? | Ordinary and IDF-weighted Jaccard reranking; weight comparisons and error inspection |
| RQ3: How does repository restriction affect effectiveness and complexity? | Unrestricted versus same-repository IssueDupesLite candidates |
| RQ4: How sensitive are metrics and comparisons to relevance labels? | Direct-link completeness audit and retrospective component-based evaluation |

RQ4 arose from the methodology and relevance-completeness audit, after the primary evaluation.

## Datasets and preprocessing

| Audited quantity | Eclipse Platform | IssueDupesLite (`issuedupes` in code) |
| --- | ---: | ---: |
| Processed benchmark reports | 85,155 | 19,094 |
| Outer development reports | 68,124 | 15,275 |
| Inner fitting reports | 57,905 | 12,983 |
| Validation-period reports | 10,219 | 2,292 |
| Test-period reports | 17,031 | 3,819 |
| Eligible validation queries | 1,396 | 1,236 |
| Eligible test queries | 2,174 | 2,258 |
| Selected positive training examples | 5,298 | 5,936 |

Counts come from the [methodology audit](experiments/methodology_audit.md) and [final manifest](results/final_test/final_test_manifest.json). Query-period counts include reports without known earlier duplicates; only eligible queries contribute to ranking metrics.

Notebooks 02-03 clean IssueDupesLite title/body and Eclipse Title/Description fields, fill missing text, and combine title with body. Notebook 05 builds report tables, direct-link tables, and duplicate-component identifiers. Benchmark preparation removes empty text and invalid timestamps, converts dates to UTC, and sorts by creation time and issue ID. Self-links and links outside the benchmark are excluded; direct links are treated as undirected relationships.

Local raw inputs referenced by the notebooks include `Primordic_IssueDupesLite.csv` and `eclipse_platform.csv`. Acquisition URLs and redistribution permissions are not established by these local filenames; supply the corresponding source data separately.

## Chronological evaluation protocol

```mermaid
flowchart LR
    A[Reports sorted by creation time] --> B[Outer development: earliest 80 percent]
    A --> C[Test: latest 20 percent]
    B --> D[Inner fitting: earliest 85 percent]
    B --> E[Validation: remaining 15 percent]
    D --> F[Fine-tune pilot checkpoints]
    E --> G[Compare retrieval parameters]
    F --> H[Freeze model and configuration]
    G --> H
    H --> I[Score test queries]
    C --> I
```

The evaluator uses timestamp boundaries derived from these proportions, rather than splitting identical timestamps across periods. Audited positional and timestamp memberships agree for these datasets. Test begins at **2008-05-01 16:09:00 UTC** for Eclipse and **2023-01-27 17:52:25 UTC** for IssueDupesLite.

For each query, candidates must have `created_at < query.created_at`; equal-time and future reports are excluded. Earlier test-period reports may become candidates for later queries. The primary relevance set contains earlier directly linked reports. Only queries with at least one such report are eligible.

**Hit@K** is the fraction of queries with any known relevant report in the first K positions. **MRR** averages the reciprocal rank of the first relevant report. Historical notebook CSVs use `Recall@K` column names for these hit-style measures. They should not be interpreted as recall over every relevant report. Stable ranking resolves score ties in benchmark order.

During validation, TF-IDF and entity IDF fit only on the inner fitting period. For final testing they fit on outer development reports; the frozen transformer pilot checkpoints are reused without further training.

## Retrieval methods and architecture

```mermaid
flowchart TD
    A[Query and eligible earlier reports] --> B[TF-IDF vectors]
    A --> C[Fine-tuned MiniLM embeddings]
    B --> D[Lexical cosine ranks]
    C --> E[Semantic cosine ranks]
    D --> F[Weighted reciprocal rank fusion]
    E --> F
    F --> G[Top 50 candidates]
    A --> H[Regex technical entities]
    H --> I[Jaccard or IDF-weighted Jaccard]
    G --> I
    I --> J[Blend with normalized base rank]
    J --> K[Final ranked list]
```

| Method | Implementation |
| --- | --- |
| TF-IDF | Lowercased word features, L2 normalization, `min_df=1`; sparse dot-product similarity |
| MiniLM | `sentence-transformers/all-MiniLM-L6-v2`, dataset-specific pilot fine-tuning, normalized 384-dimensional embeddings |
| Hybrid RRF | `0.05 / (60 + lexical_rank) + 0.95 / (60 + semantic_rank)` |
| Jaccard hybrid | Entity intersection divided by union, blended into the hybrid top 50 |
| IDF hybrid | Weighted intersection divided by weighted union; rarer development-period entities receive more weight |

Entity extraction removes URLs, lowercases matches, and detects exceptions/errors, qualified identifiers, filenames, zero-argument method calls, code/configuration identifiers, and HTTP 4xx/5xx codes. The retrieval representation adds category prefixes, removes a small placeholder list, and suppresses filename matches that duplicate qualified identifiers.

For entity `e`, `IDF(e) = log((N + 1) / (df(e) + 1)) + 1`. Unseen entities receive `log(N + 1) + 1`. Empty or disjoint entity sets have similarity zero. Within the top `n = min(50, candidate_count)`, reranking uses `1 - (base_rank - 1)/(n - 1) + 0.30 * entity_similarity` (base score 1 when n is 1). Candidates outside the window retain their ranks: reranking cannot recover a relevant report outside the original top 50.

## Training and frozen configuration

I fine-tuned separate pilot checkpoints from pretrained MiniLM using MultipleNegativesRankingLoss. The [recorded protocol](experiments/experimental_protocol.md) specifies 50 optimization steps, batch size 8, learning rate 2e-5, and a 256-token input limit. Training selects one positive pair per training-only connected group and uses a no-duplicates batch sampler. Other examples in a batch act as negatives. This reduces repeated-group exposure; it does not prove that all in-batch negatives are unrelated.

The audit records 9,477 saved Eclipse pairs and 6,439 IssueDupesLite pairs before selection. It found no training-pair endpoint in validation or test; selected examples had no repeated unordered pairs or training groups. These are pair-isolation checks, not evidence that every duplicate group is isolated across time. `src/train.py` also supports longer runs; its default epoch setting is not the frozen pilot recipe.

| Frozen setting | Value |
| --- | --- |
| Semantic / lexical RRF weight | 0.95 / 0.05 |
| RRF constant | 60 |
| Entity weight / window | 0.30 / top 50 |
| Transformer length / dimension | 256 tokens / 384 |
| Embeddings | L2 normalized |
| Seed / bootstrap resamples | 42 / 5,000 |
| Test parameter tuning | Disabled |
| Entity IDF fitting | Outer development only |

[configs/final_test.json](configs/final_test.json) freezes these settings. Its SHA-256 is `ef05f3bed51bd4124460b838498fca8665599e361e4ce8a7c6215558b588d978`. The evaluator rejects a different hash. The [final manifest](results/final_test/final_test_manifest.json) records evaluation revision `e387413d58b7dba7a3995853d3292dc21db0eba6`, dataset, checkpoint and embedding hashes, cutoffs, and repository coverage. The earlier preflight manifest records preparation, not evaluation completion.

## Primary final-test results

These are **direct-link relevance** results from the frozen final evaluator. TF-IDF was evaluated in the earlier baseline and validation workflows; it is not a standalone method in the frozen final configuration.

| Dataset | Candidates | Method | Queries | Hit1 | Hit5 | Hit10 | MRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| eclipse | unrestricted | MiniLM | 2174 | 0.2213 | 0.3868 | 0.4660 | 0.3055 |
| eclipse | unrestricted | Hybrid RRF | 2174 | 0.2208 | 0.3997 | 0.4747 | 0.3088 |
| eclipse | unrestricted | Jaccard hybrid | 2174 | 0.2222 | 0.4025 | 0.4761 | 0.3102 |
| eclipse | unrestricted | IDF hybrid | 2174 | 0.2245 | 0.4043 | 0.4765 | 0.3123 |
| issuedupes | unrestricted | MiniLM | 2258 | 0.6298 | 0.8091 | 0.8547 | 0.7112 |
| issuedupes | unrestricted | Hybrid RRF | 2258 | 0.6324 | 0.8167 | 0.8605 | 0.7153 |
| issuedupes | unrestricted | IDF hybrid | 2258 | 0.6165 | 0.8198 | 0.8618 | 0.7079 |
| issuedupes | same_repository | MiniLM | 2258 | 0.7480 | 0.9362 | 0.9814 | 0.8291 |
| issuedupes | same_repository | Hybrid RRF | 2258 | 0.7480 | 0.9362 | 0.9814 | 0.8291 |
| issuedupes | same_repository | IDF hybrid | 2258 | 0.7418 | 0.9367 | 0.9818 | 0.8260 |

![Eclipse primary test metrics](assets/figures/eclipse_final.svg)

![IssueDupesLite primary test metrics](assets/figures/issuedupes_final.svg)

<details>
<summary>Validation-to-test comparison and earlier baselines</summary>

![Eclipse validation and test MRR](assets/figures/eclipse_validation_test.svg)

![IssueDupesLite validation and test MRR](assets/figures/issuedupes_validation_test.svg)

These are different chronological query populations, not repeated measurements on the same reports. Validation includes 1,396 Eclipse and 1,236 IssueDupesLite queries. Dataset composition and candidate counts can change over time; the plot does not isolate a cause for the difference.

Earlier notebook baseline MRR is 0.20855 (TF-IDF) and 0.28360 (pretrained MiniLM) on Eclipse, and 0.54778 and 0.70469 on IssueDupesLite. Those results are preserved in `results/tfidf_baseline_results.csv` and `results/sentence_bert_baseline_results.csv`; they are historical experiments, not additional frozen-test rows.

</details>

## Statistical comparisons and uncertainty

The final analysis uses paired resampling of duplicate groups, with replacement, for 5,000 iterations and percentile 95% intervals. It aggregates within sampled groups and divides by their total query count, retaining query-weighted metric differences while accounting for within-group dependence. A positive point estimate alone does not establish a reliable improvement. These exploratory intervals are not adjusted for multiple comparisons.

| Dataset / mode | Treatment vs control | MRR difference | 95% CI |
| --- | --- | --- | --- |
| eclipse / unrestricted | Hybrid RRF vs MiniLM | +0.00338 | [-0.00132, +0.00811] |
| eclipse / unrestricted | IDF hybrid vs Hybrid RRF | +0.00344 | [-0.00121, +0.00832] |
| eclipse / unrestricted | IDF hybrid vs Jaccard hybrid | +0.00204 | [+0.00070, +0.00357] |
| issuedupes / unrestricted | Hybrid RRF vs MiniLM | +0.00406 | [-0.00074, +0.00900] |
| issuedupes / unrestricted | IDF hybrid vs Hybrid RRF | -0.00742 | [-0.01266, -0.00193] |
| issuedupes / same_repository | IDF hybrid vs Hybrid RRF | -0.00311 | [-0.00621, -0.00004] |
| issuedupes / same_repository | Hybrid RRF vs MiniLM | +0.00000 | [+0.00000, +0.00000] |
| issuedupes / same_repository | Hybrid RRF vs unrestricted:hybrid | +0.11380 | [+0.10329, +0.12453] |

![MRR confidence intervals](assets/figures/bootstrap_mrr.svg)

For RQ1, hybrid improves Hit@5 and Hit@10 over MiniLM on both datasets with primary-test intervals above zero, while both MRR intervals include zero. For RQ2, Eclipse IDF hybrid improves MRR over ordinary Jaccard with an interval above zero, but its difference from hybrid includes zero. IssueDupesLite IDF hybrid has negative MRR intervals against hybrid in both modes. See [all metric comparisons](results/final_test/final_test_bootstrap.csv).

## Error analysis and failure cases

Saved analyses cover query-level rank changes, technical-entity coverage, duplicate-group concentration, explicit references, and input truncation. These diagnostic experiments include validation and earlier test-stage artifacts; they are not all final-test ablations.

| Saved example or failure mechanism | Evidence and interpretation |
| --- | --- |
| Eclipse query 205092: help indexing and Java heap-space errors | Validation fusion moves the first relevant rank from 4 to 1 in `eclipse_full_w95_error_examples.csv`; shared technical wording can complement semantics. |
| IssueDupesLite `gohugoio/hugo#9327`: permalink configuration | Validation fusion moves rank 3 to 1 in `issuedupes_full_w95_error_examples.csv`. |
| Eclipse query 161701: IDE hangs | Entity analysis records no extracted entities and an unchanged rank of 458; the entity channel supplies no overlap signal. |
| Similar technical identifiers across unrelated problems | Regex overlap can promote a competitor without identifying the same underlying fault; inspect `eclipse_entity_error_analysis.csv` and competitor scripts. |
| Long reports and explicit duplicate references | Token-length and reference-sensitivity artifacts support targeted diagnostics, not a causal claim that either explains every ranking change. |

The improved examples illustrate individual behavior, not representative effect sizes. The negative IssueDupesLite aggregate result is retained alongside these examples.

## Repository-aware retrieval

```mermaid
flowchart LR
    A[Issue ID: owner/repository number] --> B[Parse repository prefix before final hash]
    B --> C[Match query repository]
    D[Strictly earlier reports] --> C
    C --> E[Score restricted candidates]
    E --> F[Same ranking methods and relevance rules]
```

Issue IDs encode `owner/repository#number`; the implementation lowercases the prefix before the final `#`. This restriction changes the task's search space, not the model weights.

![Candidate count reduction](assets/figures/candidate_pool.svg)

The mean IssueDupesLite pool falls from 17,267.29 to 14.29 candidates (about 1,208-fold, or 99.92% fewer). All 2,258 eligible test queries have at least one known earlier same-repository duplicate. Hybrid and MiniLM have identical aggregate metrics in this setting; this does not imply identical complete ranked lists.

Same-repository hybrid improves MRR by 0.11380 over unrestricted hybrid, with 95% CI [0.10329, 0.12453]. This is conditional on the dataset's link structure and much smaller candidate pool. Candidate reduction is measured; runtime or production latency improvement is not benchmarked here. Cross-repository duplicates in another corpus could make restriction harmful.

## Relevance-label completeness audit and sensitivity

```mermaid
flowchart LR
    Q[Query Q] --- A[Earlier directly linked A]
    Q --- B[Later report B]
    B --- C[Earlier report C]
```

In this schematic, A is primary-relevant. C may enter retrospective component relevance through B even though B is later than Q. Candidate eligibility still requires a report to be earlier than the query, but component membership is derived from the full recorded graph.

![Relevance completeness audit](assets/figures/relevance_completeness.svg)

The [audit summary](results/methodology_audit/relevance_audit_summary.csv) finds additional earlier component members for 870/2,174 Eclipse queries and 182/2,258 IssueDupesLite queries. This adds 3,313 and 237 query-report relevance assignments respectively. These are potentially additional relevant reports, not verified false-negative labels.

The sensitivity evaluator keeps models, ranking parameters, candidate modes, and eligible query populations fixed. It checks direct-link ranks against every frozen query-method result and checks direct-link metrics with numerical tolerance before saving expanded-relevance results.

![Eclipse retrospective relevance sensitivity](assets/figures/eclipse_sensitivity.svg)

![IssueDupesLite retrospective relevance sensitivity](assets/figures/issuedupes_sensitivity.svg)

Eclipse IDF-hybrid MRR changes from 0.31229 to 0.41628 under component relevance. IssueDupesLite unrestricted hybrid changes from 0.71530 to 0.73611; same-repository hybrid changes from 0.82910 to 0.85074. Entity reranking remains below hybrid on IssueDupesLite under both candidate settings.

This **retrospective full-graph sensitivity analysis is not a replacement for the primary chronological benchmark**. Components can reflect relationships established after a query's creation; the data does not reconstruct a time-stamped history of all link decisions. Seven paired group-bootstrap comparisons under this definition are saved in [relevance_sensitivity_bootstrap.csv](results/methodology_audit/relevance_sensitivity_bootstrap.csv).

## Discussion and limitations

The experiments separate three effects: complementary retrieval signals, candidate-space restriction, and relevance definition. Fusion offers small gains rather than a uniform improvement across metrics. Technical-entity overlap helps on Eclipse but does not transfer consistently to IssueDupesLite. Repository restriction produces the largest measured change, alongside a substantial reduction in search difficulty. Expanded relevance raises absolute scores, especially for Eclipse, without removing the negative entity-reranking finding on IssueDupesLite.

- **Label coverage:** direct links may omit related reports; graph membership is also an imperfect proxy for duplicate relevance.
- **Temporal validity:** report creation governs candidate eligibility, but full-graph labels may encode future relationships. Groups can span chronological partitions.
- **Development exposure:** some designated test-stage results were available during earlier development. The later configuration freeze improves traceability but does not undo that exposure or establish fully independent model selection.
- **Dataset differences:** a single Eclipse project and a multi-repository issue corpus differ in vocabulary, time range, and candidate structure; two datasets do not establish broad generalization.
- **Representation limits:** regex extraction can miss or overmatch identifiers, and MiniLM truncates inputs at 256 tokens.
- **Training scope:** pilots use limited optimization steps and seeds; group-safe pair selection does not eliminate every possible false negative during training.
- **Evaluation scope:** positive-query-only ranking does not estimate false-positive rates, triage thresholds, or end-to-end detection quality. No production latency claim follows from candidate counts alone.
- **Statistical scope:** exploratory bootstrap intervals have no multiple-comparison adjustment and do not include uncertainty from retraining.

## Installation and reproducibility

Run commands from the repository root. The local research environment uses Python 3.13.1. The full experiment dependencies are recorded in `requirements-lock.txt`.

### Lightweight CI

The Python 3.13 checks run on pull requests and pushes to `master`. In a fresh environment, run the following to reproduce them locally.

```sh
python -m pip install -r ci/protocol/requirements.txt -r ci/docs/requirements.txt
python -m compileall -q src scripts tests
ruff check --select E9,F63,F7,F82 src scripts tests
python scripts/check_notebooks.py
python -m unittest discover -s tests -v
python scripts/check_results.py
python -m scripts.check_docs
```

Protocol tests use synthetic reports and vectors. The integrity check verifies paired query populations, summary metrics, bootstrap metadata and the SHA-256 digests of the committed final-test and methodology-audit artifacts in `ci/result_hashes.json`. The manifest records fingerprints for separately supplied inputs. The documentation check regenerates figures in a temporary directory on changes to the README, charts, plotting code or chart inputs. Weekly Dependabot pull requests cover Actions and the CI dependencies.

### Full local reproduction

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

These setup commands describe the repository workflow; a fresh dependency installation was not performed for this documentation update. Provide the raw datasets separately. Use `python -m jupyter lab` to run notebooks 02-03 for cleaning, 05 for report/link construction, and 07 for fitting pairs. Notebook 04 compares datasets; 06 evaluates pretrained sentence embeddings; 08 records pilot fine-tuning. Inspect notebook paths before running: some expect local raw directories. They are not an automated data-download pipeline.

Required processed inputs are `data/processed/{eclipse,issuedupes}_issues_grouped.csv` (including `issue_id`, `text`, `created_at`, `group_id`) and the corresponding `_direct_links.csv` files. Pair-verification scripts also need `_fit_pairs.csv`. Supply the exact frozen checkpoints under `models/eclipse_minilm_pilot/final` and `models/issuedupes_minilm_pilot/final`. Local data, checkpoints, and caches must not be assumed to accompany a source-only clone.

```mermaid
flowchart LR
    A[Raw datasets] --> B[Preparation notebooks]
    B --> C[Verify splits and pairs]
    C --> D[Frozen checkpoints and config]
    D --> E[Preflight and chronological audit]
    E --> F[Final scoring in a fresh workspace]
    F --> G[Paired statistical analysis]
    G --> H[Relevance sensitivity]
    H --> I[README figures from saved CSVs]
```

Read-only chronological and training-data checks:

```powershell
python -m src.verify_splits
python -m src.verify_training_pairs
python -m src.verify_selected_pairs
python -m src.evaluate_final_test --audit-only
```

<details>
<summary>Evaluation and analysis commands for a separate reproduction workspace</summary>

Preserve existing outputs and their manifests. The following commands write artifacts; run them in a separate copy with the required data/checkpoints and fresh output locations, not over the recorded experiment. Preflight writes its preparation manifest, some older analysis scripts overwrite their CSVs, and final/sensitivity evaluators explicitly reject existing outputs. Do not change the frozen configuration hash to bypass these guards.

```powershell
python -m src.preflight_final_test
python -m src.evaluate_final_test --run-final
python -m src.analyze_final_test
python -m src.audit_relevance_completeness
python -m src.evaluate_relevance_sensitivity --dataset both
python -m src.analyze_relevance_sensitivity
```

Historical semantic and validation-fusion entry points (also write results):

```powershell
python -m src.evaluate --dataset eclipse --model eclipse-pilot --split validation
python -m src.evaluate_hybrid --dataset eclipse --model eclipse-pilot --split validation
python -m src.evaluate_hybrid --dataset issuedupes --model issuedupes-pilot --split validation
```

Some exploratory entity scripts select dataset/model through module constants rather than CLI arguments. Inspect these before use; they are not interchangeable final-test runners. Training is documented for inspection, not required to regenerate charts, and was not rerun for this README.

</details>

Regenerate documentation figures directly from saved CSVs, without model inference or datasets:

```powershell
python scripts/generate_readme_figures.py
```

This script needs NumPy and Matplotlib (included in the lock file), writes only SVGs under `assets/figures/`, and can run independently of the model environment. It uses separate dataset panels and zero-based metric bars; the candidate-count plot explicitly uses a log scale.

## Repository guide

| Path | Contents |
| --- | --- |
| [notebooks/](notebooks/) | Exploration, cleaning, baseline retrieval, pair preparation, pilot fine-tuning |
| [src/](src/) | Evaluators, audits, statistical comparisons, error inspection, training |
| [configs/final_test.json](configs/final_test.json) | Frozen final experiment definition |
| [experiments/](experiments/) | Original protocol and methodology audit |
| [results/](results/) | Historical baselines, validation sweeps, diagnostic artifacts |
| [results/final_test/](results/final_test/) | Primary test queries, summaries, uncertainty, manifests |
| [results/methodology_audit/](results/methodology_audit/) | Relevance audits and retrospective sensitivity |
| [scripts/generate_readme_figures.py](scripts/generate_readme_figures.py) | Reproducible documentation charts |
| [assets/figures/](assets/figures/) | Generated README SVGs |

`data/` contains local raw/processed inputs; `models/` contains local checkpoints and caches. Their availability depends on the local workspace. Start with `src/evaluate.py` for benchmark construction, `src/evaluate_final_test.py` for frozen scoring, and `src/evaluate_relevance_sensitivity.py` for alternate labels.

## Future research

Next steps are independently held-out datasets and time periods, time-stamped duplicate-link histories, broader fine-tuning and seed comparisons, and better handling of long reports. Repository-aware methods should measure cross-repository duplicate coverage and wall-clock cost, not only ranking gains. Entity reranking needs tests of extraction quality and failure-aware weighting before assuming transfer across projects. A deployment-oriented extension would include nonduplicate queries, threshold calibration, and human triage evaluation.
