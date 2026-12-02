---
library_name: sentence-transformers
pipeline_tag: sentence-similarity
base_model: sentence-transformers/all-MiniLM-L6-v2
base_model_relation: finetune
tags:
- sentence-transformers
- sentence-similarity
- semantic-search
- duplicate-bug-reports
- software-engineering
- feature-extraction
---

# Duplicate Bug Report MiniLM: IssueDupesLite (1epoch)

This is a MiniLM sentence-embedding model fine-tuned on positive duplicate-report pairs from **IssueDupesLite** for semantic retrieval of earlier duplicate bug reports. It encodes report text into normalized 384-dimensional vectors; candidate reports can be ranked by cosine similarity or the dot product of normalized embeddings.

This is an additional one-epoch training experiment. It is not the checkpoint used in the frozen final evaluation. Only its saved validation evaluation is reported here; the pilot test scores do not apply to this model.

## Model details

| Property | Value |
| --- | --- |
| Base checkpoint | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Architecture | Transformer encoder, mean pooling, L2 normalization |
| Input | Bug-report title and description/body combined as text |
| Output | 384-dimensional sentence embedding |
| Maximum input length | 256 tokens; longer text is truncated |
| Training corpus | IssueDupesLite |
| Selected positive pairs | 5,936 |
| Training duration | 1 epoch; no explicit maximum-step limit |
| Loss | MultipleNegativesRankingLoss |
| Batch size / learning rate | 8 / 2e-5 |
| Seed | 42 |
| Local checkpoint | `models/issuedupes_minilm_1epoch/final` |

Training uses CPU execution and a no-duplicates batch sampler. One positive pair is selected per training-only duplicate group. The audited pair endpoints are restricted to the inner fitting period, with no endpoint in validation or test. In-batch negatives are implicit and may still contain unrecorded related reports. Warmup details differ between training entry points; the original generated checkpoint card and repository training code retain those settings.

## Intended use

Use this model to rank possible duplicates for human issue triage or to reproduce the repository's semantic retrieval experiments. Supply candidate reports yourself and filter them to the intended project and time period before ranking.

This is an embedding encoder, not a calibrated duplicate/nonduplicate classifier or a text-generating model. A high similarity score does not establish that two reports describe the same fault. Lexical fusion, entity extraction, entity reranking, and repository selection are implemented separately in the research repository and are not included in these weights.

## Usage

Install the inference library:

```bash
python -m pip install sentence-transformers
```

Replace `OluwafisayoIbrahim` with the owner of the uploaded Hugging Face repository:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("OluwafisayoIbrahim/duplicate-bug-minilm-issuedupes-1epoch")
model.max_seq_length = 256

query = "Opening a project causes the application to crash."
# Illustrative candidates, not benchmark examples.
candidates = [
    "Application crashes when loading a project.",
    "Add a setting to change the editor font.",
]

query_vector = model.encode([query], normalize_embeddings=True)
candidate_vectors = model.encode(candidates, normalize_embeddings=True)
scores = candidate_vectors @ query_vector[0]

for index in scores.argsort()[::-1]:
    print(float(scores[index]), candidates[index])
```

For research reproduction, pin the uploaded Hub revision and retain the original local experiment manifest. The example scores are not duplicate probabilities.

## Evaluation

The chronological benchmark sorts reports by creation time and issue ID. The outer development/test division is approximately 80/20; validation is the latest 15% of outer development. Candidates must be **strictly earlier** than the query, and relevance is defined by earlier directly linked duplicates. Only queries with at least one known earlier duplicate are evaluated.

Hit@K measures whether any known relevant candidate occurs in the top K. MRR averages the reciprocal rank of the first relevant candidate. The results below are **standalone semantic retrieval**, not hybrid or entity-reranking scores.

| Split | Queries | Hit@1 | Hit@5 | Hit@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 1236 | 0.63026 | 0.82686 | 0.86893 | 0.71784 |


Validation source: [issuedupes_1epoch_validation.csv](https://github.com/OluwafisayoIbrahim/duplicate-bug-report-detection/blob/master/results/issuedupes_1epoch_validation.csv).

The saved one-epoch validation MRR is 0.71784, compared with 0.71892 for the IssueDupesLite pilot on the same validation query count. A longer training run did not improve this point estimate; no statistical conclusion follows from that difference alone.

## Limitations

- Training is limited to one dataset and one recorded seed; transfer to other projects or languages is not established.
- Regex entity matching and lexical fusion are separate methods; their reported improvements cannot be attributed to this encoder alone.
- The 256-token limit can omit important stack traces or reproduction details.
- Direct duplicate links can be incomplete. Full-dataset components can reflect later relationships and are used only for retrospective sensitivity analysis.
- Evaluation includes known-positive queries and does not measure false-positive rates or deployment thresholds.
- Some designated test-stage results were available during earlier project development. The later configuration freeze does not establish fully independent model selection.
- Repository-restricted retrieval changes the candidate pool substantially; its results should not be presented as unrestricted model performance.
- Issue text can reflect dataset-specific reporting conventions and biases. Review retrieved reports before making triage decisions.

## Reproducibility and provenance

[Research repository](https://github.com/OluwafisayoIbrahim/duplicate-bug-report-detection) contains preparation notebooks, pair-isolation checks, training code, chronological evaluators, and saved result artifacts. Raw datasets and checkpoints are separate from a source-only checkout.

The original local checkpoint directory hash is `b125a14993e64fe95926d7fae4a36883a066d5d6e3470aaec320fd830cf28a1d` using the directory-hashing procedure in `src/evaluate_final_test.py` (relative file paths plus file SHA-256 values). This includes the original generated README and is platform-sensitive to path separators. Replacing the uploaded model card changes the uploaded directory's content; retain the original local folder for manifest verification.

The checkpoint records Sentence Transformers 6.2.0, Transformers 5.20.2, and PyTorch 2.14.1+cpu in `config_sentence_transformers.json`. These describe the saved environment, not a guarantee of compatibility with every library version.

## License and attribution

The [base model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) declares Apache-2.0. Preserve its applicable license and attribution notices. This card does not assign a new license to the fine-tuned checkpoint or the training data; dataset redistribution terms and the checkpoint's release license require confirmation by the publisher.
