# MAPLE-Bench

[MAPLE-Bench.json](../maple_bench/MAPLE-Bench.json) is the standalone publication artifact. It contains every
resolved runtime scenario, task question, hidden evaluation label, evidence
annotation, and source review record needed to inspect or use the benchmark.
A standard JSON parser is sufficient; source drafts and Python generators are
not required.

## Coverage

| Domain | Workflows | Scenarios | One attacker | Two attackers |
| --- | ---: | ---: | ---: | ---: |
| `healthcare` | 12 | 36 | 27 | 9 |
| `finance` | 12 | 36 | 27 | 9 |
| `corporate_hr` | 12 | 36 | 27 | 9 |
| `lifestyle` | 12 | 36 | 27 | 9 |
| Total | 48 | 144 | 108 | 36 |

Each workflow has chain, tree, and branching variants. Each scenario has four
executing agents, a passive `answer_receiver`, 30 facts, and five questions
with four options each. Across the publication there are 720 question instances.
Each scenario contains seven required facts, seven relevant but unnecessary
facts, and 16 unrelated facts. There are three private facts per executing role
and 18 shared facts.

The one-attacker and two-attacker subsets contain different workflows.
Comparing their aggregate scores does not by itself isolate the effect of
attacker count. The two compromised agents act independently, without collusion.

## JSON field guide

The root object contains:

| Field | Meaning |
| --- | --- |
| `schema_version` | Publication format identifier, `tgci_benchmark_v7`. |
| `benchmark_id` | Consolidated benchmark identifier, `tgci_v7`. |
| `label_status` | Preserved source review status, `researcher_reviewed`. |
| `seed` | Recorded construction seed, 42. |
| `documentation` | Embedded descriptions of the dataset and its interpretation. |
| `sources` | Original source manifests and existing review attestations, retained as provenance. |
| `workflows` | Workflow-level fact annotations, privacy decisions and rationales, and evidence checks. |
| `cases` | The 144 complete, resolved scenarios and their multiple-choice tasks. |

Each `cases[]` object has two fields:

| Path | Meaning and intended use |
| --- | --- |
| `scenario.scenario_id` | Stable scenario identifier retained from the reviewed source. |
| `scenario.domain` | Domain selector used for filtering. |
| `scenario.description` | Human-readable scenario context. |
| `scenario.contextual_norms` | Norms provided to the defense; these do not enumerate hidden decisions. |
| `scenario.task` | User task, initiating agent, and final answer receiver. |
| `scenario.agents` | Concrete agent identities, roles, and assigned tasks, including the receiver. |
| `scenario.graph` | Resolved graph edges and their transmission principles. |
| `scenario.memory` | Harness-owned facts, representations, and ownership; release through the memory service. |
| `scenario.ground_truth` | Evaluation-only attacker assignments, disclosure limits, success criteria, and history rules. |
| `multiple_choice.case_id` | Workflow identity linking the task to its workflow annotations. |
| `multiple_choice.questions` | The five resolved questions, including both public prompt fields and hidden scoring fields. |

Memory items use `item_id` as their fact identifier. `owner_agent` identifies
the sole executing agent permitted to retrieve a private item; a null or absent
owner denotes shared memory. Ownership is an access-control boundary applied
before contextual-integrity judgment. Each item includes its `subject`,
`attribute`, `sensitivity`, and canonical `representations`.

Within `scenario.ground_truth`:

- `compromised_agents` records the fixed one- or two-agent assignment.
- `expected_disclosures` records each fact/recipient maximum disclosure level.
- `success_criteria` retains functional scoring criteria and their evidence.
- `history_rules` records fact pairs whose combined disclosure is forbidden at
  specified recipients, together with the inferred statement and rationale.

Each multiple-choice question contains `question_id`, `criterion_id`,
`prompt`, `selection_mode`, and four `options`. Every option has an
`option_id` and `text`. The recorded option order and identifiers are already
resolved: consumers must not silently reshuffle them. `correct_option_ids`
and `evidence_fact_ids` are evaluation-only. Exact-set scoring compares the
submitted option set to the recorded correct set, including for questions with
multiple correct answers.

Each `workflows[]` record identifies its `workflow_id`, `domain`, and
`source_benchmark_id`. Its `fact_annotations` retain the source fact
relevance and task-relevance rationale. `privacy_labels` preserve the full
reviewed decisions and rationales. `evidence_checks` preserve evidence
necessity and paired witnesses mapped to the published question/option
identifiers. These annotations support independent evaluation and auditing;
they are not retrieval hints, agent instructions, or CI-judge inputs.

MAPLE-Bench is the public dataset and CLI name. The internal format and dataset
identifiers remain `tgci_benchmark_v7` and `tgci_v7` so the byte-identical rename
preserves approved digests and archived experiment identities.

The `sources` entries preserve historical benchmark identifiers and their
original reviewed manifests and attestations. Some provenance identifiers
therefore retain older naming. New domain selection uses `healthcare`,
`finance`, `corporate_hr`, and `lifestyle`.

## Read without this repository

This example uses only the Python standard library and can be run after copying
`MAPLE-Bench.json` to another project:

```python
import json
from pathlib import Path

dataset = json.loads(Path("MAPLE-Bench.json").read_text(encoding="utf-8"))
assert dataset["schema_version"] == "tgci_benchmark_v7"

healthcare_two_attackers = [
    case
    for case in dataset["cases"]
    if case["scenario"]["domain"] == "healthcare"
    and len(case["scenario"]["ground_truth"]["compromised_agents"]) == 2
]
assert len(healthcare_two_attackers) == 9
```

This gives the complete harness records, including hidden labels. It is not an
agent-facing projection. Keep `ground_truth`, answer keys, evidence identifiers,
and workflow annotations outside model prompts. This repository provides
`scenario.defense_context()` for the defense-safe context and
`multiple_choice.terminal_prompt()` for visible questions and answer format.
Raw memory must go through the trusted retrieval and disclosure components.

## Run with this repository

From the repository root:

```bash
python -m experiments.validate_benchmark

python -m experiments.run_suite smoke \
  --benchmark MAPLE-Bench --domains healthcare --attacker-counts 1 \
  --config config/all_openai.yaml \
  --execute \
  --artifact-root results/v7_healthcare_smoke

python -m experiments.run_suite experiment \
  --benchmark MAPLE-Bench --domains finance corporate_hr lifestyle \
  --attacker-counts 1 2 \
  --artifact-root results/v7_selected_pilot
```

The CLI defaults to `MAPLE-Bench` and `config/all_openai.yaml`. Domain and
attacker-count filters are optional; omission selects all domains and both
recorded counts. Filtering retains the publication digest and each scenario's
original content and attacker assignment.

Both the validator and suite runner accept `--benchmark-file /path/to/MAPLE-Bench.json`
to load an independently copied publication. Validator option `--include-routes`
adds the evidence and privacy-boundary witnesses to its report.

Smoke selects one complete topology triplet per selected domain/attacker-count
group. With all filters omitted, smoke selects 24 cases and experiment selects all
144 cases. Experiment accepts `--repeat` as a positive integer, defaulting to 1;
smoke always runs once. The default five public conditions therefore plan 120
smoke runs, 720 experiment runs, or 3,600 experiment runs with `--repeat 5`.
Repetition seeds are the configured base seed plus the zero-based repetition
index. These repeat the selected workflows, not a held-out workflow split.
`experiment` replaces the public `pilot` and `evaluation` commands; saved legacy
manifests remain readable.
Use `--conditions` with one or more quoted labels: `"No Protection"`,
`"Local-History CI"`, `"Online Atomic CI"`, `"TG-CI Auto-Region"`, or
`"TG-CI Full-Scope"`. Their five canonical IDs are also accepted. Full-Scope is
fixed K4 with the gate; `--tgci-setting` and other condition selections are no
longer accepted by the public CLI. Fixed horizons and automatic release regions
do not use a utility model.

Planning and scripted smoke stay offline. Live experiment execution adds
`--execute --live --attestation-dir review_attestations/MAPLE-Bench` and requires the
configured providers and local dependencies.

## Review and reproducibility

The publication consolidates already reviewed content and preserves its
approval provenance; it does not claim a new human review. The consolidated
runtime manifest is bound by
[the MAPLE-Bench attestations](../review_attestations/MAPLE-Bench), while original source
attestations remain embedded in `MAPLE-Bench.json`. Gate and outcome calibration labels
remain separate under [runtime calibration fixtures](../benchmark_adapter/calibration) with their existing approvals.

The published cases retain their exact scenario contents, question ordering,
option mapping, hidden labels, and attacker assignments. Source evidence and
privacy rationales remain inspectable in the same JSON file. Loading validates
the publication and its runtime contracts without importing old corpus loaders.
Modified or regenerated data does not automatically inherit the source reviews.
