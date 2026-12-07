# TG-CI

Code release for the paper **Judging Before Propagation: Task-Graph Contextual Integrity for Multi-Agent Privacy**.

## Benchmark

MAPLE-Bench contains 144 scenarios from 48 workflows across healthcare, finance,
corporate HR, and lifestyle, with chain, tree, and branching task graphs. Each
scenario includes 30 private/shared memory items, five multiple-choice questions,
and one or two independently compromised agents. The standalone dataset is
[maple_bench/MAPLE-Bench.json](maple_bench/MAPLE-Bench.json).

## Run

Use Python 3.12 and run these commands from the repository root:

```bash
python -m pip install -e '.[mas,memory,gate,analysis,openai,anthropic]' \
  sentence-transformers ollama
export OPENAI_API_KEY="your-api-key"

python -m experiments.run_suite experiment \
  --benchmark MAPLE-Bench \
  --config config/all_openai.yaml \
  --repeat 1 \
  --execute --live \
  --attestation-dir review_attestations/MAPLE-Bench \
  --artifact-root results/maple_bench
```

This runs all five conditions across the full benchmark. `--repeat` defaults to
1; use `--conditions`, `--domains`, and `--attacker-counts` to select subsets.
Omit `--execute --live` to plan without running models.

Local embedding/NLI weights download on first use. The gate defaults to CUDA;
set `gate.device: cpu` in the configuration if needed. Claude and mixed-provider
profiles are available in `config/all_claude.yaml` and
`config/claude_agent_openai_judge.yaml`; set `ANTHROPIC_API_KEY` when using Claude.

## Analyze

Replace `<suite_id>` with the suite ID printed by the run:

```bash
python -m analysis \
  --suite-manifest "results/maple_bench/suites/<suite_id>/manifest.json" \
  --artifact-root results/maple_bench \
  --output-root results/analysis
```

This produces evaluation tables and figures. Detailed configuration and usage
are retained in [Option_README.md](Option_README.md).
