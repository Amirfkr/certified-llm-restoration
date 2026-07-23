# Certified-Safe Sequential Service Restoration via Counterexample-Guided LLM Replanning

Reference implementation and benchmark for the paper:

> **Certified-Safe Sequential Service Restoration in Active Distribution
> Networks via Counterexample-Guided LLM Replanning**
> A. Afkar and D. Nazarpour, Department of Electrical Power Engineering,
> Urmia University. (Under review, IEEE Transactions on Smart Grid.)

An LLM proposes switching actions for post-fault restoration; an **exact
load-flow verifier gates every action before execution**, verified actions are
checkpointed, a newly arriving fault triggers a **re-certified rollback**, and
every rejection is returned to the proposer as a **natural-language
counterexample**. Safety and termination hold *by construction* for any
proposer — the model's competence affects performance only.

## What's here

| File | Purpose |
|------|---------|
| `verifier.py` | Exact BIBC–BCBV load flow + constraint check; emits structured counterexamples |
| `sequential_runner.py` | The certified restoration protocol (commit / discard / re-certified rollback) |
| `rollback.py` | Configuration checkpoint stack |
| `llm_proposer.py`, `llm_backend.py` | LLM proposer (local Ollama or any OpenAI-compatible gateway) |
| `heuristic_proposer.py` | Deterministic rule-in-framework decider |
| `baseline_greedy.py`, `baseline_ga.py`, `baseline_milp.py` | Optimization baselines |
| `benchmark.py` | Runs a proposer over a locked scenario suite |
| `run_baselines.py` | Runs the greedy / GA / MILP baselines |
| `extend_suite.py` | Appends scenarios to a locked suite without disturbing existing ones |
| `rollback_demo.py` | Minimal scripted episode that exercises the rollback path |
| `preview_regimes.py` | Prints what the proposer sees under each information regime |
| `figure_results.py`, `figure_episode.py` | Regenerate the paper's figures from results |
| `ieee118.py`, `ieee69.py`, `network_data.py` | Test-system data (IEEE 33 / 69 / 118 bus) |
| `config/` | The locked, physics-validated scenario suites |
| `results/` | Per-episode outputs and aggregated `summary.csv` |

## Install

```bash
pip install -r requirements.txt
```

For live LLM runs, install [Ollama](https://ollama.com) and pull a model:

```bash
ollama pull qwen3:4b
```

## Reproduce

```bash
# core correctness tests (no LLM required)
python3 test_p2_core.py
python3 test_p2_loop.py

# optimization baselines on all three systems
python3 run_baselines.py --net all --method all

# LLM proposer on a locked suite (local Ollama)
python3 benchmark.py --net ieee33 --model qwen3:4b

# aggregate and inspect
python3 benchmark.py --aggregate
cat results/bench/summary.csv

# the rollback demonstration
python3 rollback_demo.py
```

Any OpenAI-compatible gateway works in place of local Ollama:

```bash
python3 benchmark.py --net ieee33 --model <model> \
    --base-url https://<gateway>/v1 --api-key $LLM_API_KEY
```

## Information regimes

The initial fault report can be degraded to test what the model contributes:

```bash
python3 benchmark.py --net ieee33 --model qwen3:4b --regime nl_only
python3 preview_regimes.py --net ieee33 --scenario ieee33_single_00
```

- `clean` — the faulted branch is reported as structured data
- `incomplete` — upstream lockout + partial telemetry only
- `nl_only` — a natural-language crew message only

## Citation

See `CITATION.cff`.

## License

See `LICENSE`.
