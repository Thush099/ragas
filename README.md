<h1 align="center">
  <img style="vertical-align:middle" height="200"
  src="https://raw.githubusercontent.com/vibrantlabsai/ragas/main/docs/_static/imgs/logo.png">
</h1>
<p align="center">
  <i>Supercharge Your LLM Application Evaluations 🚀</i>
</p>

<p align="center">
    <a href="https://github.com/vibrantlabsai/ragas/releases">
        <img alt="Latest release" src="https://img.shields.io/github/release/vibrantlabsai/ragas.svg">
    </a>
    <a href="https://www.python.org/">
        <img alt="Made with Python" src="https://img.shields.io/badge/Made%20with-Python-1f425f.svg?color=purple">
    </a>
    <a href="https://github.com/vibrantlabsai/ragas/blob/master/LICENSE">
        <img alt="License Apache-2.0" src="https://img.shields.io/github/license/vibrantlabsai/ragas.svg?color=green">
    </a>
    <a href="https://pypi.org/project/ragas/">
        <img alt="Ragas Downloads per month" src="https://static.pepy.tech/badge/ragas/month">
    </a>
    <a href="https://discord.gg/5djav8GGNZ">
        <img alt="Join Ragas community on Discord" src="https://img.shields.io/discord/1119637219561451644">
    </a>
    <a target="_blank" href="https://deepwiki.com/vibrantlabsai/ragas">
      <img 
        src="https://devin.ai/assets/deepwiki-badge.png" 
        alt="Ask DeepWiki.com" 
        height="20" 
      />
    </a>
</p>

<h4 align="center">
    <p>
        <a href="https://docs.ragas.io/">Documentation</a> |
        <a href="#fire-quickstart">Quick start</a> |
        <a href="https://discord.gg/5djav8GGNZ">Join Discord</a> |
        <a href="https://blog.ragas.io/">Blog</a> |
        <a href="https://newsletter.ragas.io/">NewsLetter</a> |
        <a href="https://www.ragas.io/careers">Careers</a>
    <p>
</h4>

Objective metrics, intelligent test generation, and data-driven insights for LLM apps

Ragas is your ultimate toolkit for evaluating and optimizing Large Language Model (LLM) applications. Say goodbye to time-consuming, subjective assessments and hello to data-driven, efficient evaluation workflows.
Don't have a test dataset ready? We also do production-aligned test set generation.

## Key Features

- 🎯 Objective Metrics: Evaluate your LLM applications with precision using both LLM-based and traditional metrics.
- 🧪 Test Data Generation: Automatically create comprehensive test datasets covering a wide range of scenarios.
- 🔗 Seamless Integrations: Works flawlessly with popular LLM frameworks like LangChain and major observability tools.
- 📊 Build feedback loops: Leverage production data to continually improve your LLM applications.

## 🏗️ Architecture

Every evaluation in Ragas flows through the same four stages, whether you run
one metric over a handful of samples or a full experiment:

```mermaid
flowchart LR
    accDescr: Ragas evaluation pipeline. An evaluation dataset of samples enters a metric, which applies an LLM prompt or scorer, runs through the asynchronous executor with retries and cancellation, and produces per-sample EvaluationResult scores that can be analyzed as distributions or exported to pandas.
    A["Evaluation dataset<br/>question · answer · contexts"] --> B["Metric<br/>LLM prompt + scorer"]
    B --> C["Executor<br/>async · retries · cancellation"]
    C --> D["EvaluationResult<br/>per-sample scores"]
    D --> E["Analysis<br/>distributions · run comparison · to_pandas()"]

    classDef primary fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef success fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef muted fill:#f1f5f9,stroke:#64748b,stroke-width:1px,color:#0f172a
    class A primary
    class B,C success
    class D,E muted
```

Where the stages live in the source tree:

| Stage | Module | Responsibility |
| :--- | :--- | :--- |
| Samples | `src/ragas/dataset_schema.py` | Typed evaluation samples and their pandas/JSONL views |
| Metrics | `src/ragas/metrics/` | Faithfulness, answer relevancy, context precision, rubric critics, and more |
| Execution | `src/ragas/executor.py` | Concurrent metric runs with retries, run configs, and cancellation |
| Results | `src/ragas/evaluation.py` | `EvaluationResult` with per-sample `scores` and aggregate views |
| LLM plumbing | `src/ragas/llms/`, `src/ragas/prompt/` | Model adapters and reusable prompt templates behind every LLM-based metric |

## :shield: Installation

Pypi:

```bash
pip install ragas
```

Alternatively, from source:

```bash
pip install git+https://github.com/vibrantlabsai/ragas
```

## :fire: Quickstart

### Clone a Complete Example Project

The fastest way to get started is to use the `ragas quickstart` command:

```bash
# List available templates
ragas quickstart

# Create a RAG evaluation project
ragas quickstart rag_eval

# Specify where you want to create it.
ragas quickstart rag_eval -o ./my-project
```

Available templates:
- `rag_eval` - Evaluate RAG systems

Coming Soon:
- `agent_evals` - Evaluate AI agents
- `benchmark_llm` - Benchmark and compare LLMs
- `prompt_evals` - Evaluate prompt variations
- `workflow_eval` - Evaluate complex workflows

### Evaluate your LLM App

`ragas` comes with pre-built metrics for common evaluation tasks. For example, Aspect Critique evaluates any aspect of your output using `DiscreteMetric`:

```python
import asyncio
from openai import AsyncOpenAI
from ragas.metrics import DiscreteMetric
from ragas.llms import llm_factory

# Setup your LLM
client = AsyncOpenAI()
llm = llm_factory("gpt-4o", client=client)

# Create a custom aspect evaluator
metric = DiscreteMetric(
    name="summary_accuracy",
    allowed_values=["accurate", "inaccurate"],
    prompt="""Evaluate if the summary is accurate and captures key information.

Response: {response}

Answer with only 'accurate' or 'inaccurate'."""
)

# Score your application's output
async def main():
    score = await metric.ascore(
        llm=llm,
        response="The summary of the text is..."
    )
    print(f"Score: {score.value}")  # 'accurate' or 'inaccurate'
    print(f"Reason: {score.reason}")


if __name__ == "__main__":
    asyncio.run(main())
```

> **Note**: Make sure your `OPENAI_API_KEY` environment variable is set.

Find the complete [Quickstart Guide](https://docs.ragas.io/en/latest/getstarted/quickstart)

### Interactive result analysis (no API key needed)

Already have evaluation scores? The bundled report script turns them into a
distribution report — per-metric mean, median, spread, and the lowest-scoring
samples — so a regression never hides inside an average. It reads the same
shapes Ragas produces (`EvaluationResult.scores` JSON or a `to_pandas()` CSV)
and uses only the Python standard library:

```bash
# JSON: a list of per-sample score dicts, exactly as EvaluationResult.scores
python scripts/ragas_result_report.py results.json

# CSV: one metric column per header, as produced by EvaluationResult.to_pandas()
python scripts/ragas_result_report.py results.csv --json
```

```text
Ragas result distribution report (2 samples)

metric: faithfulness
  n=2 missing=0 mean=0.45 median=0.45 stdev=0.353553
  min=0.2 p10=0.25 p90=0.65 max=0.7 spread=0.4
  worst row 0: 0.2
  worst row 1: 0.7
```

The script is covered by `tests/unit/test_result_report.py` and runs offline,
which makes it a convenient first check on any experiment's outputs.

### Gate CI on regressions

Comparing two runs — a trusted baseline and a candidate — is where evaluation
turns into a quality gate. `scripts/compare_eval_runs.py` checks the mean
*and* the low decile (p10) of every shared metric, so a collapsed tail cannot
hide behind a steady average:

```bash
python scripts/compare_eval_runs.py baseline.json candidate.json
```

```text
Ragas run comparison (baseline -> candidate)
metric: answer_relevancy  [mean_regression,p10_regression]  mean 0.79 -> 0.683333 (-0.106667)  p10 0.774 -> 0.584 (-0.19)
metric: faithfulness  [mean_regression]  mean 0.82 -> 0.813333 (-0.006667)  p10 0.796 -> 0.802 (+0.006)
regressions: answer_relevancy, faithfulness
```

Exit codes are CI-ready: `0` clean, `1` regressions flagged, `2` invalid
input — so a workflow can gate with tolerances of its choosing:

```bash
python scripts/compare_eval_runs.py main-results.json pr-results.json \
    --mean-tolerance 0.02 --p10-tolerance 0.05 --json > comparison.json
```

Both tools share the same loaders (`EvaluationResult.scores` JSON or
`to_pandas()` CSV) and are covered by `tests/unit/test_compare_eval_runs.py`.

## Want help in improving your AI application using evals?

In the past 2 years, we have seen and helped improve many AI applications using evals. If you want help with improving and scaling up your AI application using evals.

🔗 Book a [slot](https://cal.com/team/vibrantlabs/app) or drop us a line: [founders@vibrantlabs.com](mailto:founders@vibrantlabs.com).

## 🫂 Community

If you want to get more involved with Ragas, check out our [discord server](https://discord.gg/5qGUJ6mh7C). It's a fun community where we geek out about LLM, Retrieval, Production issues, and more.

## Contributors

```yml
+----------------------------------------------------------------------------+
|     +----------------------------------------------------------------+     |
|     | Developers: Those who built with `ragas`.                      |     |
|     | (You have `import ragas` somewhere in your project)            |     |
|     |     +----------------------------------------------------+     |     |
|     |     | Contributors: Those who make `ragas` better.       |     |     |
|     |     | (You make PR to this repo)                         |     |     |
|     |     +----------------------------------------------------+     |     |
|     +----------------------------------------------------------------+     |
+----------------------------------------------------------------------------+
```

We welcome contributions from the community! Whether it's bug fixes, feature additions, or documentation improvements, your input is valuable.

1. Fork the repository
2. Create your feature branch (git checkout -b feature/AmazingFeature)
3. Commit your changes (git commit -m 'Add some AmazingFeature')
4. Push to the branch (git push origin feature/AmazingFeature)
5. Open a Pull Request

## 🔍 Open Analytics

At Ragas, we believe in transparency. We collect minimal, anonymized usage data to improve our product and guide our development efforts.

✅ No personal or company-identifying information

✅ Open-source data collection [code](./src/ragas/_analytics.py)

✅ Publicly available aggregated [data](https://github.com/vibrantlabsai/ragas/issues/49)

To opt-out, set the `RAGAS_DO_NOT_TRACK` environment variable to `true`.

### Cite Us

```
@misc{ragas2024,
  author       = {VibrantLabs},
  title        = {Ragas: Supercharge Your LLM Application Evaluations},
  year         = {2024},
  howpublished = {\url{https://github.com/vibrantlabsai/ragas}},
}
```
