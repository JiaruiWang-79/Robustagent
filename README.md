# RobustAgent

**RobustAgent — Intelligent Mixed-Model Control Design via Large Language Models**

RobustAgent is a mixed-agent, mixed-API framework that automates PI/PID synthesis and evaluation for linear time-invariant (LTI) and time-delay plants. It combines control-domain prompting, **LangGraph** orchestration, parallel calls to heterogeneous LLM APIs, **LMI-based** stability checks, and structured design memory so models can iterate with quantitative feedback.

Full methodology, metric definitions, and experimental protocol are documented in the dissertation *RobustAgent — Intelligent Mixed-Model Control Design via Large Language Models* (include `main.pdf` at the repository root if you publish it alongside this code).

---

## Table of contents

- [Overview](#overview)
- [Features](#features)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Evaluation](#evaluation)
- [Technical notes](#technical-notes)
- [Acknowledgements](#acknowledgements)
- [Known limitations](#known-limitations)

---

## Overview

The workflow mirrors an engineer-style loop: interpret the task and plant, propose controller parameters via LLMs, verify stability and performance in Python, score candidates, and feed concise history back into the next iteration.

At a high level:

| Component | Role |
|-----------|------|
| **Central routing** (`instruction.py`, graph in `langgraph_agent.py`) | Classifies the plant/task and selects a task-specific design routine. |
| **Sub-agents** (`subagents/`) | Encapsulate loop-shaping-oriented prompts and design logic per plant family. |
| **Mixed-API layer** (`gpt4.py`) | Queries multiple providers (e.g. OpenAI, DeepSeek, Gemini, Claude) in parallel where configured. |
| **Computation & verification** (`util.py`) | Builds closed-loop models, runs **Lyapunov LMIs** (with pole checks as fallback), and computes metrics (e.g. stability margin, phase margin, rise time, ITAE). |
| **Scoring** (`scoring.py`) | Ranks feasible designs; rejects unstable or constraint-violating proposals. |
| **Design memory** (`DesignMemory.py`, feedback in `util.py`) | Summarises past attempts per API for the next prompt. |

Architecture figures live under `assets/` (for example `assets/controlagent_general_diagram.png`).

---

## Features

- LangGraph-based orchestration with explicit state and iteration control (`main_langgraph.py`).
- Loop-shaping-oriented PI/PID design prompts for multiple plant classes (stable/unstable, second-order, delay, higher-order).
- Parallel multi-provider LLM proposals and comparison of outcomes.
- LMI-based stability verification alongside simulation metrics (see `util.py`).
- Datasets under `ControlEval/` and extended `ControlEval_new_metrics/` JSON tasks.

---

## Repository layout

| Path | Purpose |
|------|---------|
| `main_langgraph.py` | **Recommended** entry point for the LangGraph + mixed-API pipeline. |
| `langgraph_agent.py` | LangGraph state machine for design → evaluate → iterate. |
| `central_agent.py` | Central-agent coordination logic used by the legacy path. |
| `instruction.py` | Prompt templates and routing instructions. |
| `gpt4.py` | LLM clients and `MultiAPIManager` for multiple APIs. |
| `util.py` | Plants, closed-loop analysis, LMI checks, metrics, feedback formatting. |
| `scoring.py` | Design scoring and selection. |
| `eval.py` | Example aggregation over saved CSV logs (ASR, iterations, etc.). |
| `ControlEval/`, `ControlEval_new_metrics/` | Benchmark JSON tasks and generators. |

---

## Installation

**Requirements**

- Python **3.10+** (recommended).
- macOS or Linux tested; Windows should work with a normal Python environment.

**Virtual environment**

```bash
cd "/path/to/this/repo"
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Core scientific / orchestration dependencies**

The executable code imports packages beyond the minimal pin file; install at least:

```bash
pip install control numpy scipy matplotlib cvxpy langgraph openai python-dotenv
```

Optional providers (only if you use them):

```bash
pip install google-generativeai anthropic
```

If CVXPY reports a missing solver, install a supported backend (for example `ecos`, `osqp`, or a commercial solver supported by CVXPY—see the [CVXPY installation guide](https://www.cvxpy.org/install/index.html)).

---

## Configuration

**Never commit API keys.** Prefer environment variables (or a **gitignored** `.env`; `main_langgraph.py` optionally loads `.env` via `python-dotenv`):

```bash
export OPENAI_API_KEY="your-openai-key"
export OPENAI_API_KEY2="optional-second-key-or-deepseek"
export GEMINI_API_KEY="optional"
export ANTHROPIC_API_KEY="optional"
```

You can also pass `--api_key1` / `--api_key2` where supported by the CLI. Missing keys simply disable the corresponding provider.

**Stability check mode:** `util.py` reads `STABILITY_CHECK_MODE` (default `"lmi"`). Set to `"poles"` only if you intentionally run the pole-only ablation path.

---

## Usage

### LangGraph mixed-API run (recommended)

```bash
python main_langgraph.py \
  --dataset_dir "./ControlEval_new_metrics/" \
  --dataset_files first_order_stable_fast_data.json \
  --max_iterations 10
```

Common flags:

- `--dataset_dir` — Directory containing JSON task files.
- `--dataset_files` — One or more benchmark JSON filenames.
- `--max_iterations` — Cap on design–feedback rounds per system.
- `--engine1`, `--engine2` — Model identifiers for the two primary API slots (defaults are GPT-4 class IDs).

The script prints controller parameters, stability outcome, metrics, and which proposals satisfy task thresholds.

### Legacy single-API path (local only)

The older pipeline lives in `central_agent.py`. If you keep a thin entry script named `api.py` locally, it is **gitignored** and not part of the published repository—run it only on your machine, for example:

```bash
python api.py --dataset_dir "./ControlEval/" --dataset_files <your_file>.json
```

---

## Evaluation

After producing CSV logs under `outputs/`, adapt paths inside `eval.py` and run:

```bash
python eval.py
```

This reproduces aggregate statistics (e.g. automated success rate and iteration counts) used in the dissertation analysis—align file globs with your experiment naming scheme.

---

## Technical notes

- **Design:** Classical loop-shaping style guidance is encoded in prompts (crossover selection, integral boost, delay-aware bandwidth limits, unstable-pole bandwidth floors), consistent with standard PI/PID literature.
- **Verification:** Closed-loop models are checked with LMIs (`check_stability`, `check_stability_pid`, … in `util.py`), with conservative pole-based fallback when numerics fail.
- **Metrics:** Typical JSON tasks specify thresholds on stability margin, phase margin, rise time, and ITAE (`loop_shaping_*_new_metrics` helpers in `util.py`).
- **Mixed APIs:** `MultiAPIManager` issues parallel completions so independent models propose parameters under the same structured JSON contract.

For definitions (e.g. extended stability margin), graph semantics, and full experimental protocol, refer to the dissertation PDF.

---

## Acknowledgements

This repository **builds on the ControlAgent research codebase and benchmark mindset**. The original **ControlAgent** framework introduced a multi-agent LLM architecture with a central router, task-specialised agents, a Python computation/evaluation module, and iterative feedback—together with the **ControlEval** dataset for automated control-design tasks.

We are grateful to the ControlAgent authors for releasing their paper and reference implementation, which informed the structure of this project (agents, prompts, and evaluation workflow).

**Reference (please cite if you use ideas or benchmarks originating from ControlAgent):**

X. Guo, D. Keivan, U. Syed, L. Qin, H. Zhang, G. Dullerud, P. Seiler, B. Hu, *ControlAgent: Automating Control System Design via Novel Integration of LLM Agents and Domain Expertise*, arXiv:2410.19811, 2024. Official code: [https://github.com/ControlAgent/ControlAgent](https://github.com/ControlAgent/ControlAgent).

**Relationship to this repo:** RobustAgent extends that line of work with LangGraph orchestration, heterogeneous LLM APIs, LMI-based stability certification in the loop, additional metrics and datasets (`ControlEval_new_metrics/`), and dissertation-specific experiments. Any errors or omissions in this derivative implementation are our own.

---

## Known limitations

- LLMs occasionally emit invalid JSON or inconsistent parameters; parsers and retries mitigate but do not remove failure modes.
- Multi-iteration, multi-API runs can be slow and costly.
- LMI solvers can be numerically fragile on stiff or high-order models; fallback checks are conservative but may not match all solver setups.
- Scope is deliberately linear / delay-focused; nonlinear or MIMO industrial plants are not first-class here.
