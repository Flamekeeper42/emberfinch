# Emberfinch

Emberfinch is a compact, local-first agent wrapper for `llama.cpp`. It explores
three small-model context mechanisms while remaining a useful command-line or
HTTP assistant:

- a fixed **archetype seed** that establishes orientation without becoming
  dialogue or retrieved memory;
- deterministic **somatic state** that compresses bounded host telemetry into
  canonical labels plus a symbolic phrase;
- bounded **ambient reflection** over recent complete turns, stored separately
  and labeled tentative.

This repository is a reviewable snapshot of ongoing independent development.
It demonstrates software mechanisms and early evaluation tooling; it makes no
claim about consciousness, sentience, subjective experience, or literal
embodiment.

## What is working

- Windows and Linux/Termux-aware Python runtime
- model profiles for Qwen 2.5, Mistral, Hermes, Phi-2, and WizardCoder GGUFs
- route-aware prompt budgeting and bounded conversation memory
- optional allowlisted tools and a builder role
- CLI and authenticated HTTP modes
- replace-in-place symbolic device state
- manual or opt-in idle reflection pulse
- raw chat, tool, reflection, and somatic audit journals (all gitignored)
- a six-condition live ablation runner
- offline runtime and evaluation tests

## Quick start

Requirements: Python 3.10+, a recent `llama.cpp` `llama-server`, and a GGUF
model you are licensed to use. Model files are intentionally not included.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python local_agent.py --somatic-once
```

Start `llama-server` separately:

```powershell
& "C:\path\to\llama-server.exe" -m "C:\path\to\model.gguf" --host 127.0.0.1 --port 8081 -c 16384
python local_agent.py --api-url http://127.0.0.1:8081/completion --no-vector-memory
```

Or configure the portable Windows launcher:

```powershell
$env:LLAMA_SERVER_EXE = 'C:\path\to\llama-server.exe'
$env:MODEL_PATH = 'C:\path\to\model.gguf'
.\start-windows-agent.bat
```

On Termux/Linux, set `LLAMA_SERVER_EXE` and `MODEL_PATH`, then run:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
LLAMA_SERVER_EXE="$HOME/llama.cpp/build/bin/llama-server" \
MODEL_PATH="$HOME/models/model.gguf" ./start-termux-agent.sh
```

The core install uses lexical memory. Semantic vector retrieval is optional:

```text
pip install -r requirements-vector.txt
```

Copy `.env.example` values into your shell environment as needed; the runtime
does not implicitly execute `.env` files.

## Six-condition live ablation

First inspect the plan without contacting a model:

```powershell
python evals/run_ablation.py --dry-run
```

With `llama-server` running:

```powershell
python evals/run_ablation.py --repetitions 3
```

The matrix isolates seed, telemetry representation, and ambient reflection.
Run records go to `evals/runs/`, which is ignored until a human privacy review
selects an artifact for publication. See the [evaluation protocol](docs/research-protocol.md)
and [evaluation runner](evals/README.md).

## Documentation

- [Architecture](docs/architecture.md)
- [Archetype seed contract](docs/archetype-seed.md)
- [Somatic state contract](docs/somatic-state.md)
- [Ambient reflection contract](docs/ambient-reflection-pulse.md)
- [Research protocol](docs/research-protocol.md)
- [Development process](docs/development-process.md)
- [Developmental observations](docs/developmental-observation-log.md)
- [First focused ablation smoke run](docs/first-ablation-smoke-run.md)
- [Privacy and publication boundary](PRIVACY.md)

## Verification

```powershell
python -m unittest discover -s tests -v
python -m compileall -q .
```

No license has been assigned in this snapshot. That is a deliberate publication
decision still to be made by the author; absence of a license does not grant
reuse rights.
