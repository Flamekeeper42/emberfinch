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

## Video demonstration

[Watch the 2-minute 51-second Emberfinch Build Week demonstration](https://youtu.be/iQ6ZU3-nh9w).
It shows deterministic somatic-state rendering, the bounded prompt architecture,
a controlled live Qwen 2.5 3B response, and the registered ablation findings.

> **Research prototype:** Provided on an "AS IS" basis, without warranties or
> conditions of any kind. See [LICENSE](LICENSE).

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

## Built with Codex during OpenAI Build Week

Emberfinch began as a private local-agent prototype. During the July 13–21,
2026 Build Week period, the author collaborated with Codex using GPT-5.6 Sol
(high reasoning) to turn that prototype into this auditable snapshot.

Codex accelerated repository inspection, modular extraction, cross-platform
configuration, test construction, local llama.cpp/Qwen execution, controlled
comparison tooling, privacy review, and documentation. The author made the key
product and research decisions: keeping Emberfinch an orientation rather than a
performed character; separating deterministic somatic monitoring from model
reflection; using symbolic state as bounded data rather than literal biology;
and retaining null and adverse findings instead of presenting generated text as
evidence of model experience.

The primary Codex session spans the baseline audit and the later Build Week
extensions. Work after the event opened includes the live Qwen validation,
Emberfinch seed, ambient reflection mechanism, somatic state, evaluation
controls, ablation runner, and publication audit.

```text
Primary Codex session: 019f5bbc-1499-7f23-a5c9-3dd489fe913f
Codex model: gpt-5.6-sol (high reasoning)
```

The private session transcript is not included because it contains personal and
unrelated research context. The session ID, dated Git history, selected
observations, and [development process](docs/development-process.md) provide the
reviewable implementation trail.

## Six-condition live ablation

First inspect the plan without contacting a model:

```powershell
python evals/run_ablation.py --dry-run --repetitions 5
```

With `llama-server` running:

```powershell
python evals/run_ablation.py --preflight --repetitions 5
python evals/run_ablation.py --repetitions 5
```

The matrix isolates seed, telemetry representation, and ambient reflection.
Run records go to `evals/runs/`, which is ignored until a human privacy review
selects an artifact for publication. See the [evaluation protocol](docs/research-protocol.md)
and [evaluation runner](evals/README.md). The first registered Qwen2.5 3B run is
reported in [Qwen2.5 3B ablation results](docs/qwen3b-ablation-results.md).
Development-only runs require the explicit `--exploratory` flag.

## Documentation

- [Architecture](docs/architecture.md)
- [Archetype seed contract](docs/archetype-seed.md)
- [Somatic state contract](docs/somatic-state.md)
- [Ambient reflection contract](docs/ambient-reflection-pulse.md)
- [Research protocol](docs/research-protocol.md)
- [Qwen2.5 3B ablation results](docs/qwen3b-ablation-results.md)
- [Development process](docs/development-process.md)
- [Developmental observations](docs/developmental-observation-log.md)
- [First focused ablation smoke run](docs/first-ablation-smoke-run.md)
- [Privacy and publication boundary](PRIVACY.md)

## Verification

Judges can exercise the deterministic mechanisms without downloading a model or
rebuilding native dependencies:

```powershell
pip install -r requirements.txt
python -m unittest discover -s tests -v
python local_agent.py --somatic-once
python evals/run_ablation.py --dry-run
python -m compileall -q .
```

The full conversational demonstration requires a compatible GGUF and a running
`llama-server`, as described in Quick start. Supported platforms are Windows and
Linux/Termux; GPU temperature is optional and other unavailable signals remain
explicitly unknown.

## License

Copyright 2026 St John Rutherford. Licensed under the Apache License, Version
2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
