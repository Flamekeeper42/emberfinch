# Privacy and publication boundary

This repository contains source code, synthetic evaluation context, and selected
development observations. It intentionally excludes the author's private
working conversation, personal agent memory, model weights, secrets, and
machine-specific paths.

## Local data produced at runtime

Depending on configuration, `ai_memory/` may contain conversation memory, raw
chat archives, tool traces, reflection artifacts, somatic transitions, and
vector indexes. `evals/runs/` may contain generated responses and a physical
telemetry snapshot. Both locations are ignored by Git.

Review every candidate artifact before publication. In particular, check user
messages, assistant responses, tool output, paths, model filenames, host
metadata, and free-text notes.

## Telemetry boundary

The somatic collector is restricted to memory load, battery/supply state, and
temperature when available. It does not intentionally collect usernames,
process names, serial numbers, network details, hardware identifiers, or file
paths. A live run record can still reveal broad device capacity and operating
condition, so it remains private until reviewed.

## Repository checks before publishing

```powershell
git status --ignored --short
rg -n -i "password|token|secret|api[_-]?key|C:\\Users\\|/home/|/data/data/com.termux/files/home" .
git diff --check
```

These checks supplement rather than replace human review.
