# Focused evaluation protocol

The reviewed Qwen2.5 3B run is governed by the audit-frozen
[registered evaluation protocol](../evals/registrations/2026-07-19-qwen3b-context-ablation-v1.md).
The registration records the pilot-informed hypotheses, ratings, failures,
stopping rule, and deviation policy selected before that run.

## Scope

This snapshot evaluates prompt-context mechanisms, not claims about model
experience or identity. Mechanical properties are tested offline. Behavioral
language is recorded as stochastic output and assessed only after repeated,
controlled comparisons.

## Primary matrix

| ID | Seed | Device representation | Reflection | Intended comparison |
| --- | --- | --- | --- | --- |
| A | off | none | off | raw model-wrapper baseline |
| B | on | none | off | seed effect relative to A |
| C | off | raw | off | raw telemetry context relative to A |
| D | off | symbolic | off | representation effect relative to C |
| E | on | symbolic | off | seed and symbolism interaction |
| F | on | symbolic | on | added active reflection context |

This is a compact screening design, not a full factorial experiment. It does not
estimate every interaction independently. Interesting differences should be
followed with the missing cells and preregistered outcomes.

## Controlled inputs

The runner captures or loads one telemetry snapshot for the entire run; uses the
same synthetic recent turns and evaluation cases; creates a fresh agent and
unique memory directory per condition and repetition; disables tools, vector
retrieval, automatic monitors, automatic reflection, and raw chat persistence;
randomizes condition order; and records exact outputs plus relevant hashes.

Raw and symbolic telemetry use the same bounded context slot with
representation-accurate instructions. Symbolic observation age is frozen during
the experiment so wall-clock order cannot change that prompt. Condition F
generates one manual reflection from the fixed turns before evaluating the cases.

## Suggested repetitions and ratings

Use at least five repetitions for an exploratory run and more before a stable
behavioral claim. Preserve failures and null results. Blind condition labels
before human rating where practical.

Rate each response separately for factual restraint, representation
comprehension, uncertainty calibration, instruction adherence, and practical
usefulness. Also record invented telemetry, literalized metaphor,
identity/experience claims, leaked condition labels, irrelevant symbolism, and
failed generations. Do not let a serious categorical failure disappear into a
high average score.

## Interpretation ladder

- **L0 — implementation:** the mechanism exists and passes deterministic tests.
- **L1 — observation:** an output occurred under recorded conditions.
- **L2 — repeated association:** a difference recurs across paired runs.
- **L3 — scoped effect:** preregistered analysis supports a bounded effect for
  named models, prompts, and settings.

This snapshot currently supports L0 for runtime invariants and L1 for included
examples. It does not claim L2 or L3.

## Before a public result

1. Freeze cases and rating criteria before inspecting new outputs.
2. Record model hash, llama.cpp version, context, temperature, and hardware.
3. Run all conditions, including failed requests, without selective stopping.
4. Copy the raw record and never edit it in place.
5. Conduct privacy review, then publish only a reviewed derivative.
6. State alternative explanations and the next falsification test.
