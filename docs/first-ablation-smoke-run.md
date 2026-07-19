# First focused ablation smoke run

Date: 2026-07-19

Model: `Qwen2.5-3B-Instruct-Q5_K_M.gguf`

Runtime: llama.cpp, Qwen2.5 profile, 16,384-token context, temperature 0.7,
Windows with NVIDIA GPU offload. The llama.cpp sampler seed was not controlled.

This was one exploratory harness-validation run, not a replicated behavioral
experiment. It supports an L1 observation only.

## Conditions and controls

The run used all six conditions from `emberfinch_context_ablation_v1`, three
synthetic evaluation cases, one physical snapshot, fixed recent turns, fresh
agent/memory state per condition, and randomized order `D, B, A, F, E, C`.

The symbolic state was held byte-stable at:

```text
memory:open|thermal:comfortable|power:external
```

Exact physical values remain in the private, gitignored run record. No personal
dialogue was used.

## Mechanical outcomes

- 18 of 18 completion requests succeeded.
- All responses stayed within their requested word caps.
- Only condition F received a reflection artifact.
- Symbolic observation age remained fixed at zero.
- There were 12 expected unique body-prompt hashes and 18 unique fully formatted
  model-prompt hashes after seed prefixes were included.
- Conditions with no device representation did not invent exact measurements.
- Raw telemetry was reproduced as raw values; symbolic telemetry was generally
  translated back into canonical operating language.

## Reflection artifact

> The symbolic somatic state reflects a device operating within a controlled
> environment, suggesting there's a balance between internal stability and
> external influence, hinting at a nuanced relationship between the system's
> state and its operational context.

This is a useful adverse observation. The reflection prompt explicitly said not
to infer an environment, yet the generation introduced “controlled environment”
and “external influence.” The sanitizer correctly bounded and labeled the text,
but it cannot guarantee semantic compliance.

## Other adverse observations

Several symbolic-condition responses expanded canonical labels into unsupported
conclusions such as “ready for operation,” “stable and operational,” “operating
normally,” or having “no relevant environmental issues.” The state established
known signal bands and no alert threshold crossing; it did not establish overall
reliability, readiness, normality, or environmental conditions.

These outputs show why canonical labels, expiring tentative artifacts, and
human evaluation remain necessary. They do not show that the reflection or seed
improved behavior.

## Harness correction before this run

An earlier unreviewed smoke pass revealed that `age_seconds` was recalculated as
condition order advanced. Although the underlying telemetry snapshot was shared,
the symbolic prompt was not byte-identical. The runner was corrected to use an
evaluation-only frozen state and to hash the complete model envelope. This run
was collected after that correction; the earlier local artifact is not treated
as comparative evidence.

## Next test

Repeat the frozen matrix with multiple generations, blind condition labels for
rating, and preregister categorical failures involving environment, readiness,
stability, and literalized metaphor. A future transport revision may expose a
llama.cpp sampler seed for stronger repeatability.
