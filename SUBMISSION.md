# Submission snapshot

## One-line description

Emberfinch is a local `llama.cpp` agent wrapper that tests whether a stable
orientation seed, deterministic symbolic device state, and bounded exploratory
reflection can give small models more coherent context without pretending those
mechanisms are memory, biology, or consciousness.

## The problem

Small local models have narrow context budgets. Conventional wrappers often
spend that budget on repeated instruction, raw diagnostic detail, and growing
conversation state. They can also blur the boundaries between retrieved data,
dialogue, tool output, and model-generated interpretation.

## The implementation

Emberfinch gives each kind of context an explicit lifecycle:

1. A seed is loaded once, hashed, and supplied as a fixed system prefix.
2. Host telemetry is collected without an LLM call and reduced to stable bands.
3. One current symbolic state replaces the previous state rather than growing
   history.
4. An optional reflection inference reads only recent complete turns and current
   symbolic state. Its output is tentative, expires, and never becomes dialogue.
5. Tools, retrieved memory, and user/assistant history retain separate trust
   boundaries.

## What can be demonstrated live

- start the same local model with seed and somatic state active;
- use `--somatic-once` to show raw telemetry and its deterministic rendering;
- have an ordinary conversation and manually trigger one reflection;
- inspect journals to show the state/reflection lifecycle;
- run the six ablation conditions against one telemetry snapshot.

## Current evidence level

The software invariants are covered by offline tests. One registered Qwen2.5 3B
run completed all 90 planned ordinary generations and five reflection
generations, followed by blind human rating and hash-frozen analysis. Raw
telemetry performed strongly in this fixture. The seed comparisons were
favorable in aggregate but missed the registered repetition threshold, while
the current symbolic and reflection conditions produced more unsupported
extrapolation. These are scoped, pilot-informed results rather than causal or
model-general findings. See the
[registered result](docs/qwen3b-ablation-results.md).

## Deliberate boundaries

- local inference and local persistence by default;
- no model weights, private chats, memory stores, secrets, or identifying device
  data in the repository;
- no consciousness, sentience, subjective-experience, or literal-embodiment
  claims;
- no automatic publication of generated runs;
- child-oriented and other private experimental profiles are outside this
  snapshot.
