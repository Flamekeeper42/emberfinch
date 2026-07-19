# Developmental observation log

## Interpretation boundary

This is a laboratory notebook of implementation conditions and generated model
text. It does not establish consciousness, sentience, subjective experience,
embodiment, self-knowledge, stable personality, or emergent agency. “Reflection”
and “somatic” name wrapper mechanisms. Outputs are stochastic continuations
under recorded prompts.

## Observation 001 — raw and symbolic device context

Source: [first somatic comparison](first-somatic-comparison.md)

Under one Qwen2.5 3B Instruct Q5 run, raw and symbolic prompts derived from the
same snapshot produced compatible high-level descriptions. Earlier trials also
revealed two ambiguities: `Power: 100%` was read as load rather than battery
charge, and metaphor for unavailable temperature was read as a measurement.
The implementation separated battery from supply and stopped rendering poetic
language for unknown axes.

This is a recorded design observation, not evidence of device awareness.

## Observation 002 — seeded and unseeded pair

Source: [first seed comparison](first-seed-comparison.md)

In one nonzero-temperature paired run, the seeded response translated symbolic
imagery into plainer operating language, while the unseeded response repeated
more metaphor. The seeded reflection used language involving precision,
calibration, and interpretation. A single stochastic pair cannot establish a
stable seed effect.

## Verified software invariants

- Somatic classification is deterministic and makes no model call.
- Current somatic state replaces the preceding prompt block.
- Raw measurements enter normal dialogue only after an explicit diagnostic tool
  request.
- Reflection receives bounded complete turns and current symbolic state, not
  retrieved memory, tool entries, or earlier reflections.
- Reflections do not become dialogue turns and expire from active context.
- The seed is a fixed system prefix and never becomes dialogue or memory.
- Seed and state identifiers are journaled for comparison.

## Open questions

- Are seed-associated differences stable across repeated generations?
- When do symbolic phrases encourage unsupported inference?
- How do effects vary across model families and quantizations?
- Does active reflection improve continuity or merely add anchoring noise?

## Observation 003 — first focused ablation smoke run

Source: [first focused ablation smoke run](first-ablation-smoke-run.md)

The corrected harness completed all 18 requests, but the active reflection
introduced an unsupported “controlled environment,” and several symbolic
responses inferred readiness or stability beyond the canonical labels. These
are adverse L1 observations and are retained as evaluation targets rather than
interpreted as a mechanism benefit.
