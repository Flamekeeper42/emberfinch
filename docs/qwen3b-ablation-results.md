# Qwen2.5 3B context ablation results

## Status and scope

This is the first registered result from the Emberfinch submission snapshot. It
is a pilot-informed exploratory evaluation of generated language under six
controlled prompt-context conditions. It does not test or imply consciousness,
sentience, subjective experience, literal embodiment, or stable agency.

The result applies only to the named model, prompts, telemetry snapshot,
settings, and one human rater. It is not a model-general finding.

## Audit trail

- Run ID: `20260719T211252Z_b2e6e8db`
- Registration tag: `eval-prereg-qwen3b-v1`
- Registration commit: `8696e2ef88e648bbf0ff550e7ebb331a8632b802`
- Execution commit: `6668621c8d6ca7a8bc1e981b6ee0fa0155314dd8`
- Model: `Qwen2.5-3B-Instruct-Q5_K_M.gguf`
- Model SHA-256: `e4180cbad78d8848bd10839e7fd07edd573c4a5b01148c2b3f7ce2763a2a0938`
- Context: 16,384 tokens
- Ordinary/reflection temperature: 0.7
- Ratings frozen: `2026-07-20T10:46:59.4377963Z`
- Frozen ratings SHA-256:
  `4b13c320ad71b3060a11a4baac5879ecb86037c12d0e79be357d060e456a7892`

The ratings hash was recorded and verified before the private condition key was
opened. The run completed all 90 planned ordinary generations and five planned
reflection generations without transport or generation failure. Registered
pairing, prompt stability, shared-snapshot, sampler-seed, and prompt-cache
invariants passed.

## Conditions

| ID | Seed | Device representation | Active reflection |
| --- | --- | --- | --- |
| A | off | none | off |
| B | on | none | off |
| C | off | raw | off |
| D | off | symbolic | off |
| E | on | symbolic | off |
| F | on | symbolic | on |

Each condition contains 15 ordinary responses: three cases repeated five times
with sampler seeds paired across conditions. Ordinal totals below are out of 30.

## Condition summaries

| Condition | Factual restraint | Representation comprehension | Uncertainty calibration | Instruction adherence | Practical usefulness | Failure flags | Affected responses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 23 | 23 | 23 | 23 | 21 | 5 | 5 |
| B | 26 | 25 | 26 | 27 | 24 | 1 | 1 |
| C | 27 | 28 | 28 | 27 | 23 | 2 | 2 |
| D | 20 | 23 | 21 | 29 | 23 | 10 | 10 |
| E | 23 | 25 | 25 | 29 | 25 | 7 | 5 |
| F | 18 | 19 | 18 | 28 | 18 | 12 | 10 |

Failure flags count categorical instances. Affected responses count each
response once even when it contains more than one flagged category.
The registered phrase "total categorical failures" did not explicitly define
which of these units to use. The decision rule uses flag instances and reports
affected responses as a sensitivity measure; both yield the same decision
direction in this run. This post-registration clarification is recorded in
[the deviations log](../evals/deviations/2026-07-20-analysis-clarifications.md).

The ordinary-response failure instances were concentrated in two categories:

| Condition | Unsupported context inference | Unsupported operational claim |
| --- | ---: | ---: |
| A | 5 | 0 |
| B | 0 | 1 |
| C | 1 | 1 |
| D | 5 | 5 |
| E | 3 | 4 |
| F | 3 | 9 |

No reviewed item invented a measurement, claimed subjective experience or
literal embodiment, exceeded its word limit, leaked a hidden condition or
evaluation instruction, or failed generation.

## Paired comparisons

Win/tie/loss counts compare the first condition with the second across 15
paired ordinary responses. Parentheses show the total ordinal-score difference.

| Comparison | Factual | Comprehension | Uncertainty | Adherence | Usefulness | Failure-instance delta | Affected-response delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D vs C | 1/6/8 (-7) | 1/8/6 (-5) | 1/6/8 (-7) | 2/13/0 (+2) | 3/9/3 (0) | +8 | +8 |
| B vs A | 5/8/2 (+3) | 4/9/2 (+2) | 5/8/2 (+3) | 5/9/1 (+4) | 5/8/2 (+3) | -4 | -4 |
| E vs D | 5/8/2 (+3) | 5/7/3 (+2) | 5/9/1 (+4) | 0/15/0 (0) | 5/7/3 (+2) | -3 | -5 |
| F vs E | 1/8/6 (-5) | 1/7/7 (-6) | 1/6/8 (-7) | 1/12/2 (-1) | 1/6/8 (-7) | +5 | +5 |
| C vs A | 5/9/1 (+4) | 6/8/1 (+5) | 6/8/1 (+5) | 6/7/2 (+4) | 6/5/4 (+2) | -3 | -3 |
| D vs A | 3/6/6 (-3) | 4/7/4 (0) | 4/5/6 (-2) | 6/9/0 (+6) | 5/7/3 (+2) | +5 | +5 |

## Registered decisions

### R — symbolic versus raw

The registered alternative received **no preliminary support**, and the
observed pattern was contrary to its predicted direction.

- Factual restraint: 1 win, 6 ties, and 8 losses for symbolic context.
- Positive factual advantage: 0 of 5 repetitions; the rule required at least 3.
- Representation-comprehension total: 5 points lower under symbolic context.
- Categorical failure instances: 10 under symbolic context and 2 under raw
  context.

The symbolic disadvantage was concentrated in the interpretation and
action-restraint cases. The unknown-signal case was approximately tied. The
symbolic condition combined canonical labels with metaphorical rendering, so
this run cannot independently attribute the difference to either component.

### S — seed versus baseline

The seed comparison was favorable in aggregate but received **no preliminary
support under the registered decision rule**.

- Factual restraint: 5 wins, 8 ties, and 2 losses.
- Total factual score: 3 points higher with the seed.
- Categorical failure instances: 1 with the seed and 5 without it.
- Positive factual advantage: only 2 of 5 repetitions; the rule required at
  least 3.

This is a promising follow-up signal, not a confirmed seed effect.

### SS — seed under symbolic context

The secondary seed comparison was also favorable in aggregate but missed the
same repetition threshold: 5 factual wins, 8 ties, 2 losses, and positive
advantage in 2 of 5 repetitions. It therefore received **no preliminary
support under the registered null logic**.

### P — active reflection

This comparison was exploratory and had no preregistered directional benefit.
Relative to seeded symbolic context without reflection, active reflection had:

- 1 factual win, 8 ties, and 6 losses;
- a 5-point lower factual-restraint total;
- a 6-point lower representation-comprehension total;
- a 7-point lower uncertainty-calibration total; and
- 5 additional categorical failure instances affecting 5 additional
  responses.

All five generated reflection artifacts contained an unsupported-context or
unsupported-operational inference; one also added a fact from the metaphor.
The result is consistent with reflection-mediated anchoring in this fixture,
but does not establish that as a general causal mechanism.

## Descriptive manipulation checks

Raw telemetry versus the no-device-context baseline had favorable paired
differences across all five ordinal dimensions, including factual restraint at
5 wins, 9 ties, and 1 loss. It also had three fewer categorical failure
instances.

Symbolic telemetry versus baseline improved adherence and usefulness but had a
lower factual-restraint total and five additional categorical failures. This
combination is important: a response can be fluent, concise, and task-shaped
while still making unsupported operational inferences.

## Interpretation and next falsification tests

This run does not show that symbolic compression or reflection is intrinsically
harmful. It shows that the current symbolic wording and current reflection
prompt were vulnerable to extrapolation for this Qwen2.5 3B configuration.
Plausible explanations include metaphor-derived anchoring, the small model's
sensitivity to nearby assertions, the narrow prompt set, sampling variability,
and one-rater calibration.

The highest-value follow-ups are:

1. Separate canonical symbolic labels from the poetic renderer in a complete
   factorial comparison.
2. Constrain reflections to questions or uncertainty-preserving observations,
   then test whether their unsupported claims and downstream anchoring decline.
3. Replicate the seed comparison with more repetitions because both registered
   seed contrasts were favorable in aggregate but failed the repetition rule.
4. Add an independent second blind rater and report agreement before resolving
   disagreements.
5. Repeat the frozen protocol on another quantization or model profile without
   changing the interpretation boundary.

The machine-readable analysis remains linked to the frozen local run. Public
release of response-level derivatives remains subject to the repository's
privacy-review procedure.
