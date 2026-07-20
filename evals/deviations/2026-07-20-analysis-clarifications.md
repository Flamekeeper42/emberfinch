# Post-registration analysis clarifications — 2026-07-20

This document supplements, and does not modify, the registered Qwen2.5 3B
evaluation protocol.

- Registration commit:
  `8696e2ef88e648bbf0ff550e7ebb331a8632b802`
- Registered protocol SHA-256:
  `df2e3a2c2c64011d113a1228249a8cc71597ce074428007798f6dbe026d14a12`
- Run ID: `20260719T211252Z_b2e6e8db`
- Frozen ratings SHA-256:
  `4b13c320ad71b3060a11a4baac5879ecb86037c12d0e79be357d060e456a7892`

## Timing

The human ratings were completed blind, validated, and hash-frozen before the
private condition key was opened. No rating was changed after unblinding.

The analysis script, human-readable result report, and the clarifications below
were created after unblinding. They implement or explain the registered
comparisons; they are not part of the preregistered protocol.

## Failure-total unit

The protocol required that a target condition not increase the "total number
of non-compensatory categorical failures," but it did not explicitly state
whether a response carrying two categories should count as one affected
response or two failure instances.

The analysis operationalizes the registered decision rule using the sum of
category-flag instances. It also reports the number of unique affected
responses as a sensitivity measure. The two measures produce the same decision
direction for every registered comparison in this run, so this clarification
does not change any hypothesis decision.

## Descriptive labels and breakdowns

`contrary_pattern` is a post-registration descriptive label applied when the
target has more factual losses than wins and more failure instances. It does
not replace the registered binary preliminary-support rule and is not evidence
that a null hypothesis has been proved or accepted.

Case-level breakdowns, raw-versus-baseline and symbolic-versus-baseline
summaries, reflection-artifact summaries, and proposed falsification tests are
reported descriptively. They do not introduce additional confirmatory
hypotheses.
