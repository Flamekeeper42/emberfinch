# Development process

Emberfinch grew through iterative pair development between the author and an
OpenAI coding agent. The coding agent helped inspect the repository, separate a
large prototype into modules, implement tests, exercise a local Qwen model, and
turn ambiguous outputs into tighter prompt and telemetry contracts.

The private working conversation is not included. It contains personal context,
unrelated future architectures, and exploratory language unnecessary to
reproduce this snapshot. This document records the relevant engineering process
without presenting the transcript as research data.

## Representative loop

1. The author proposed an intended experience or constraint, such as compact
   symbolic device context.
2. The pair reduced it to a mechanism with explicit data and trust boundaries.
3. Offline tests established deterministic invariants.
4. A local Qwen2.5 3B model was probed with paired prompts.
5. Ambiguous interpretations were treated as design feedback, not evidence of
   model awareness.
6. Labels and prompt contracts were revised, then regression-tested.

Examples include changing ambiguous `Power: 100%` text into separate battery
charge and supply fields, omitting poetic thermal language when no temperature
is available, and stating that somatic text describes the wrapper host rather
than literal biology.

AI-generated code and prose remain subject to author review. Tests and the
evaluation protocol are part of that boundary; neither proves the behavioral
hypotheses.
