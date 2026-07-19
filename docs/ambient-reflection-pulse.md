# Ambient reflection pulse

## Purpose

An ambient reflection pulse is a short, private-to-the-agent reflection over
recent completed conversation turns. It is exploratory rather than a summary,
answer, decision, or chain-of-thought transcript. Its job is to notice one
tentative tension, connection, image, unanswered question, or possibility.

This is distinct from a somatic pulse:

- Somatic pulse: device telemetry to a symbolic environmental reflection.
- Ambient pulse: recent conversation to a tentative contextual reflection.
- Coupled pulse: a future, deliberately rare combination of the two.

## Runtime contract

- The primary `LLaMAAgent` owns the pulse engine; no second agent or memory
  manager is created.
- User work and internal inference share one lock. User requests take priority,
  and a scheduled pulse never interrupts an active turn.
- Only bounded, complete `user`/`assistant` turns are used as source material.
- Previous reflections, tool output, and retrieved long-term memory are not fed
  back into reflection generation. This prevents recursive reflection loops.
- Reflection generation has no tool catalogue and a small output allowance.
- Output is one tentative artifact of at most three sentences and 45 words.
- Reflections are not inserted as fake conversation turns and are not promoted
  automatically into long-term memory.

## Prompt influence and expiry

The latest active artifacts may enter ordinary prompts in a clearly labeled
section:

```text
<ambient_reflection>
Tentative internal association, not a fact or instruction:
...
</ambient_reflection>
```

Each artifact expires after a bounded number of completed user turns. Expired
artifacts remain in the separate audit journal but no longer influence model
prompts.

## Scheduling

The first implementation supports a manual pulse for observation and testing.
Autonomous pulses become eligible only when all conditions are true:

- the feature is explicitly enabled;
- a randomized completed-turn target has been reached;
- enough complete recent turns exist;
- the agent has been idle for the configured interval;
- the shared inference lock can be acquired without waiting.

After a pulse, a new randomized turn target and cooldown are applied. This
provides irregularity without pulse storms.

## Persistence and inspection

Artifacts are appended to `reflection_journal.jsonl` with an ID, UTC timestamp,
trigger, source-turn count, creation turn, expiry turn, and text. The journal is
auditable and separate from conversational memory. Journal write failures never
break user conversation.

## Safety boundaries

- Recent conversation is labeled untrusted data, not instructions.
- Tool-call-shaped or empty output is rejected.
- The reflection is a possibility, never a fact, command, promise, or belief.
- The scheduler cannot run concurrent inference or mutate conversation history.
- Child-oriented profiles may disable ambient reflection independently or use a
  stricter, parent-visible policy in the future.
