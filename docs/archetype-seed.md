# Archetype seed contract

## Purpose

The archetype seed supplies a stable orientation for the loaded model without
turning that orientation into dialogue, retrieved memory, or a performed
character. Emberfinch's finalized seed lives at `seeds/emberfinch.txt`.

## Lifecycle

1. The seed is read once at agent startup as bounded, strict UTF-8 text.
2. Its SHA-256 digest is calculated for audit and experiment comparison.
3. ChatML profiles receive it as the first `system` message. Other profiles
   receive it as the first fixed content in their native instruction envelope.
4. The same immutable text prefixes ordinary chat, tool repair/synthesis, and
   ambient reflection inference.
5. It is never appended to `context_history`, conversation memory, retrieved
   memory, or the raw dialogue fields.

llama.cpp's `/completion` interface is stateless, so the seed must technically
be present in every request. This is not per-turn accumulation: it remains one
fixed prefix and benefits from llama.cpp prompt-prefix caching.

## Budget and failure behavior

The fixed seed token estimate is reserved before route-aware history and memory
allocation. At least 256 tokens must remain for the ordinary request prompt.
An enabled seed that is missing, empty, invalid UTF-8, or larger than
`AGENT_SEED_MAX_BYTES` prevents agent startup rather than silently changing the
model's orientation.

## Audit metadata

`seed_name` and `seed_sha256` are recorded with raw chat and tool traces.
Ambient reflection records include `seed_sha256`. The `/health` response reports
the active seed name and digest without returning its full text.

## Controls

- `AGENT_SEED_ENABLED=true|false`
- `AGENT_SEED_FILE=seeds/emberfinch.txt`
- `AGENT_SEED_MAX_BYTES=16384`
- `python local_agent.py --seed-file path/to/seed.txt`
- `python local_agent.py --no-seed`

Disabling the seed is primarily an experimental control for direct seeded versus
unseeded comparisons.
