# Architecture

```text
                              fixed, hashed prefix
seeds/emberfinch.txt -------------------------------+
                                                       |
user -> CLI or HTTP -> agent core -> route/budgeter -> llama.cpp -> response
                           |              ^
                           |              |
              +------------+--------------+-------------+
              |                           |             |
       bounded memory              current somatic   active tentative
       and retrieval               state (replace)   reflection (expires)
                                          ^             ^
                                          |             |
                                 deterministic       recent complete
                                 telemetry monitor   dialogue turns
                                 (no model call)      (shared model call)
```

## Separation of concerns

- `agent_config.py`: validated environment and runtime configuration.
- `model_profiles.py` / `model_client.py`: model-family prompt envelopes,
  context discovery, and llama.cpp transport.
- `policies.py` / `prompt_budget.py`: deterministic routing and bounded prompt
  composition.
- `agent_memory.py`: bounded short-term history and optional vector retrieval.
- `agent_seed.py`: immutable seed loading and hashing.
- `somatic_state.py`: telemetry collection, canonical classification, rendering,
  and transition journal.
- `reflection_pulse.py`: bounded manual/idle exploratory generations.
- `tools.py`: allowlisted tools and filesystem boundary.
- `agent_core.py`: orchestration and lifecycle ownership.
- `agent_http.py` / `local_agent.py`: transport and command-line surfaces.

## Trust and lifecycle boundaries

| Context | Source | Dialogue? | Model-generated? | Lifetime |
| --- | --- | --- | --- | --- |
| Archetype seed | reviewed text file | no | no | process |
| Somatic state | deterministic telemetry classifier | no | no | replaced/stale |
| Ambient reflection | recent complete turns | no | yes | bounded turn TTL |
| Retrieved memory | local store | no | mixed | per request |
| Tool output | allowlisted execution | no | no | current tool step |
| Dialogue | user and assistant | yes, bounded | mixed | configured history |

Generated reflection cannot call tools, cannot recursively consume prior
reflections, and cannot silently become a user or assistant turn.
