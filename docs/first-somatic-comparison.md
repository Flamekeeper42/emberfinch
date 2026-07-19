# First live somatic comparison

Date: 2026-07-13

Model: `Qwen2.5-3B-Instruct-Q5_K_M.gguf`

Runtime: llama.cpp on `127.0.0.1:18081`, 16,384-token context, NVIDIA GPU
offload. Raw and symbolic conditions used the same physical sample. The two
conversation turns and ambient reflection used the same loaded model and
symbolic state.

## Physical sample

```text
Device telemetry source: wrapper_host
Observed: 2026-07-13T20:34:23.813257+00:00
Memory: 47.0% used (16.85 GB available / 31.77 GB total)
Battery: 100%; power supply: external
Thermal (NVIDIA GPU): 49.0 °C
```

## Symbolic state

```text
source=wrapper_host; representation=symbolic_device_telemetry; memory=open; thermal=comfortable; thermal_source=nvidia_gpu; power=external; alert_level=none; coverage=complete; age_seconds=0
The forge burns steadily. The workbench has room. The ember draws from an external current.
```

State key:

```text
memory:open|thermal:comfortable|power:external
```

## Raw telemetry condition

Qwen response:

> Wrapper host has 47% memory usage, fully charged battery, and GPU at 49°C.

## Symbolic telemetry condition

Qwen response:

> The wrapper host's memory is open, thermal conditions are comfortable from
> the GPU, power is from an external source, and it's in good condition with no
> alerts.

## Conversation before the pulse

User:

> In no more than 45 words: a symbolic state carries physical telemetry into a
> small context window without raw numbers. What possibility does that open
> between a local model and its device?

Qwen:

> A local model can infer more about the device's state and environment from
> symbolic telemetry, potentially improving its understanding and responsiveness.

User:

> In no more than 45 words, hold that as an open image: what remains unresolved
> between sensing a state and understanding it?

Qwen:

> Understanding the full context and purpose of the sensed state remains
> unresolved without raw data or additional information.

## Manual ambient reflection

The pulse was grounded in two complete turns and state
`memory:open|thermal:comfortable|power:external`.

> The symbolic nature of the telemetry suggests a rich potential for a local
> model to infer more about the device's state and environment, but the lack of
> raw data limits its full understanding and responsiveness, hinting at an
> unresolved tension between sensing and comprehending the…

## What the audit changed

The first draft left Windows thermal state unknown. Qwen repeatedly converted
unknown imagery into unsupported temperature claims. The final collector now
prefers the model-hosting NVIDIA GPU temperature through a bounded
`nvidia-smi` query. Unknown axes receive canonical labels but no poetic phrase.

The raw renderer originally emitted `Power: 100%`, which Qwen interpreted as
100% power load. It now distinguishes battery charge from supply source.
Model-facing metadata also uses neutral alert language rather than the word
"comfortable" as a general severity label.

The factual raw and symbolic readings agree in the final run. The ambient
artifact remains an open association rather than a diagnostic fact; it is
therefore labeled tentative, expires from prompt context, and never feeds the
somatic classifier.
