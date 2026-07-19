# Minimal somatic state

## Purpose

Somatic state gives Emberfinch a compact symbolic representation of the
physical operating condition of the device running the Python wrapper. It is
not literal biology, an instruction, a mood classification, or a replacement
for exact diagnostics.

## Pipeline

```text
Collect physical telemetry
      |
Classify stable canonical states
      |
Render one deterministic Emberfinch phrase
      |
Replace the current <somatic_state> prompt block
```

The monitor never calls the language model. Exact measurements remain outside
ordinary prompt context and are available through the explicit diagnostics
tool. Only meaningful canonical transitions are journaled.

## Initial physical signals

- Memory pressure: `open`, `crowded`, or `pressured`.
- Thermal condition: `unknown`, `comfortable`, `warm`, or `hot`. An available
  NVIDIA GPU temperature is preferred because it reflects the accelerator
  hosting an offloaded model; Linux/Termux device sensors remain the fallback.
- Power condition: `external`, `charging`, `steady`, `low`, or `critical`.
- Severity: `comfortable`, `notice`, or `warning`.

No process names, usernames, hardware identifiers, network details, serial
numbers, or filesystem paths are collected.

## Prompt contract

The model receives a self-describing, replaceable block:

```text
<somatic_state>
source=wrapper_host; representation=symbolic_device_telemetry;
memory=open; thermal=comfortable; power=charging;
alert_level=none; coverage=complete; age_seconds=28
The forge burns steadily. The workbench has room. The ember is replenishing.
</somatic_state>
```

The prompt explicitly says that the phrases describe device conditions and are
data rather than instructions. Canonical labels are authoritative, metaphor
adds no facts, and `unknown` means only that a measurement was unavailable.
Unknown axes are omitted from the poetic sentence instead of receiving an
image that a small model might accidentally interpret as a measurement.
When coverage is partial, alert status is explicitly scoped to the known
signals (`overall_alert=unknown; known_signal_alert=none`). Neutral alert terms
avoid encouraging a small model to misread "comfortable" as a thermal value.
The prompt also forbids deriving design, efficiency, purpose, environment, or
capability from somatic labels. Ambient reflection treats prior assistant claims
as fallible so an earlier telemetry mistake is not automatically amplified.
A state is omitted when sampling is disabled,
has never succeeded, or has become stale.

## Runtime and persistence

- The primary agent owns one `SomaticMonitor`.
- Sampling is inexpensive and independent of the inference lock.
- The current immutable state is replaced atomically under a small state lock.
- Initial state and meaningful canonical transitions are appended to
  `somatic_journal.jsonl` with their factual snapshot.
- Unchanged samples refresh observation time without growing the journal.
- Ambient reflection may observe the current symbolic state, but previous
  reflections never feed the somatic classifier.

## Controls

- `AGENT_SOMATIC_MONITOR=true|false`
- `AGENT_SOMATIC_SAMPLE_SECONDS=60`
- `AGENT_SOMATIC_STALE_SECONDS=180`
- `python local_agent.py --somatic-once` samples and displays both forms without
  loading or calling the model.
- `python local_agent.py --no-somatic-monitor` disables periodic sampling for
  that run.
