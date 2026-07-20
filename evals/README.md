# Ablation runner

`run_ablation.py` executes the focused six-condition matrix in
`ablation_plan.json`. It captures evidence; it does not automatically prove or
score a behavioral effect.

Preview without a server:

```text
python evals/run_ablation.py --dry-run --repetitions 5
```

Run the registered five-repetition evaluation against `AGENT_API_URL`:

```text
python evals/run_ablation.py --repetitions 5
```

Registered mode is the default. Before contacting the model it verifies the
frozen plan, cases, seed, and protocol; requires a clean descendant of the
registration commit; hashes the GGUF and llama-server executable; records Git,
server, and bounded hardware provenance; and verifies that the same server PID,
start time, properties, and Git commit remain in place through the run. Set
`LLAMA_SERVER_EXE` or pass `--llama-server-exe` if the executable cannot be
resolved from the listener process.

Windows listener identity is read through PowerShell. Termux/Linux uses `lsof`
or `ss`; install `lsof` with `pkg install lsof` if neither command can expose
the listening process.

With the real server running, perform the same readiness checks without making
any completion requests:

```text
python evals/run_ablation.py --preflight --repetitions 5
```

Only continue to the registered command when preflight reports `status: ready`
and `model_calls: 0`.

Development runs must be labeled explicitly:

```text
python evals/run_ablation.py --exploratory --repetitions 1 --conditions A,D
```

Exploratory options include `--api-url`, `--model-path`, `--model-profile`,
`--snapshot-file`, `--conditions`, `--order-seed`, and `--output`. Those options
cannot override the frozen registered design.

Each run writes `manifest.json`, `records.jsonl`, `reflections.jsonl`, and
`telemetry_snapshot.json`. The output directory is ignored by Git. Symbolic
observation age is frozen at zero so condition order cannot change the input.
Records contain exact outputs, paired sampler seeds, disabled prompt-cache
flags, and hashes of both the shared body prompt and the fully formatted model
prompt, including any seed prefix. A mid-run invariant failure marks the run
invalid instead of silently producing registered evidence.

After a complete run, create the blinded rating package and separately stored
condition key:

```text
python evals/blind_review.py evals/runs/<run-id>
```

Rate `review/ratings.csv` before opening `private/review_key.jsonl`. The exporter
uses opaque randomized identifiers, refuses to overwrite an existing package,
and hashes its source and output files.

After human ratings are complete, record and independently verify a freeze
receipt containing the final ratings hash before opening the private key. The
attestation flag is an explicit procedural assertion that the condition key has
not yet been opened:

```text
python evals/freeze_ratings.py evals/runs/<run-id> --attest-key-unopened
```

The registered analysis script refuses to proceed if `ratings.csv`, the
blinded items, or the private key no longer matches its recorded hash:

```text
python evals/analyze_review.py evals/runs/<run-id>
```

The script writes machine-readable and Markdown results beneath the ignored
run directory. It reports ordinal distributions, paired win/tie/loss counts,
failure categories and affected IDs, repetition-level factual differences, and
the registered decision-rule checks. Publishing any response-level derivative
still requires privacy review.

Run files may contain broad device telemetry or generated text. Review them
before copying anything into a tracked location. Do not hand-edit raw records,
manifests, review items, or the private key.
