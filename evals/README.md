# Ablation runner

`run_ablation.py` executes the focused six-condition matrix in
`ablation_plan.json`. It captures evidence; it does not automatically prove or
score a behavioral effect.

Preview without a server:

```text
python evals/run_ablation.py --dry-run
```

Run three repetitions against `AGENT_API_URL`:

```text
python evals/run_ablation.py --repetitions 3
```

Useful options include `--api-url`, `--model-path`, `--model-profile`,
`--snapshot-file`, `--conditions A,B,D`, `--order-seed`, and `--output`.

Each run writes `manifest.json`, `records.jsonl`, and
`telemetry_snapshot.json`. The output directory is ignored by Git. Symbolic
observation age is frozen at zero so condition order cannot change the input.
Records contain exact outputs plus hashes of both the shared body prompt and the
fully formatted model prompt, including any seed prefix.

Run files may contain broad device telemetry or generated text. Review them
before copying anything into a tracked location. The wrapper controls condition
order but does not currently set a llama.cpp sampler seed, so repetition is
required and this limitation is recorded in the manifest.
