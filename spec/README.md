# Kernel spec bundle schema

`kernel-spec-bundle-v1.schema.json` is the machine-parseable JSON Schema for
`coreglass/kernel-spec-bundle/v1`. One bundle binds one kernel implementation
to:

- `kernel`: source identity, target backend/architecture, launch shape, and
  typed arguments;
- `numerics`: storage/reference dtypes, rounding, ULP and top-k KL ceilings,
  and the Coreglass gate checks a producer must run;
- `spill_occupancy`: register-file geometry, maximum spill/shared-memory
  counters, and either a residency floor or an explicit `no-public-ceiling`
  statement.

The schema is strict (`additionalProperties: false`) so a misspelt ceiling is
rejected instead of silently disappearing. Provenance is part of every section;
an omitted measurement is uncertified, never zero.

`kernel-spec-bundle-v1.sample.json` is a valid example. CI validates it before
running the Python test suite with:

```sh
python3 tools/ci/validate_spec_bundle.py
```

The validator is standard-library Python. It interprets the JSON Schema file;
it does not hard-code the sample. Validate another bundle with:

```sh
python3 tools/ci/validate_spec_bundle.py path/to/bundle.json \
  --schema spec/kernel-spec-bundle-v1.schema.json
```
