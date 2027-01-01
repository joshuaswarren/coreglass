# Coreglass Spec Bundle v1 Schema

Machine-parseable JSON Schema (Draft 2020-12) defining the Coreglass v1 spec bundle across
three required sub-bundles:

| Sub-bundle | What it defines |
|---|---|
| `kernel` | Kernel name, backend, target architecture, source path, SHA-256 digest, and shared/threadgroup memory budget |
| `numerics` | Supported dtypes, ULP tolerances, bitwise determinism, top-k KL ceiling, rounding contract, and optional ANE accumulator bounds |
| `spill_occupancy` | Zero-or-bounded register spill/scratch ceilings and either a published occupancy table (`mode: "table"`) or an explicit unstated-ceiling declaration (`mode: "no-ceiling"`, e.g. Apple AGX) |

## Files

- [`spec-bundle-v1.schema.json`](spec-bundle-v1.schema.json) — Draft 2020-12 JSON Schema (`coreglass/spec-bundle/v1`).
- [`sample-bundle-v1.json`](sample-bundle-v1.json) — Synthetic sample bundle (`prov: "demo"`) matching Coreglass defaults and validated in CI.

## Validation

```sh
python3 -m tools.ci.validate_spec_bundle                         # stdlib or jsonschema if installed
python3 -m tools.ci.validate_spec_bundle --require-jsonschema    # strict Draft 2020-12 check in CI
python3 -m unittest -v tests.test_spec_bundle_schema
```

Declarative invariant packs checked by `coreglass check-specs` remain in [`../specs/`](../specs/README.md).
