"""Validate Coreglass spec bundle v1 JSON files against ``spec/spec-bundle-v1.schema.json``.

Uses ``jsonschema`` (Draft 2020-12) when installed — and requires it when ``--require-jsonschema``
is passed (as in CI) — plus a standard-library Draft 2020-12 subset validator so local
``python3 -m unittest discover -s tests`` works offline with zero extra packages.

    python3 -m tools.ci.validate_spec_bundle                         # validate spec/sample-bundle-v1.json
    python3 -m tools.ci.validate_spec_bundle --require-jsonschema    # require jsonschema Draft202012Validator

Exit 0: schema and every bundle are valid. Exit 1: validation error. Exit 2: unreadable file,
invalid JSON, or missing ``jsonschema`` under ``--require-jsonschema``.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA = ROOT / "spec" / "spec-bundle-v1.schema.json"
DEFAULT_BUNDLE = ROOT / "spec" / "sample-bundle-v1.json"
DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"

_SUPPORTED_KEYWORDS = {
    "$schema", "$id", "$defs", "$ref", "title", "description", "type", "const", "enum",
    "required", "properties", "additionalProperties", "minProperties", "propertyNames",
    "minimum", "maximum", "minLength", "pattern", "items", "minItems", "uniqueItems", "oneOf",
}
_VALID_TYPES = {"object", "array", "string", "boolean", "integer", "number", "null"}


def _compile_ecma_pattern(pattern: str) -> re.Pattern[str]:
    """Compile an ECMA-262-style regex with ASCII classes and strict end-of-string `$` (no trailing newline)."""
    out, in_class, escaped = [], False, False
    for ch in pattern:
        if escaped:
            out.append(ch)
            escaped = False
        elif ch == "\\":
            out.append(ch)
            escaped = True
        elif ch == "[" and not in_class:
            in_class = True
            out.append(ch)
        elif ch == "]" and in_class:
            in_class = False
            out.append(ch)
        elif ch == "$" and not in_class:
            out.append(r"\Z")
        else:
            out.append(ch)
    return re.compile("".join(out), re.ASCII)


def _load_jsonschema():
    try:
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import SchemaError
    except ModuleNotFoundError:
        return None, None
    return Draft202012Validator, SchemaError


def _is_number(value) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _matches_type(value, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return type(value) is int
    if expected == "number":
        return _is_number(value)
    if expected == "null":
        return value is None
    return False


def _resolve_ref(root: dict, ref: str) -> dict:
    if not ref.startswith("#/"):
        raise ValueError(f"only local JSON Pointer $ref is supported, got {ref!r}")
    node = root
    for part in ref[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or key not in node:
            raise ValueError(f"unresolvable $ref: {ref}")
        node = node[key]
    if not isinstance(node, dict):
        raise ValueError(f"$ref {ref} does not point to a schema object")
    return node


def _check_schema_node(node: dict, root: dict, path: str, errors: list[str]) -> None:
    if not isinstance(node, dict):
        errors.append(f"{path}: schema node must be an object")
        return
    unknown = sorted(set(node) - _SUPPORTED_KEYWORDS)
    if unknown:
        errors.append(f"{path}: unsupported schema keywords: {', '.join(unknown)}")
    if "$ref" in node:
        try:
            _resolve_ref(root, node["$ref"])
        except ValueError as exc:
            errors.append(f"{path}: {exc}")
    if "type" in node and node["type"] not in _VALID_TYPES:
        errors.append(f"{path}.type: invalid type {node['type']!r}")
    for key in ("minimum", "maximum"):
        if key in node and not _is_number(node[key]):
            errors.append(f"{path}.{key}: expected a finite number, got {node[key]!r}")
    if "pattern" in node:
        try:
            _compile_ecma_pattern(node["pattern"])
        except (TypeError, re.error) as exc:
            errors.append(f"{path}.pattern: invalid regex: {exc}")
    for key in ("properties", "$defs"):
        if key in node:
            if not isinstance(node[key], dict):
                errors.append(f"{path}.{key}: expected an object")
            else:
                for name, sub in node[key].items():
                    _check_schema_node(sub, root, f"{path}.{key}.{name}", errors)
    for key in ("items", "propertyNames"):
        if key in node:
            _check_schema_node(node[key], root, f"{path}.{key}", errors)
    if "additionalProperties" in node:
        addl = node["additionalProperties"]
        if isinstance(addl, dict):
            _check_schema_node(addl, root, f"{path}.additionalProperties", errors)
        elif not isinstance(addl, bool):
            errors.append(f"{path}.additionalProperties: expected boolean or schema object")
    if "oneOf" in node:
        if not isinstance(node["oneOf"], list) or not node["oneOf"]:
            errors.append(f"{path}.oneOf: expected a non-empty list")
        else:
            for idx, sub in enumerate(node["oneOf"]):
                _check_schema_node(sub, root, f"{path}.oneOf[{idx}]", errors)


def check_schema(schema: dict, *, require_jsonschema: bool = False) -> list[str]:
    """Validate that `schema` is a well-formed Draft 2020-12 JSON Schema."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return ["$: schema root must be a JSON object"]
    if schema.get("$schema") != DRAFT_2020_12:
        errors.append(f"$: expected $schema {DRAFT_2020_12!r}, got {schema.get('$schema')!r}")
    _check_schema_node(schema, schema, "$", errors)

    validator_cls, schema_err = _load_jsonschema()
    if validator_cls is not None:
        try:
            validator_cls.check_schema(schema)
        except schema_err as exc:
            errors.append(f"jsonschema metaschema: {exc.message}")
    elif require_jsonschema:
        raise RuntimeError("jsonschema package is required (--require-jsonschema) but not installed")
    return errors


def _validate_node(
    schema: dict, instance, root: dict, path: str, errors: list[str], seen_refs: frozenset[str] = frozenset()
) -> None:
    if "$ref" in schema:
        ref = schema["$ref"]
        if ref in seen_refs:
            errors.append(f"{path}: cyclic $ref {ref!r}")
            return
        _validate_node(_resolve_ref(root, ref), instance, root, path, errors, seen_refs | {ref})

    if "type" in schema and not _matches_type(instance, schema["type"]):
        errors.append(f"{path}: expected type {schema['type']}, got {type(instance).__name__}")
        return
    if "const" in schema and (type(instance) is not type(schema["const"]) or instance != schema["const"]):
        errors.append(f"{path}: expected {schema['const']!r}, got {instance!r}")
    if "enum" in schema and not any(type(instance) is type(item) and instance == item for item in schema["enum"]):
        errors.append(f"{path}: {instance!r} is not one of {schema['enum']!r}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: length {len(instance)} is below minLength {schema['minLength']}")
        if "pattern" in schema and _compile_ecma_pattern(schema["pattern"]).search(instance) is None:
            errors.append(f"{path}: {instance!r} does not match pattern {schema['pattern']!r}")

    if _is_number(instance):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} is below minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} exceeds maximum {schema['maximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: {len(instance)} items is below minItems {schema['minItems']}")
        if schema.get("uniqueItems"):
            seen = set()
            for item in instance:
                marker = (type(item).__name__, json.dumps(item, sort_keys=True))
                if marker in seen:
                    errors.append(f"{path}: duplicate item {item!r} violates uniqueItems")
                    break
                seen.add(marker)
        if "items" in schema:
            for idx, item in enumerate(instance):
                _validate_node(schema["items"], item, root, f"{path}[{idx}]", errors)

    if isinstance(instance, dict):
        if "minProperties" in schema and len(instance) < schema["minProperties"]:
            errors.append(f"{path}: {len(instance)} properties is below minProperties {schema['minProperties']}")
        for req in schema.get("required", ()):
            if req not in instance:
                errors.append(f"{path}: missing required property {req!r}")
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        prop_names = schema.get("propertyNames")
        for key, value in instance.items():
            child = f"{path}.{key}"
            if prop_names is not None:
                _validate_node(prop_names, key, root, f"{path}.<key:{key}>", errors)
            if key in props:
                _validate_node(props[key], value, root, child, errors)
            elif addl is False:
                errors.append(f"{path}: additional property {key!r} is not allowed")
            elif isinstance(addl, dict):
                _validate_node(addl, value, root, child, errors)

    if "oneOf" in schema:
        matches = 0
        for branch in schema["oneOf"]:
            branch_errors: list[str] = []
            _validate_node(branch, instance, root, path, branch_errors)
            if not branch_errors:
                matches += 1
        if matches != 1:
            errors.append(f"{path}: expected value to match exactly 1 branch of oneOf, matched {matches}")


def validate_bundle(schema: dict, bundle, *, require_jsonschema: bool = False) -> list[str]:
    """Validate `bundle` against `schema`, running jsonschema (when installed) and stdlib checks."""
    errors: list[str] = []
    _validate_node(schema, bundle, schema, "$", errors)

    validator_cls, _ = _load_jsonschema()
    if validator_cls is not None:
        js_errors = sorted(validator_cls(schema).iter_errors(bundle), key=lambda e: list(e.absolute_path))
        for exc in js_errors:
            loc = "$" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in exc.absolute_path)
            msg = f"jsonschema {loc}: {exc.message}"
            if msg not in errors:
                errors.append(msg)
    elif require_jsonschema:
        raise RuntimeError("jsonschema package is required (--require-jsonschema) but not installed")
    return errors


def _reject_constant(token: str):
    raise ValueError(f"non-standard JSON constant {token!r} is not allowed")


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--bundle", type=Path, action="append", dest="bundles")
    parser.add_argument("--require-jsonschema", action="store_true")
    args = parser.parse_args(argv)
    bundles = args.bundles or [DEFAULT_BUNDLE]

    try:
        schema = _read_json(args.schema)
        schema_errors = check_schema(schema, require_jsonschema=args.require_jsonschema)
    except (ValueError, RuntimeError) as exc:
        print(f"validate_spec_bundle: {exc}", file=sys.stderr)
        return 2
    if schema_errors:
        for err in schema_errors:
            print(f"{args.schema}: {err}", file=sys.stderr)
        return 1

    had_error = False
    for path in bundles:
        try:
            doc = _read_json(path)
            errors = validate_bundle(schema, doc, require_jsonschema=args.require_jsonschema)
        except (ValueError, RuntimeError) as exc:
            print(f"validate_spec_bundle: {exc}", file=sys.stderr)
            return 2
        if errors:
            had_error = True
            for err in errors:
                print(f"{path}: {err}", file=sys.stderr)
        else:
            print(f"{path}: ok")
    return 1 if had_error else 0


if __name__ == "__main__":
    sys.exit(main())
