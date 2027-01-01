#!/usr/bin/env python3
"""Validate Coreglass kernel spec bundles against their JSON Schema.

Coreglass is standard-library only, so CI cannot rely on a jsonschema wheel
being present. This is a small JSON Schema draft 2020-12 validator for the
keywords used by spec/kernel-spec-bundle-v1.schema.json. It is generic over
the schema document: changing the schema changes what is accepted here.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEMA = ROOT / "spec" / "kernel-spec-bundle-v1.schema.json"
DEFAULT_BUNDLE = ROOT / "spec" / "kernel-spec-bundle-v1.sample.json"


class SchemaError(ValueError):
    """The schema itself is not one this validator can evaluate."""


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-JSON numeric constant {value}")


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"{path}: cannot read strict JSON: {exc}") from exc


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return not isinstance(value, float) or math.isfinite(value)


def _is_integer(value: Any) -> bool:
    """JSON Schema integer: a finite number with zero fractional part."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value) and value.is_integer()


def _type_ok(value: Any, kind: str) -> bool:
    if kind == "null":
        return value is None
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, list)
    if kind == "number":
        return _is_number(value)
    if kind == "integer":
        return _is_integer(value)
    if kind == "string":
        return isinstance(value, str)
    raise SchemaError(f"unsupported JSON Schema type {kind!r}")


def _json_equal(left: Any, right: Any) -> bool:
    """JSON equality without Python's bool/int collision."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if _is_number(left) and _is_number(right):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return left == right


def _canonical(value: Any) -> str:
    """Type-aware form for uniqueItems, so 1 and true stay distinct."""
    if isinstance(value, bool):
        return "bool:" + str(value).lower()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # JSON Schema numeric equality is mathematical: 1, 1.0, -0 and 0.0 are
        # the same value. Normalize integral floats so uniqueItems cannot miss
        # a duplicate merely because the producer wrote it with a decimal point.
        if value == 0:
            return "number:int:0"
        if isinstance(value, float) and value.is_integer():
            return "number:int:" + str(int(value))
        if isinstance(value, int):
            return "number:int:" + str(value)
        return "number:float:" + repr(value)
    if isinstance(value, str):
        return "string:" + value
    if value is None:
        return "null"
    if isinstance(value, list):
        return "[" + ",".join(_canonical(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(repr(k) + ":" + _canonical(value[k]) for k in sorted(value)) + "}"
    return repr(value)


def _child(path: str, key: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        return f"{path}.{key}"
    return f"{path}[{key!r}]"


def _compile_schema_pattern(pattern: str) -> re.Pattern[str]:
    """Compile the small ECMA-262 regex subset used here.

    Python's default \\d/\\w classes accept Unicode while ECMA-262's are ASCII.
    Python `$` also matches before a trailing newline, unlike ECMA-262. The v1
    schema only uses `$` as the final anchor, so rewrite that final unescaped
    anchor to Python's absolute-end `\\Z`.
    """
    translated = pattern
    if pattern.endswith("$"):
        backslashes = 0
        index = len(pattern) - 2
        while index >= 0 and pattern[index] == "\\":
            backslashes += 1
            index -= 1
        if backslashes % 2 == 0:
            translated = pattern[:-1] + r"\Z"
    return re.compile(translated, re.ASCII)


def _resolve_ref(ref: str, root_schema: dict[str, Any]) -> Any:
    if not ref.startswith("#/"):
        raise SchemaError(f"only local schema refs are supported, got {ref!r}")
    node: Any = root_schema
    for raw in ref[2:].split("/"):
        key = raw.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or key not in node:
            raise SchemaError(f"unresolvable schema ref {ref!r}")
        node = node[key]
    return node


# Keywords this validator evaluates, plus JSON Schema annotations that are safe
# to ignore. A future schema edit that uses any other applicator must fail
# closed here; silently dropping it could turn a stricter contract into a pass.
SUPPORTED_KEYWORDS = frozenset({
    "$schema", "$id", "$ref", "$defs", "$comment",
    "title", "description", "default", "deprecated", "examples", "readOnly", "writeOnly", "format",
    "type", "enum", "const",
    "properties", "patternProperties", "additionalProperties", "required", "minProperties", "maxProperties",
    "items", "prefixItems", "minItems", "maxItems", "uniqueItems",
    "minLength", "maxLength", "pattern",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "allOf", "anyOf", "oneOf", "not", "if", "then", "else",
})
_SCHEMA_MAPS = ("properties", "patternProperties", "$defs")
_SCHEMA_VALUES = ("additionalProperties", "items", "not", "if", "then", "else")
_SCHEMA_LISTS = ("prefixItems", "allOf", "anyOf", "oneOf")


def check_schema(schema: Any, root_schema: dict[str, Any] | None = None, path: str = "#") -> None:
    """Fail closed on unsupported keywords and resolve every local $ref."""
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise SchemaError(f"schema at {path} is neither an object nor a boolean")
    if root_schema is None:
        root_schema = schema

    unknown = sorted(set(schema) - SUPPORTED_KEYWORDS)
    if unknown:
        raise SchemaError(f"schema at {path} uses unsupported keywords: {', '.join(unknown)}")

    ref = schema.get("$ref")
    if ref is not None:
        if not isinstance(ref, str):
            raise SchemaError(f"schema at {path} has a non-string $ref")
        _resolve_ref(ref, root_schema)
        siblings = sorted(set(schema) - {"$ref", "title", "description", "$comment"})
        if siblings:
            raise SchemaError(f"schema at {path} uses $ref with unsupported siblings: {', '.join(siblings)}")

    for key in _SCHEMA_MAPS:
        mapping = schema.get(key)
        if mapping is None:
            continue
        if not isinstance(mapping, dict):
            raise SchemaError(f"schema at {path}/{key} must be an object")
        for child_key, child in mapping.items():
            check_schema(child, root_schema, f"{path}/{key}/{child_key}")
    for key in _SCHEMA_VALUES:
        if key in schema:
            check_schema(schema[key], root_schema, f"{path}/{key}")
    for key in _SCHEMA_LISTS:
        children = schema.get(key)
        if children is None:
            continue
        if not isinstance(children, list):
            raise SchemaError(f"schema at {path}/{key} must be a list")
        for index, child in enumerate(children):
            check_schema(child, root_schema, f"{path}/{key}/{index}")


def validate(instance: Any, schema: Any, path: str = "$", root_schema: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Return validation errors as {path,message}; an empty list means valid."""
    if schema is True:
        return []
    if schema is False:
        return [{"path": path, "message": "false schema allows no value"}]
    if not isinstance(schema, dict):
        raise SchemaError(f"schema at {path} is neither an object nor a boolean")
    if root_schema is None:
        root_schema = schema

    if "$ref" in schema:
        target = _resolve_ref(schema["$ref"], root_schema)
        # The v1 schema uses refs as standalone applicators. If a future edit
        # adds siblings, treat that as a schema error rather than silently
        # applying a draft-incompatible subset.
        siblings = set(schema) - {"$ref", "description", "title"}
        if siblings:
            raise SchemaError(f"$ref with sibling keywords is unsupported: {sorted(siblings)}")
        return validate(instance, target, path, root_schema)

    errors: list[dict[str, str]] = []

    def error(message: str, at: str = path) -> None:
        errors.append({"path": at, "message": message})

    if "const" in schema and not _json_equal(instance, schema["const"]):
        error(f"expected constant {schema['const']!r}, got {instance!r}")
    if "enum" in schema and not any(_json_equal(instance, option) for option in schema["enum"]):
        error(f"expected one of {schema['enum']!r}, got {instance!r}")

    kinds = schema.get("type")
    if kinds is not None:
        if isinstance(kinds, str):
            kinds = [kinds]
        if not isinstance(kinds, list) or not kinds:
            raise SchemaError("type must be a string or a non-empty list")
        if not any(_type_ok(instance, kind) for kind in kinds):
            error(f"expected type {'/'.join(kinds)}, got {type(instance).__name__}")

    if isinstance(instance, dict):
        props = schema.get("properties", {})
        patterns = schema.get("patternProperties", {})
        if not isinstance(props, dict) or not isinstance(patterns, dict):
            raise SchemaError("properties and patternProperties must be objects")
        for key in schema.get("required", []):
            if key not in instance:
                error(f"missing required property {key!r}")
        if "minProperties" in schema and len(instance) < schema["minProperties"]:
            error(f"expected at least {schema['minProperties']} properties, got {len(instance)}")
        if "maxProperties" in schema and len(instance) > schema["maxProperties"]:
            error(f"expected at most {schema['maxProperties']} properties, got {len(instance)}")
        for key, subschema in props.items():
            if key in instance:
                errors.extend(validate(instance[key], subschema, _child(path, key), root_schema))
        matched = set(props) & set(instance)
        for pattern, subschema in patterns.items():
            try:
                regex = _compile_schema_pattern(pattern)
            except re.error as exc:
                raise SchemaError(f"bad patternProperties regex {pattern!r}: {exc}") from exc
            for key, value in instance.items():
                if regex.search(key):
                    matched.add(key)
                    errors.extend(validate(value, subschema, _child(path, key), root_schema))
        additional = schema.get("additionalProperties", True)
        extras = [key for key in instance if key not in matched]
        if additional is False:
            for key in extras:
                error(f"additional property {key!r} is not allowed", _child(path, key))
        elif additional is not True:
            for key in extras:
                errors.extend(validate(instance[key], additional, _child(path, key), root_schema))

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            error(f"expected at least {schema['minItems']} items, got {len(instance)}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            error(f"expected at most {schema['maxItems']} items, got {len(instance)}")
        if schema.get("uniqueItems"):
            seen: set[str] = set()
            for index, item in enumerate(instance):
                marker = _canonical(item)
                if marker in seen:
                    error(f"duplicate item at index {index}", f"{path}[{index}]")
                seen.add(marker)
        prefix = schema.get("prefixItems", [])
        if prefix:
            if len(instance) < len(prefix):
                error(f"expected at least {len(prefix)} tuple items, got {len(instance)}")
            for index, subschema in enumerate(prefix[:len(instance)]):
                errors.extend(validate(instance[index], subschema, f"{path}[{index}]", root_schema))
            if "items" in schema:
                for index in range(len(prefix), len(instance)):
                    errors.extend(validate(instance[index], schema["items"], f"{path}[{index}]", root_schema))
        elif "items" in schema:
            for index, item in enumerate(instance):
                errors.extend(validate(item, schema["items"], f"{path}[{index}]", root_schema))

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            error(f"expected length at least {schema['minLength']}, got {len(instance)}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            error(f"expected length at most {schema['maxLength']}, got {len(instance)}")
        if "pattern" in schema:
            try:
                pattern = _compile_schema_pattern(schema["pattern"])
            except re.error as exc:
                raise SchemaError(f"bad pattern regex {schema['pattern']!r}: {exc}") from exc
            if not pattern.search(instance):
                error(f"string {instance!r} does not match pattern {schema['pattern']!r}")

    if _is_number(instance):
        if "minimum" in schema and instance < schema["minimum"]:
            error(f"expected >= {schema['minimum']}, got {instance}")
        if "maximum" in schema and instance > schema["maximum"]:
            error(f"expected <= {schema['maximum']}, got {instance}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            error(f"expected > {schema['exclusiveMinimum']}, got {instance}")
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            error(f"expected < {schema['exclusiveMaximum']}, got {instance}")
        if "multipleOf" in schema:
            quotient = instance / schema["multipleOf"]
            if not math.isclose(quotient, round(quotient), rel_tol=1e-12, abs_tol=1e-12):
                error(f"expected a multiple of {schema['multipleOf']}, got {instance}")

    if "if" in schema:
        if_valid = not validate(instance, schema["if"], path, root_schema)
        branch = schema.get("then") if if_valid else schema.get("else")
        if branch is not None:
            errors.extend(validate(instance, branch, path, root_schema))

    for index, subschema in enumerate(schema.get("allOf", [])):
        errors.extend(validate(instance, subschema, path, root_schema))
    if "anyOf" in schema and not any(not validate(instance, subschema, path, root_schema) for subschema in schema["anyOf"]):
        error("does not match any anyOf branch")
    if "oneOf" in schema:
        matches = sum(not validate(instance, subschema, path, root_schema) for subschema in schema["oneOf"])
        if matches != 1:
            error(f"matches {matches} oneOf branches, expected exactly 1")
    if "not" in schema and not validate(instance, schema["not"], path, root_schema):
        error("matches a forbidden `not` schema")

    return errors


def validate_files(bundle_path: Path, schema_path: Path) -> tuple[list[dict[str, str]], str | None]:
    """(instance errors, schema marker); ValueError means unreadable input."""
    schema = load_json(schema_path)
    if not isinstance(schema, dict):
        raise ValueError(f"{schema_path}: schema root must be a JSON object")
    marker = schema.get("properties", {}).get("schema", {}).get("const")
    check_schema(schema)
    bundle = load_json(bundle_path)
    return validate(bundle, schema, root_schema=schema), marker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, default=DEFAULT_BUNDLE,
                        help=f"bundle to validate (default: {DEFAULT_BUNDLE.relative_to(ROOT)})")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA,
                        help=f"JSON Schema path (default: {DEFAULT_SCHEMA.relative_to(ROOT)})")
    args = parser.parse_args(argv)

    try:
        errors, marker = validate_files(args.bundle, args.schema)
    except (ValueError, SchemaError) as exc:
        print(f"spec-bundle-schema: {exc}", file=sys.stderr)
        return 2
    if errors:
        for item in errors:
            print(f"spec-bundle-schema: {args.bundle}: {item['path']}: {item['message']}", file=sys.stderr)
        return 1
    label = marker or "schema-valid document"
    try:
        shown = args.bundle.relative_to(ROOT)
    except ValueError:
        shown = args.bundle
    print(f"{shown}: valid {label}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
