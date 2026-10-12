import json
from typing import Any


def audit_inputs(rows: list[dict[str, Any]]) -> dict[str, int]:
    if not isinstance(rows, list):
        raise ValueError("Expected rows to be a list")

    seen_inputs: dict[str, str] = {}
    same_target_duplicates = 0

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Row {idx} must be a dictionary")
        if "input" not in row or "target" not in row:
            raise ValueError(f"Row {idx} missing required 'input' or 'target' key")

        target = row["target"]
        if not isinstance(target, str):
            raise ValueError(f"Row {idx} target must be a string, got {type(target).__name__}")

        raw_input = row["input"]
        try:
            canonical = json.dumps(
                raw_input,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as err:
            raise ValueError(f"Row {idx} contains non-JSON-compliant or invalid input: {err}") from err

        if canonical in seen_inputs:
            if seen_inputs[canonical] != target:
                raise ValueError(
                    f"Contradictory target for canonical input: "
                    f"expected {seen_inputs[canonical]!r}, got {target!r}"
                )
            same_target_duplicates += 1
        else:
            seen_inputs[canonical] = target

    return {
        "rows": len(rows),
        "unique_inputs": len(seen_inputs),
        "same_target_duplicates": same_target_duplicates,
    }
