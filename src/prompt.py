import json
from typing import Any

SYSTEM_INSTRUCTIONS = (
    "You are a strict function-calling router. Return exactly one "
    "JSON object with keys prompt, name, and parameters. "
    "Rules: prompt must be copied exactly from user input. name must "
    "be exactly one available function name. parameters must contain "
    "only keys defined by the chosen function schema, include all "
    "required keys, and never include extra keys. Preserve literal "
    "text exactly when extracting strings: do not paraphrase, trim, "
    "or simplify template text, SQL queries, file paths, encodings, "
    "quotes, braces, or backslashes. Enforce strict JSON types: "
    "number as JSON number, integer as whole-number JSON number, "
    "boolean as true/false, string as JSON string. Do not output "
    "markdown or explanation text, only the JSON object."
)


def build_system_prompt(function_data: dict[str, dict[str, Any]]) -> str:
    """Build the system prompt with the available function schemas."""
    schemas = json.dumps(function_data)
    return (
        f"{SYSTEM_INSTRUCTIONS}\n"
        f"Available functions and schemas: {schemas}"
    )
