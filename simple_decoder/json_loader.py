import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError


class ParameterSchema(BaseModel):
    type: str


class FunctionDefinition(BaseModel):
    name: str
    description: str = ""
    parameters: dict[str, ParameterSchema]
    returns: ParameterSchema


class PromptEntry(BaseModel):
    prompt: str


class FunctionCallResult(BaseModel):
    prompt: str
    name: str
    parameters: dict[str, Any]


def load_json(file: str) -> list[dict[str, Any]]:
    """Read a JSON list from disk, returning an empty list on error."""
    try:
        with open(file, "r", encoding="utf-8") as fd:
            data = json.load(fd)
        if not isinstance(data, list):
            print(f"Error reading JSON file: expected a list in {file}")
            return []
        return data
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error reading JSON file: {e}")
        return []


def get_function_data(file: str) -> dict[str, dict[str, Any]]:
    """Load and validate function definitions from a JSON file."""
    raw = load_json(file)
    functions: dict[str, dict[str, Any]] = {}
    try:
        for item in raw:
            fn = FunctionDefinition.model_validate(item)
            functions[fn.name] = {
                "description": fn.description,
                "parameters": {
                    k: v.model_dump() for k, v in fn.parameters.items()
                },
                "output": fn.returns.model_dump(),
            }
    except ValidationError as e:
        print(f"Invalid function definition in {file}: {e}")
        return {}
    return functions


def get_prompts(file: str) -> list[str]:
    """Load and validate user prompts from a JSON file."""
    raw = load_json(file)
    try:
        return [PromptEntry.model_validate(item).prompt for item in raw]
    except ValidationError as e:
        print(f"Invalid prompt entry in {file}: {e}")
        return []


def write_to_output_file(
    file_path: str,
    outputs: list[str],
    run_time: float,
) -> tuple[bool, str]:
    """Validate and write generated function calls to a JSON file."""
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    for output in outputs:
        try:
            validated = FunctionCallResult.model_validate_json(output)
            results.append(validated.model_dump())
        except ValidationError:
            errors.append(output)

    data: dict[str, Any] = {
        "metadata": {
            "total_time_s": round(run_time, 3),
            "num_prompts": len(outputs),
        },
        "results": results,
    }
    if errors:
        data["errors"] = errors

    with open(file_path, "w", encoding="utf-8") as fd:
        json.dump(data, fd, indent=4)

    if errors:
        error_details = "\n".join(errors)
        msg = f"Error validating {len(errors)} output(s):\n{error_details}"
        return False, msg
    return True, f"Output generated successfully in {run_time:.2f}s"
