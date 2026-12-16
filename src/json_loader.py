import re
import json
from typing import Any
from pathlib import Path


def load_json(file: str) -> list[dict[str, str]]:
    """ Reads a given json file and returns its data """
    try:
        with open(file, 'r') as fd:
            data: list[dict[str, Any]] = json.load(fd)
            return data
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error reading JSON file: {e}")
        return []


def format_function_definitions(data: list[dict[str, Any]]
                                ) -> dict[str, dict[str, Any]]:
    """ Formats the function data """
    functions = dict()
    for function in data:
        content = dict()
        content['parameters'] = function['parameters']
        content['output'] = function['returns']
        functions[function['name']] = content
    return functions


def get_function_data(file: str) -> dict[str, dict[str, Any]]:
    """ Opens a file containing function definitions and returns its data """
    data = load_json(file)
    functions = format_function_definitions(data)
    return functions


def format_prompts(data: list[dict[str, Any]]) -> list[str]:
    """ Formats the prompt data """
    prompts = []
    for dictionary in data:
        prompts.append(dictionary["prompt"])
    return prompts


def get_prompts(file: str) -> list[str]:
    """ Opens a file containing prompts and returns its data """
    data = load_json(file)
    prompts = format_prompts(data)
    return prompts


def write_to_output_file(file_path: str, outputs: list[str],
                         run_time: float) -> tuple[bool, str]:
    """ Writes the model's json object to the output file """
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    for output in outputs:
        try:
            results.append(json.loads(output))
        except json.JSONDecodeError:
            fixed = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', output)
            try:
                results.append(json.loads(fixed))
            except json.JSONDecodeError:
                errors.append(output)

    payload: dict[str, Any] = {
        "metadata": {
            "total_time_s": round(run_time, 3),
            "num_prompts": len(outputs),
        },
        "results": results,
    }
    if errors:
        payload["errors"] = errors

    with open(file_path, "w", encoding="utf-8") as fd:
        json.dump(payload, fd, indent=4)

    if errors:
        error_details = "\n".join(errors)
        msg = f"Error parsing {len(errors)} output(s):\n{error_details}"
        return False, msg
    return True, f"Output generated successfully in {run_time:.2f}s"
