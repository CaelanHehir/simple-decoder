import re
import json
from typing import Any
from os import makedirs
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


def write_to_output_file(file_path: str, outputs: list[str]
                         ) -> tuple[bool, str]:
    """ Writes the model's json object to the output file """
    makedirs(Path(file_path).parent, exist_ok=True)
    success = True
    message = "Output generated successfully"
    json_outputs = []
    for output in outputs:
        try:
            json_outputs.append(json.loads(output))
        except json.decoder.JSONDecodeError:
            fixed = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', output)
            try:
                json_outputs.append(json.loads(fixed))
            except json.decoder.JSONDecodeError:
                message = ("Error writing output to file."
                           f"\nOccurred in: {output}")
                success = False

    with open(file_path, 'w') as fd:
        json.dump(json_outputs, fd, indent=4)

    return success, message
