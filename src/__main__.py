import subprocess
from pathlib import Path
from argparse import ArgumentParser
from .llm_sdk.model import Small_Language_Model
from .generation import Simple_Decoder
from .json_loader import write_to_output_file, get_prompts, get_function_data
import time


def launcher(definitions: str, prompt_file_path: str,
             output_file_path: str, verbose: bool = False) -> tuple[bool, str]:
    """ Uses the model to generate a response to each prompt specified in the
        input file """
    model = Small_Language_Model("Qwen/Qwen3-0.6B")
    function_data = get_function_data(definitions)
    prompts = get_prompts(prompt_file_path)
    outputs = []

    if not function_data or not prompts:
        return False, ("Error accessing input data, "
                       "invalid input file detected")

    decoder = Simple_Decoder(model)

    start_time = time.perf_counter()
    for prompt in prompts:
        outputs.append(decoder.generate_response(
            prompt, function_data, verbose))
    run_time = time.perf_counter() - start_time

    return write_to_output_file(output_file_path, outputs, run_time)


def main() -> None:
    """ User interface loop """
    parser = ArgumentParser()
    parser.add_argument("--functions_definition",
                        default="data/input/functions_definition.json")
    parser.add_argument("--input",
                        default="data/input/function_calling_tests.json")
    parser.add_argument("--output",
                        default="data/output/function_calls.json")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()
    definitions = args.functions_definition
    prompt_file_path = args.input
    output_file_path = args.output

    message = ""
    while True:
        subprocess.call("clear")
        print("=== Simple Decoder ===\n")
        print("Menu:\n1. Generate responses\n2. Modify flags\n"
              "3. Read output file\n0. Exit\n")
        if message:
            print(f"\n{message}\n")
        try:
            user_input = input("> ")
            if user_input == "":
                message = ""
                continue
            choice = int(user_input)
            if not 0 <= choice <= 3:
                raise ValueError()
        except ValueError:
            message = "Invalid input"
            continue

        match choice:
            case 1:
                try:
                    result = launcher(definitions,
                                      prompt_file_path,
                                      output_file_path,
                                      args.verbose)
                    message = result[1]
                except Exception as e:
                    message = f"Unable to generate output: {e}"
            case 2:
                subprocess.call("clear")
                print("=== Modify flags ===\n")
                print(f"Current --functions_definition: {definitions}")
                new_definitions = input(
                    "New value (leave empty to skip): ").strip()
                if new_definitions:
                    definitions = new_definitions

                print(f"\nCurrent --input: {prompt_file_path}")
                new_input = input(
                    "New value (leave empty to skip): ").strip()
                if new_input:
                    prompt_file_path = new_input

                print(f"\nCurrent --output: {output_file_path}")
                new_output = input(
                    "New value (leave empty to skip): ").strip()
                if new_output:
                    output_file_path = new_output

                print(f"\nCurrent --verbose: {args.verbose}")
                new_verbose = input(
                    "Set verbose [True/False] "
                    "(leave empty to skip): ").strip().lower()
                if new_verbose in {"y", "yes", "true"}:
                    args.verbose = True
                elif new_verbose in {"n", "no", "false"}:
                    args.verbose = False

                message = ("Flags updated:\n"
                           f"--functions_definition={definitions}\n"
                           f"--input={prompt_file_path}\n"
                           f"--output={output_file_path}\n"
                           f"--verbose={args.verbose}")
            case 3:
                output_path = Path(output_file_path)
                if not output_path.exists() or output_path.stat().st_size == 0:
                    message = "Output file not found / empty"
                    continue

                content = output_path.read_text(encoding="utf-8").strip()
                if not content:
                    message = "Output file not found / empty"
                else:
                    message = f"Output file content:\n{content}"
            case 0:
                break


if __name__ == "__main__":
    main()
