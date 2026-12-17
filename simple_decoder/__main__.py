import sys
import time
from argparse import ArgumentParser
from pathlib import Path

from .generation import Simple_Decoder
from .json_loader import get_function_data, get_prompts, write_to_output_file
from .llm_sdk.model import Small_Language_Model


def run_generation(
    decoder: Simple_Decoder,
    definitions: str,
    prompt_file_path: str,
    output_file_path: str,
    verbose: bool = False,
) -> tuple[bool, str]:
    """Generate schema-constrained responses for all prompts in input file."""
    function_data = get_function_data(definitions)
    prompts = get_prompts(prompt_file_path)

    if not function_data or not prompts:
        return False, (
            "Error accessing input data, invalid input file detected"
        )

    outputs: list[str] = []
    start_time = time.perf_counter()
    for prompt in prompts:
        outputs.append(
            decoder.generate_response(prompt, function_data, verbose)
        )
    run_time = time.perf_counter() - start_time

    return write_to_output_file(output_file_path, outputs, run_time)


def interactive_loop(
    decoder: Simple_Decoder,
    definitions: str,
    prompt_file_path: str,
    output_file_path: str,
    verbose: bool,
) -> None:
    """Optional interactive menu loop reusing a single loaded model."""
    message = ""
    while True:
        print("\033[2J\033[H=== Simple Decoder ===\n")
        print(
            "Menu:\n1. Generate responses\n2. Modify flags\n"
            "3. Read output file\n0. Exit\n"
        )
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
                    _, message = run_generation(
                        decoder,
                        definitions,
                        prompt_file_path,
                        output_file_path,
                        verbose,
                    )
                except Exception as e:
                    message = f"Unable to generate output: {e}"
            case 2:
                print("\033[2J\033[H=== Modify flags ===\n")
                print(f"Current --function_definitions: {definitions}")
                new_def = input("New value (leave empty to skip): ").strip()
                if new_def:
                    definitions = new_def

                print(f"\nCurrent --input: {prompt_file_path}")
                new_in = input("New value (leave empty to skip): ").strip()
                if new_in:
                    prompt_file_path = new_in

                print(f"\nCurrent --output: {output_file_path}")
                new_out = input("New value (leave empty to skip): ").strip()
                if new_out:
                    output_file_path = new_out

                print(f"\nCurrent --verbose: {verbose}")
                new_v = input(
                    "Set verbose [True/False] (leave empty to skip): "
                ).strip().lower()
                if new_v in {"y", "yes", "true"}:
                    verbose = True
                elif new_v in {"n", "no", "false"}:
                    verbose = False

                message = (
                    "Flags updated:\n"
                    f"--function_definitions={definitions}\n"
                    f"--input={prompt_file_path}\n"
                    f"--output={output_file_path}\n"
                    f"--verbose={verbose}"
                )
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


def main() -> None:
    """CLI entry point."""
    parser = ArgumentParser(
        description="Constrained JSON function-calling decoder")

    parser.add_argument("--function_definitions",
                        default="data/input/function_definitions.json")
    parser.add_argument("--input",
                        default="data/input/function_calling_tests.json")
    parser.add_argument("--output",
                        default="data/output/function_calls.json")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B",
                        help="Hugging Face model (default: Qwen/Qwen3-0.6B)")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"],
                        default=None,
                        help="Device override (default: auto-detect)")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--interactive", action="store_true",
                        help="Launch the interactive menu")

    args = parser.parse_args()
    model = Small_Language_Model(args.model, device=args.device)
    decoder = Simple_Decoder(model)

    if args.interactive:
        interactive_loop(decoder,
                         args.function_definitions,
                         args.input,
                         args.output,
                         args.verbose)
        return

    success, message = run_generation(decoder,
                                      args.function_definitions,
                                      args.input,
                                      args.output,
                                      args.verbose)
    print(message)
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
