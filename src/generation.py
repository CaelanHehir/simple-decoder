import json
from typing import Any
from torch import Tensor
from transformers import Cache
from .prompt import build_system_prompt
from .json_loader import get_function_data
from .llm_sdk.model import Small_Language_Model


def _is_valid_json_string_chunk(text: str) -> bool:
    """Return True if text can legally appear inside a JSON string."""
    i = 0
    while i < len(text):
        ch = text[i]
        if ord(ch) < 32 or ch == '"':
            return False
        if ch == "\\":
            if i + 1 >= len(text) or text[i + 1] not in '"\\/bfnrtu':
                return False
            i += 2
            continue
        i += 1
    return True


class Simple_Decoder:
    def __init__(self, model: Small_Language_Model) -> None:
        self.model = model

        self.logits: Tensor | None = None
        self.kv_cache: Cache | None = None
        self.verbose: bool = False

        self.vocab = self.model.get_decoded_vocab()
        self.digit_tokens: list[int] = []
        self.minus_tokens: list[int] = []
        self.dot_tokens: list[int] = []
        self.comma_tokens: list[int] = []
        self.brace_tokens: list[int] = []
        self.quote_tokens: list[int] = []
        self.string_tokens: list[int] = []
        for token_id, text in self.vocab.items():
            if text.isascii() and text.isdigit():
                self.digit_tokens.append(token_id)
            elif text == '-':
                self.minus_tokens.append(token_id)
            elif text == '.':
                self.dot_tokens.append(token_id)
            elif text.startswith(',') and text[1:].strip(" \n\r\t") == "":
                self.comma_tokens.append(token_id)
            elif text.startswith('}') and text[1:].strip(" }\n\r\t") == "":
                self.brace_tokens.append(token_id)
            elif '"' in text and text != '\\"':
                idx = text.find('"')
                before = text[:idx]
                after = text[idx + 1:]
                if (_is_valid_json_string_chunk(before)
                        and after.strip(" ,}\n\r\t") == ""):
                    self.quote_tokens.append(token_id)
            if text and _is_valid_json_string_chunk(text):
                self.string_tokens.append(token_id)
        self.all_string_tokens = self.string_tokens + self.quote_tokens

    def reset(self) -> None:
        self.kv_cache = None
        self.logits = None

    def _emit(self, text: str) -> None:
        if self.verbose:
            print(text, end="", flush=True)

    def advance(self, tokens: list[int]) -> Tensor:
        """Update logits and KV cache using the new context tokens"""
        logits, cache = self.model.get_logits(tokens, self.kv_cache)
        self.logits = logits
        self.kv_cache = cache

        return self.logits

    def add_context(self, text: str) -> Tensor:
        """Inputs the current context back into the model"""
        tokens = self.model.encode(text)[0].tolist()

        logits = self.advance(tokens)
        return logits

    def select_token(self, allowed_tokens_ids: list[int]) -> int:
        """Return the highest scoring token id"""
        assert self.logits is not None

        allowed_logits = self.logits[allowed_tokens_ids]
        chosen = int(allowed_logits.argmax().item())

        return allowed_tokens_ids[chosen]

    def choose_option(self, options: list[str]) -> str:
        """Used to force the model to choose one string out of serveral
        options"""
        option_tokens = [self.model.encode(option)[0].tolist()
                         for option in options]
        candidates = list(range(len(options)))
        pos = 0
        while len(candidates) > 1:
            allowed = [option_tokens[i][pos] for i in candidates]
            next_token = self.select_token(allowed)
            # Filter invalid candidates
            candidates = [c for c in candidates
                          if option_tokens[c][pos] == next_token]
            self.advance([next_token])
            self._emit(self.vocab[next_token])
            pos += 1
        chosen = candidates[0]
        remaining_tokens = option_tokens[chosen][pos:]
        if remaining_tokens:
            self.advance(remaining_tokens)
            self._emit(self.model.decode(remaining_tokens))
        return options[chosen]

    def generate_number(self, stop_char: str, int_only: bool = False) -> str:
        """Force the model to output a valid number"""
        output = ""
        # Limit the number to 32 digits at most
        for _ in range(32):
            # Constrain allowed tokens
            if output == "":
                allowed = list(self.digit_tokens + self.minus_tokens)
            elif output == "-" or output.endswith("."):
                allowed = list(self.digit_tokens)
            else:
                allowed = list(self.digit_tokens)
                if not int_only and "." not in output:
                    allowed += self.dot_tokens
                if stop_char == ',':
                    allowed += self.comma_tokens
                else:
                    allowed += self.brace_tokens
            # Select next token
            token_id = self.select_token(allowed)
            # Decode and check if the model generated the stop character
            gen = self.vocab[token_id]
            if gen.startswith(stop_char):
                break
            # Advance model context
            self.advance([token_id])
            self._emit(gen)
            output += gen

        return output

    def generate_string(self) -> str:
        """Force the model to output a valid string"""
        output = ""
        allowed = self.all_string_tokens
        # Limit the string to 128 characters at most
        for _ in range(128):
            # Select the next token
            token_id = self.select_token(allowed)
            gen = self.vocab[token_id]
            # Check stopping condition (unescaped quote '"')
            if '"' in gen and gen != '\\"':
                before = gen[:gen.find('"')]
                combined = output + before
                diff = len(combined) - len(combined.rstrip("\\"))
                if diff % 2 == 0:
                    if before:
                        output += before
                        self.add_context(before)
                        self._emit(before)
                    break
            # Advance model context
            self.advance([token_id])
            self._emit(gen)
            output += gen

        return output

    def generate_response(self,
                          prompt: str,
                          function_data: dict[str, dict[str, Any]],
                          verbose: bool = False) -> str:
        """Generate a schema-constrained JSON function call for a prompt."""
        self.verbose = verbose
        if verbose:
            print(f"\nPrompt: {prompt}\nOutput: ", end="", flush=True)

        # Setup
        self.reset()
        system_prompt = build_system_prompt(function_data)
        context = self.model.format_context(system_prompt, prompt)
        prefix = '{"prompt": ' + json.dumps(prompt) + ', "name": "'
        self.add_context(context + prefix)
        self._emit(prefix)

        # Choose function to call
        options = [f'{name}"' for name in function_data.keys()]
        chosen_function = self.choose_option(options)[:-1]

        # Loop over the function parameters
        params = list(function_data[chosen_function]["parameters"].items())
        param_entries: list[str] = []
        close_prev = ""
        for i, (param_name, param_info) in enumerate(params):
            param_type = param_info["type"]
            stop_char = "}" if i == len(params) - 1 else ","

            if i == 0:
                chunk = ', "parameters": {' + json.dumps(param_name) + ": "
            else:
                chunk = close_prev + ", " + json.dumps(param_name) + ": "

            if param_type == "string":
                self.add_context(chunk + '"')
                self._emit(chunk + '"')
                val = self.generate_string()
                formatted_val = f'"{val}"'
                close_prev = '"'
            else:
                self.add_context(chunk)
                self._emit(chunk)
                close_prev = ""
                if param_type == "number":
                    formatted_val = self.generate_number(stop_char,
                                                         int_only=False)
                elif param_type == "integer":
                    formatted_val = self.generate_number(stop_char,
                                                         int_only=True)
                elif param_type == "boolean":
                    formatted_val = self.choose_option(["true", "false"])
                else:
                    raise ValueError(f"Unsupported param type: {param_type}")

            param_entries.append(
                f"{json.dumps(param_name)}: {formatted_val}"
            )

        if params:
            self._emit(close_prev + "}}")
        else:
            self._emit(', "parameters": {}}')
        if verbose:
            print()

        params_json = ", ".join(param_entries)
        output = (
            '{"prompt": ' + json.dumps(prompt)
            + ', "name": ' + json.dumps(chosen_function)
            + ', "parameters": {' + params_json + "}}"
        )

        return output
