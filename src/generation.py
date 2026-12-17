import json
from typing import Any
from torch import Tensor
from transformers import Cache
from .prompt import build_system_prompt
from .json_loader import get_function_data
from .llm_sdk.model import Small_Language_Model


class Simple_Decoder:
    def __init__(self, model: Small_Language_Model) -> None:
        self.model = model

        self.logits: Tensor | None = None
        self.kv_cache: Cache | None = None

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
            elif text == ',':
                self.comma_tokens.append(token_id)
            elif text == '}':
                self.brace_tokens.append(token_id)
            elif text == '"':
                self.quote_tokens.append(token_id)
            if text and (all(ord(c) >= 32 for c in text) and
                    ('"' not in text or text == '\\"')):
                self.string_tokens.append(token_id)
        self.all_string_tokens = self.string_tokens + self.quote_tokens

    def reset(self) -> None:
        self.kv_cache = None
        self.logits = None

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
            pos += 1
        chosen = candidates[0]
        remaining_tokens = option_tokens[chosen][pos:]
        if remaining_tokens:
            self.advance(remaining_tokens)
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
            if gen == stop_char:
                break
            # Advance model context
            self.advance([token_id])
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
            if gen == '"':
                diff = len(output) - len(output.rstrip("\\"))
                if diff % 2 == 0:
                    break
            # Advance model context
            self.advance([token_id])
            output += gen

        return output

    def generate_response(self,
                          prompt: str,
                          function_data: dict[str, dict[str, Any]],
                          verbose: bool = False) -> str:
        """Generate a schema-constrained JSON function call for a prompt."""
        if verbose:
            print(f"\nPrompt: {prompt}")

        # Setup
        self.reset()
        system_prompt = build_system_prompt(function_data)
        context = self.model.format_context(system_prompt, prompt)
        prefix = '{"prompt": ' + json.dumps(prompt) + ', "name": "'
        self.add_context(context + prefix)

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
                val = self.generate_string()
                formatted_val = f'"{val}"'
                close_prev = '"'
            else:
                self.add_context(chunk)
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

        params_json = ", ".join(param_entries)
        output = (
            '{"prompt": ' + json.dumps(prompt)
            + ', "name": ' + json.dumps(chosen_function)
            + ', "parameters": {' + params_json + "}}"
        )

        if verbose:
            print(f"Output: {output}")

        return output
