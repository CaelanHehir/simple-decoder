import json
from math import inf
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field
from .llm_sdk.small_llm import Small_LLM_Model


class Stage(Enum):
    """ Generation stage definitions """
    TEMPLATE = 1
    NAME_VALUE = 2
    PARAMETERS_KEY = 3
    PARAMETERS_VALUE = 4
    DONE = 5


class Gen_State(BaseModel):
    """ This class is used to track the current state during generation """
    stage: Stage = Stage.TEMPLATE
    context_ids: list[int]
    tokenized_functions: list[list[int]] = Field(default_factory=list)
    template_ids: list[int] = Field(default_factory=list)
    index: int = 0
    template_pos: int = 0
    name_pos: int = 0
    function_candidate_indexes: list[int] = Field(default_factory=list)
    param_key_pos: int = 0
    param_key_tokens: list[int] = Field(default_factory=list)
    param_value_pos: int = 0
    depth: int = 1
    in_string: bool = False
    escape: bool = False


def get_forced_tokens(state: Gen_State) -> set[int]:
    """ Attempts to limit possible tokens """
    forced_tokens = set()
    if state.stage == Stage.TEMPLATE:
        next_template_id = state.template_ids[state.template_pos]
        return {next_template_id}
    elif state.stage == Stage.NAME_VALUE:
        for index in state.function_candidate_indexes:
            seq = state.tokenized_functions[index]
            if state.name_pos < len(seq):
                forced_tokens.add(seq[state.name_pos])
    elif state.stage == Stage.PARAMETERS_KEY:
        next_param_key_id = state.param_key_tokens[state.param_key_pos]
        forced_tokens.add(next_param_key_id)
    elif state.stage == Stage.PARAMETERS_VALUE:
        pass
    return forced_tokens


def generate_token(model: Small_LLM_Model, state: Gen_State,
                   generated_ids: list[int]) -> int:
    """ Generates the next token """
    full_ids = state.context_ids + generated_ids
    logits = model.get_logits_from_input_ids(full_ids)

    forced_tokens = get_forced_tokens(state)
    if forced_tokens:
        logits = [weight if token in forced_tokens else -inf
                  for token, weight in enumerate(logits)]

    next_id = max(range(len(logits)), key=lambda i: logits[i])
    return next_id


def get_name_candidates(state: Gen_State, new_token: int) -> list[int]:
    """ Returns a list of valid name tokens """
    candidates = []
    for index in state.function_candidate_indexes:
        seq = state.tokenized_functions[index]
        if (state.name_pos < len(seq) and
                seq[state.name_pos] == new_token):
            candidates.append(index)
    return candidates


def get_stage(state: Gen_State) -> Stage:
    """ Determines generation stage """
    if state.template_pos < len(state.template_ids):
        return Stage.TEMPLATE
    elif any(len(state.tokenized_functions[i]) > state.name_pos
             for i in state.function_candidate_indexes):
        return Stage.NAME_VALUE
    elif state.param_key_pos < len(state.param_key_tokens):
        return Stage.PARAMETERS_KEY
    elif not (state.param_value_pos > 0 and state.depth == 0):
        return Stage.PARAMETERS_VALUE
    else:
        return Stage.DONE


def generation_loop(model: Small_LLM_Model, state: Gen_State,
                    verbose: bool) -> list[int]:
    """ Generates a response one token at a time until reaching DONE stage """
    generated_ids: list[int] = []

    if verbose:
        print("Model output: ", end="", flush=True)

    cap = 500
    while state.stage != Stage.DONE and len(generated_ids) < cap:
        new_token = generate_token(model, state, generated_ids)
        if verbose:
            print(model.decode([new_token]), end="", flush=True)
        generated_ids.append(new_token)

        state.index += 1
        if state.stage == Stage.TEMPLATE:
            state.template_pos += 1
        elif state.stage == Stage.NAME_VALUE:
            candidates = get_name_candidates(state, new_token)
            state.function_candidate_indexes = candidates
            state.name_pos += 1
        elif state.stage == Stage.PARAMETERS_KEY:
            state.param_key_pos += 1
        elif state.stage == Stage.PARAMETERS_VALUE:
            generated = model.decode([new_token])
            for char in generated:
                if state.escape:
                    state.escape = False
                elif char == '\\' and state.in_string:
                    state.escape = True
                elif char == '"':
                    state.in_string = not state.in_string
                elif not state.in_string:
                    if char == '{':
                        state.depth += 1
                    elif char == '}':
                        state.depth -= 1
                        if state.depth == 0:
                            break
            state.param_value_pos += 1
        state.stage = get_stage(state)

    if verbose:
        print()

    return generated_ids


def generate_response(model: Small_LLM_Model,
                      prompt: str,
                      function_data: dict[str, dict[str, Any]],
                      verbose: bool) -> str:
    """ Generates a response to a given prompt """
    if verbose:
        print(f"\nGenerating answer to prompt: {prompt}")

    functions = list(function_data.keys())
    function_tokens = [model.encode(json.dumps(f))[0].tolist()
                       for f in functions]
    candidates = list(range(len(function_tokens)))

    info = ("You are a strict function-calling router. Return exactly one "
            "JSON object with keys prompt, name, and parameters. "
            f"Available functions and schemas: {function_data}. "
            "Rules: prompt must be copied exactly from user input. name must "
            "be exactly one available function name. parameters must contain "
            "only keys defined by the chosen function schema, include all "
            "required keys, and never include extra keys. Preserve literal "
            "text exactly when extracting strings: do not paraphrase, trim, "
            "or simplify template text, SQL queries, file paths, encodings, "
            "quotes, braces, or backslashes. Enforce strict JSON types: "
            "number as JSON number, integer as whole-number JSON number, "
            "boolean as true/false, string as JSON string. Do not output "
            "markdown or explanation text, only the JSON object.")

    context = info + f" Prompt: {prompt} " + "Answer: "
    template = '{"prompt": ' + json.dumps(prompt) + ', "name": '

    context_tokens = model.encode(context)[0].tolist()
    template_tokens = model.encode(template)[0].tolist()
    param_template = model.encode(', "parameters": ')[0].tolist()

    state = Gen_State(context_ids=context_tokens,
                      tokenized_functions=function_tokens,
                      template_ids=template_tokens,
                      function_candidate_indexes=candidates,
                      param_key_tokens=param_template)

    generated_ids: list[int] = generation_loop(model, state, verbose)

    output = model.decode(generated_ids)

    return output
