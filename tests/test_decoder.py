from typing import Any, cast

import torch
from transformers import Cache, DynamicCache

from simple_decoder.generation import (
    Simple_Decoder,
    _is_valid_json_string_chunk,
)
from simple_decoder.json_loader import FunctionCallResult
from simple_decoder.llm_sdk.model import Small_Language_Model


class MockModel:
    """Lightweight stub model for testing Simple_Decoder without weights."""

    def __init__(self, vocab_list: list[str]) -> None:
        self._id_to_text = {i: text for i, text in enumerate(vocab_list)}
        self._text_to_id = {text: i for i, text in enumerate(vocab_list)}
        self.vocab_size = len(vocab_list)
        self.forward_calls = 0
        self.scripted_logits: list[dict[str, float]] = []

    def get_decoded_vocab(self) -> dict[int, str]:
        return dict(self._id_to_text)

    def format_context(self, system_prompt: str, user_prompt: str) -> str:
        return f"[SYS]{system_prompt}[USR]{user_prompt}[AST]"

    def encode(self, text: str) -> torch.Tensor:
        ids: list[int] = []
        i = 0
        # Greedy longest-match over mock vocab, falling back to token 0
        while i < len(text):
            matched = False
            for length in range(min(8, len(text) - i), 0, -1):
                chunk = text[i:i + length]
                if chunk in self._text_to_id:
                    ids.append(self._text_to_id[chunk])
                    i += length
                    matched = True
                    break
            if not matched:
                ids.append(0)
                i += 1
        return torch.tensor([ids], dtype=torch.long)

    def decode(self, ids: torch.Tensor | list[int]) -> str:
        token_ids: list[int] = (
            ids.flatten().tolist() if isinstance(ids, torch.Tensor) else ids
        )
        return "".join(self._id_to_text[i] for i in token_ids)

    def get_logits(
        self,
        input_ids: list[int],
        past_key_values: Cache | None,
    ) -> tuple[torch.Tensor, Cache]:
        self.forward_calls += 1
        logits = torch.zeros(self.vocab_size, dtype=torch.float32)
        if self.scripted_logits:
            prefs = self.scripted_logits.pop(0)
            for token_text, score in prefs.items():
                logits[self._text_to_id[token_text]] = score
        cache = past_key_values if past_key_values is not None else (
            DynamicCache()
        )
        return logits, cache


BASE_VOCAB = [
    " ", "0", "1", "2", "3", "4", "5", "-", ".", ",", "}", '"',
    '",', ')"', ')",', "\n", "\\", "\\d", "\\\\", '\\"',
    "fn_", "add", "_num", "greet", "hello", "true", "false", "(", "d+",
]


def _make_decoder() -> tuple[Simple_Decoder, MockModel]:
    mock = MockModel(BASE_VOCAB)
    decoder = Simple_Decoder(cast(Small_Language_Model, mock))
    return decoder, mock


def test_is_valid_json_string_chunk() -> None:
    assert _is_valid_json_string_chunk("hello")
    assert _is_valid_json_string_chunk('\\"')
    assert _is_valid_json_string_chunk("\\\\d")
    assert not _is_valid_json_string_chunk("a\nb")
    assert not _is_valid_json_string_chunk('a"b')
    assert not _is_valid_json_string_chunk("\\d")
    assert not _is_valid_json_string_chunk("\\")


def test_choose_option_fast_forwards() -> None:
    decoder, mock = _make_decoder()
    # Initial prefill prefers "fn_", then "add" over "greet"
    mock.scripted_logits = [
        {"fn_": 5.0},
        {"add": 10.0, "greet": 1.0},
    ]
    decoder.add_context("start")
    calls_before = mock.forward_calls

    chosen = decoder.choose_option(['fn_add_num"', 'fn_greet"'])

    assert chosen == 'fn_add_num"'
    # 1 pass for "fn_", 1 pass for "add", 1 fast-forward pass for '_num"'
    assert mock.forward_calls - calls_before == 3


def test_generate_number_int_and_float() -> None:
    decoder, mock = _make_decoder()
    # Integer mode: even if "." scores highest, it must be masked out
    mock.scripted_logits = [
        {"4": 5.0},
        {".": 99.0, "2": 5.0},
        {",": 5.0},
    ]
    decoder.add_context("start")
    assert decoder.generate_number(",", int_only=True) == "42"

    # Float mode: allows one ".", blocks a second ".", stops on "}"
    decoder.reset()
    mock.scripted_logits = [
        {"-": 5.0},
        {"3": 5.0},
        {".": 5.0},
        {"1": 5.0},
        {".": 99.0, "4": 5.0},
        {"}": 5.0},
    ]
    decoder.add_context("start")
    assert decoder.generate_number("}", int_only=False) == "-3.14"


def test_generate_string_masks_invalid_escapes_and_handles_bpe_close() -> None:
    decoder, mock = _make_decoder()
    # Raw "\n" and invalid "\d" score highest, but must be masked out;
    # merged BPE closing token ')",' should append ")" and stop cleanly.
    mock.scripted_logits = [
        {"\n": 99.0, "(": 5.0},
        {"\\d": 99.0, "\\\\": 5.0},
        {"d+": 5.0},
        {')",': 5.0},
    ]
    decoder.add_context("start")
    result = decoder.generate_string()
    assert result == "(\\\\d+)"


def test_generate_response_end_to_end() -> None:
    decoder, mock = _make_decoder()
    function_data: dict[str, dict[str, Any]] = {
        "fn_add_num": {
            "description": "Add a number and label.",
            "parameters": {
                "a": {"type": "integer"},
                "label": {"type": "string"},
                "flag": {"type": "boolean"},
            },
            "output": {"type": "string"},
        },
        "fn_greet": {
            "description": "Greet someone.",
            "parameters": {"name": {"type": "string"}},
            "output": {"type": "string"},
        },
    }
    mock.scripted_logits = [
        {"fn_": 5.0},               # initial prefill -> fn_
        {"add": 10.0},              # fn_ -> add
        {},                         # after add
        {},                         # fast-forward '_num"'
        {"5": 5.0},                 # param "a" chunk -> 5
        {",": 5.0},                 # after "5" -> stop ","
        {"hello": 5.0},             # param "label" chunk -> hello
        {'",': 5.0},                # after "hello" -> close quote
        {"true": 10.0},             # param "flag" chunk -> true
    ]

    raw = decoder.generate_response("test prompt", function_data)
    parsed = FunctionCallResult.model_validate_json(raw)
    assert parsed.prompt == "test prompt"
    assert parsed.name == "fn_add_num"
    assert parsed.parameters == {"a": 5, "label": "hello", "flag": True}
