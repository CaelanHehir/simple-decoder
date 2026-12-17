import json
from pathlib import Path

from simple_decoder.json_loader import (
    get_function_data,
    get_prompts,
    write_to_output_file,
)


def test_get_function_data_preserves_description(tmp_path: Path) -> None:
    path = tmp_path / "defs.json"
    path.write_text(
        json.dumps([
            {
                "name": "fn_add",
                "description": "Add two numbers.",
                "parameters": {"a": {"type": "number"}},
                "returns": {"type": "number"},
            }
        ]),
        encoding="utf-8",
    )

    data = get_function_data(str(path))
    assert "fn_add" in data
    assert data["fn_add"]["description"] == "Add two numbers."
    assert data["fn_add"]["parameters"] == {"a": {"type": "number"}}
    assert data["fn_add"]["output"] == {"type": "number"}


def test_get_function_data_invalid_schema(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps([{"name": "missing_fields"}]), encoding="utf-8"
    )

    assert get_function_data(str(path)) == {}


def test_get_prompts_valid_and_missing(tmp_path: Path) -> None:
    path = tmp_path / "prompts.json"
    path.write_text(
        json.dumps([{"prompt": "Hello"}, {"prompt": "World"}]),
        encoding="utf-8",
    )

    assert get_prompts(str(path)) == ["Hello", "World"]
    assert get_prompts(str(tmp_path / "nope.json")) == []


def test_write_to_output_file_valid_and_errors(tmp_path: Path) -> None:
    out_path = tmp_path / "out" / "calls.json"
    valid_json = json.dumps({
        "prompt": "Hi",
        "name": "fn_greet",
        "parameters": {"name": "Shrek"},
    })

    ok, msg = write_to_output_file(str(out_path), [valid_json], 1.234)
    assert ok
    assert "1.23s" in msg
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["metadata"] == {"total_time_s": 1.234, "num_prompts": 1}
    assert len(saved["results"]) == 1
    assert "errors" not in saved

    ok_bad, msg_bad = write_to_output_file(
        str(out_path), [valid_json, "{not valid json"], 0.5
    )
    assert not ok_bad
    assert "1 output(s)" in msg_bad
    saved_bad = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(saved_bad["results"]) == 1
    assert saved_bad["errors"] == ["{not valid json"]
