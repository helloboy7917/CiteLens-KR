import json

import pytest
import torch

from citelens_kr.data import (
    NLICollator,
    NLIExample,
    find_overlong_examples,
    load_reviewed_jsonl,
    normalize_label,
)


def record(**fields):
    return {
        "id": "item-1",
        "premise": " 근거  근거 ",
        "hypothesis": "주장",
        "label": " Entailment ",
        "source": "검수용 합성 출처",
        "license": "CC0-1.0",
        **fields,
    }


@pytest.mark.parametrize(("label", "expected"), [("Neutral", 1), ("contradiction", 2), (0, 0)])
def test_normalize_label(label, expected):
    assert normalize_label(label) == expected


@pytest.mark.parametrize("label", [True, 3, "unknown", "1"])
def test_reject_invalid_labels(label):
    with pytest.raises(ValueError, match="label must be"):
        normalize_label(label)


def test_read_reviewed_jsonl_normalizes_text_and_keeps_provenance(tmp_path):
    path = tmp_path / "reviewed.jsonl"
    path.write_text(json.dumps(record(document_id="doc-1"), ensure_ascii=False), encoding="utf-8")

    [example] = load_reviewed_jsonl(path)

    assert example.premise == "근거 근거"
    assert example.label == 0
    assert example.source == "검수용 합성 출처"
    assert example.license == "CC0-1.0"
    assert example.document_id == "doc-1"


@pytest.mark.parametrize(
    ("row", "error"), [("[]", "expected a JSON object"), (json.dumps(record(license=" ")), "license")]
)
def test_read_reviewed_jsonl_identifies_invalid_line(tmp_path, row, error):
    path = tmp_path / "reviewed.jsonl"
    path.write_text("\n" + row, encoding="utf-8")

    with pytest.raises(ValueError, match=rf"reviewed\.jsonl:2:.*{error}"):
        load_reviewed_jsonl(path)


def test_collator_returns_model_inputs_and_integer_labels(tokenizer):
    examples = [NLIExample.from_record(record()), NLIExample.from_record(record(label="neutral"))]
    batch = NLICollator(tokenizer)(examples)

    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert batch.input_ids.shape == batch.attention_mask.shape == (2, 6)
    assert batch.labels.dtype == torch.long
    assert batch.labels.tolist() == [0, 1]


def test_length_audit_counts_special_tokens_without_truncating(tokenizer):
    at_limit = NLIExample.from_record(record(id="256", premise="근거 " * 252))
    over_limit = NLIExample.from_record(record(id="257", premise="근거 " * 253))

    assert find_overlong_examples([at_limit, over_limit], tokenizer) == {"257": 257}
    with pytest.raises(ValueError, match="257 tokens"):
        NLICollator(tokenizer)([over_limit])
