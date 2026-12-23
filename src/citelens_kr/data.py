"""Read labeled NLI records and collate them for the classifier."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from unicodedata import normalize

import torch
from transformers import BatchEncoding, PreTrainedTokenizerBase

from .config import ID2LABEL, LABEL2ID, MAX_INPUT_TOKENS
from .tokenization import encode_pairs, pair_token_lengths


def normalize_label(value: object) -> int:
    """Convert a canonical label name or ID to the model's class ID."""
    if type(value) is int and value in ID2LABEL:
        return value
    if isinstance(value, str):
        label = value.strip().casefold()
        if label in LABEL2ID:
            return LABEL2ID[label]
    raise ValueError("label must be entailment, neutral, contradiction, or an integer ID 0–2")


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return normalize("NFC", " ".join(value.split()))


@dataclass(frozen=True, slots=True)
class NLIExample:
    id: str
    premise: str
    hypothesis: str
    label: int
    source: str
    license: str
    document_id: str | None = None

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> "NLIExample":
        document_id = record.get("document_id")
        return cls(
            id=_text(record.get("id"), "id"),
            premise=_text(record.get("premise"), "premise"),
            hypothesis=_text(record.get("hypothesis"), "hypothesis"),
            label=normalize_label(record.get("label")),
            source=_text(record.get("source"), "source"),
            license=_text(record.get("license"), "license"),
            document_id=_text(document_id, "document_id") if document_id is not None else None,
        )


def load_reviewed_jsonl(path: str | Path) -> list[NLIExample]:
    """Read a locally reviewed corpus, reporting invalid rows by line number."""
    path = Path(path)
    examples = []
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("expected a JSON object")
                examples.append(NLIExample.from_record(record))
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not examples:
        raise ValueError(f"{path}: expected at least one NLI example")
    return examples


def find_overlong_examples(
    examples: Sequence[NLIExample],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, int]:
    """Report the IDs and token counts of rows outside the model input limit."""
    overlong = {}
    for start in range(0, len(examples), 256):
        batch = examples[start : start + 256]
        lengths = pair_token_lengths(
            tokenizer,
            [example.premise for example in batch],
            [example.hypothesis for example in batch],
        )
        for example, length in zip(batch, lengths, strict=True):
            if length > MAX_INPUT_TOKENS:
                overlong[example.id] = length
    return overlong


@dataclass(frozen=True)
class NLICollator:
    tokenizer: PreTrainedTokenizerBase

    def __call__(self, examples: Sequence[NLIExample]) -> BatchEncoding:
        inputs = encode_pairs(
            self.tokenizer,
            [example.premise for example in examples],
            [example.hypothesis for example in examples],
        )
        inputs["labels"] = torch.tensor([example.label for example in examples], dtype=torch.long)
        return inputs
