"""Validate partitions and split a corpus without sharing premises or documents."""

from collections.abc import Mapping, Sequence
from random import Random

from .data import NLIExample


def validate_splits(splits: Mapping[str, Sequence[NLIExample]]) -> None:
    """Reject duplicate IDs or pairs and any premise or document shared by splits."""
    ids = set()
    pairs: dict[tuple[str, str], NLIExample] = {}
    group_splits: dict[tuple[str, str], str] = {}
    for split, examples in splits.items():
        for example in examples:
            if example.id in ids:
                raise ValueError(f"Duplicate example ID: {example.id}")
            ids.add(example.id)

            pair = (example.premise, example.hypothesis)
            previous = pairs.get(pair)
            if previous is not None:
                issue = "Conflicting labels" if previous.label != example.label else "Duplicate pair"
                raise ValueError(f"{issue}: {previous.id} and {example.id}")
            pairs[pair] = example

            for group in _group_keys(example):
                previous_split = group_splits.setdefault(group, split)
                if previous_split != split:
                    raise ValueError(f"Shared {group[0]} across {previous_split} and {split}: {example.id}")


def _group_keys(example: NLIExample) -> list[tuple[str, str]]:
    keys = [("premise", example.premise)]
    if example.document_id is not None:
        keys.append(("document", example.document_id))
    return keys


def _root(parents: list[int], index: int) -> int:
    while index != parents[index]:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


def split_by_group(
    examples: Sequence[NLIExample], *, seed: int = 42
) -> dict[str, list[NLIExample]]:
    """Split the same corpus reproducibly, reserving roughly 10% of groups per holdout."""
    validate_splits({"input": examples})
    ordered = sorted(examples, key=lambda example: example.id)
    parents = list(range(len(ordered)))
    first_seen: dict[tuple[str, str], int] = {}
    for index, example in enumerate(ordered):
        for key in _group_keys(example):
            first_index = first_seen.setdefault(key, index)
            parents[_root(parents, index)] = _root(parents, first_index)

    groups: dict[int, list[NLIExample]] = {}
    for index, example in enumerate(ordered):
        groups.setdefault(_root(parents, index), []).append(example)
    if len(groups) < 3:
        raise ValueError("At least three independent groups are required for train, validation, and test")

    shuffled = list(groups.values())
    Random(seed).shuffle(shuffled)
    holdout = max(1, len(shuffled) // 10)
    return {
        "train": [example for group in shuffled[2 * holdout :] for example in group],
        "validation": [example for group in shuffled[:holdout] for example in group],
        "test": [example for group in shuffled[holdout : 2 * holdout] for example in group],
    }
