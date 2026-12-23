import pytest

from citelens_kr.data import NLIExample
from citelens_kr.data_splits import split_by_group, validate_splits


def example(id, premise, hypothesis="주장", *, document_id=None, label=0):
    return NLIExample(id, premise, hypothesis, label, "합성 출처", "CC0-1.0", document_id)


def test_split_is_reproducible_and_keeps_linked_documents_together():
    linked = [
        example("1", "같은 근거", "첫 주장", document_id="doc-a"),
        example("2", "같은 근거", "둘째 주장", document_id="doc-b"),
        example("3", "다른 문장", document_id="doc-b"),
    ]
    rows = linked + [example(str(index), f"근거 {index}") for index in range(4, 14)]

    splits = split_by_group(rows)

    assert splits == split_by_group(list(reversed(rows)))
    assert set(splits) == {"train", "validation", "test"}
    assert all(splits.values())
    assignments = {row.id: split for split, records in splits.items() for row in records}
    assert len(assignments) == len(rows)
    assert len({assignments[row.id] for row in linked}) == 1
    validate_splits(splits)


def test_split_requires_three_independent_groups():
    rows = [example("1", "근거", "첫 주장"), example("2", "근거", "둘째 주장")]
    with pytest.raises(ValueError, match="three independent groups"):
        split_by_group(rows)


@pytest.mark.parametrize(
    ("other", "error"),
    [
        (example("1", "다른 근거"), "Duplicate example ID"),
        (example("2", "근거"), "Duplicate pair"),
        (example("2", "근거", label=2), "Conflicting labels"),
        (example("2", "근거", "다른 주장"), "Shared premise"),
        (example("2", "다른 근거", document_id="doc-1"), "Shared document"),
    ],
)
def test_validation_rejects_duplicate_conflicting_or_leaking_examples(other, error):
    with pytest.raises(ValueError, match=error):
        validate_splits({"train": [example("1", "근거", document_id="doc-1")], "test": [other]})
