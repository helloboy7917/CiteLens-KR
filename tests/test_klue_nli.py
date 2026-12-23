import sys
from types import SimpleNamespace

import pytest

from citelens_kr.config import LABELS
from citelens_kr.klue_nli import KLUE_DATASET_ID, KLUE_DATASET_REVISION, load_klue_nli


class Rows(list):
    def __init__(self, rows, labels=LABELS):
        super().__init__(rows)
        self.features = {"label": SimpleNamespace(names=labels)}


def row(guid, premise, *, label=0):
    return {"guid": guid, "premise": premise, "hypothesis": "주장", "label": label, "source": "KLUE"}


def mock_dataset(monkeypatch, dataset):
    def download(dataset_id, filename, *, repo_type, revision, token):
        assert (dataset_id, repo_type, revision) == (
            KLUE_DATASET_ID, "dataset", KLUE_DATASET_REVISION,
        )
        assert token is False
        return filename

    def load_dataset(kind, *, data_files):
        assert kind == "parquet"
        assert data_files == {
            "train": "nli/train-00000-of-00001.parquet",
            "validation": "nli/validation-00000-of-00001.parquet",
        }
        return dataset

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))


def test_klue_deduplicates_train_and_preserves_validation(monkeypatch):
    mock_dataset(
        monkeypatch,
        {
            "train": Rows([row("train-1", "근거  하나"), row("train-2", "근거 하나")]),
            "validation": Rows([row("val-1", "검증 근거", label=2)]),
        },
    )

    data = load_klue_nli()

    assert [example.id for example in data.train] == ["train-1"]
    assert [(example.id, example.label) for example in data.validation] == [("val-1", 2)]
    assert data.dropped_train_ids == ("train-2",)


def test_klue_rejects_unexpected_label_order(monkeypatch):
    mock_dataset(
        monkeypatch,
        {"train": Rows([row("train-1", "근거")], labels=tuple(reversed(LABELS)))},
    )

    with pytest.raises(ValueError, match="Unexpected KLUE-NLI label mapping"):
        load_klue_nli()


def test_klue_rejects_conflicting_train_labels(monkeypatch):
    mock_dataset(
        monkeypatch,
        {
            "train": Rows([row("train-1", "근거"), row("train-2", "근거", label=2)]),
            "validation": Rows([row("val-1", "검증 근거")]),
        },
    )

    with pytest.raises(ValueError, match="Conflicting labels: train-1 and train-2"):
        load_klue_nli()
