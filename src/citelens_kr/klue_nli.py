"""Load and verify the official KLUE-NLI train and validation partitions."""

from dataclasses import dataclass

from .config import LABELS
from .data import NLIExample
from .data_splits import validate_splits

KLUE_DATASET_ID = "klue/klue"
KLUE_DATASET_REVISION = "349481ec73fff722f88e0453ca05c77a447d967c"
KLUE_DATASET_LICENSE = "CC-BY-SA-4.0"


@dataclass(frozen=True, slots=True)
class KLUESplits:
    train: list[NLIExample]
    validation: list[NLIExample]
    dropped_train_ids: tuple[str, ...]


def load_klue_nli() -> KLUESplits:
    """Load the pinned data, keeping official validation membership intact."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    files = {
        name: hf_hub_download(
            KLUE_DATASET_ID,
            f"nli/{name}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=KLUE_DATASET_REVISION,
            token=False,
        )
        for name in ("train", "validation")
    }
    dataset = load_dataset("parquet", data_files=files)
    splits = {}
    for name in files:
        rows = dataset[name]
        if tuple(rows.features["label"].names) != LABELS:
            raise ValueError(f"Unexpected KLUE-NLI label mapping in {name}")
        splits[name] = [
            NLIExample.from_record(
                {**row, "id": row["guid"], "license": KLUE_DATASET_LICENSE}
            )
            for row in rows
        ]

    train, dropped_ids = _deduplicate_train(splits["train"])
    validation = splits["validation"]
    validate_splits({"train": train, "validation": validation})
    return KLUESplits(train, validation, dropped_ids)


def _deduplicate_train(examples: list[NLIExample]) -> tuple[list[NLIExample], tuple[str, ...]]:
    ids = set()
    pairs: dict[tuple[str, str], NLIExample] = {}
    dropped_ids = []
    for example in examples:
        if example.id in ids:
            raise ValueError(f"Duplicate example ID: {example.id}")
        ids.add(example.id)

        pair = (example.premise, example.hypothesis)
        previous = pairs.get(pair)
        if previous is None:
            pairs[pair] = example
            continue
        if previous.label != example.label:
            raise ValueError(f"Conflicting labels: {previous.id} and {example.id}")
        dropped_ids.append(example.id)

    return list(pairs.values()), tuple(dropped_ids)
