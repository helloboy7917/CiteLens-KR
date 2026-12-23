import json

import pytest
import torch
from transformers import RobertaConfig, RobertaForSequenceClassification

from citelens_kr import train_baseline
from citelens_kr.config import ID2LABEL, LABEL2ID
from citelens_kr.data import NLIExample
from citelens_kr.klue_nli import KLUESplits
from citelens_kr.training import classification_scores


def test_classification_scores_use_all_three_classes():
    confusion = torch.tensor([[1, 1, 0], [0, 2, 0], [0, 1, 0]])
    assert classification_scores(confusion) == pytest.approx(
        {"accuracy": 3 / 5, "macro_f1": 4 / 9}
    )


def test_smoke_updates_weights_and_reloads_checkpoint(tokenizer, tmp_path, monkeypatch):
    def examples(split, size):
        return [
            NLIExample(f"{split}-{index}", "근거", "주장", index % 3, "test", "CC0-1.0")
            for index in range(size)
        ]

    config = RobertaConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
        type_vocab_size=1,
        pad_token_id=tokenizer.pad_token_id,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        problem_type="single_label_classification",
    )
    monkeypatch.setattr(
        train_baseline, "load_klue_nli", lambda: KLUESplits(examples("train", 4), examples("val", 8), ())
    )
    monkeypatch.setattr(train_baseline, "load_tokenizer", lambda: tokenizer)
    monkeypatch.setattr(
        train_baseline, "load_model", lambda: RobertaForSequenceClassification(config)
    )

    output_dir = tmp_path / "smoke"
    report = train_baseline.run_baseline(output_dir)

    assert report["mode"] == "smoke"
    assert (report["train_examples"], report["validation_examples"]) == (2, 6)
    assert report["history"][0]["train"]["optimizer_steps"] == 1
    assert report["smoke_checks"] == {
        "weights_changed": {"encoder": True, "classifier": True},
        "checkpoint_logits_match": True,
    }
    assert (output_dir / report["best_checkpoint"] / "model.safetensors").is_file()
    assert json.loads((output_dir / "training_report.json").read_text(encoding="utf-8")) == report
