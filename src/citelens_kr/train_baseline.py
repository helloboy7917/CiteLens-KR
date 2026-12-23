"""Train the KLUE-NLI baseline or run a small CPU smoke test."""

import argparse
import json
from math import isfinite
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import ID2LABEL, MAX_INPUT_TOKENS, MODEL_ID, MODEL_REVISION
from .data import NLICollator, find_overlong_examples
from .klue_nli import KLUE_DATASET_ID, KLUE_DATASET_REVISION, load_klue_nli
from .modeling import load_model
from .tokenization import load_tokenizer
from .training import evaluate, train_epoch


def _save_checkpoint(model, tokenizer, output_dir: Path, epoch: int) -> Path:
    checkpoint = output_dir / f"checkpoint-epoch-{epoch}"
    with TemporaryDirectory(dir=output_dir, prefix=".checkpoint-") as pending:
        model.save_pretrained(pending, safe_serialization=True)
        tokenizer.save_pretrained(pending)
        Path(pending).rename(checkpoint)
    return checkpoint


def _fit(model, tokenizer, train, validation, output_dir, device, epochs, learning_rate):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, foreach=False)
    best_score = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        train_result = train_epoch(model, train, optimizer, device)
        validation_result = evaluate(model, validation, device)
        history.append({"epoch": epoch, "train": train_result, "validation": validation_result})
        if validation_result["macro_f1"] > best_score:
            best_score = validation_result["macro_f1"]
            best_checkpoint = _save_checkpoint(model, tokenizer, output_dir, epoch)
    return best_checkpoint, history


@torch.no_grad()
def _reload_logits(checkpoint, examples, expected_inputs):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    inputs = NLICollator(tokenizer)(examples)
    for key, value in expected_inputs.items():
        torch.testing.assert_close(inputs[key], value)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True
    ).eval()
    if model.config.id2label != ID2LABEL:
        raise RuntimeError("The reloaded checkpoint does not have the V1 label mapping")
    return model(**inputs).logits


def run_baseline(
    output_dir: Path,
    *,
    smoke: bool = True,
    device_name: str | None = None,
    epochs: int = 1,
    batch_size: int | None = None,
    learning_rate: float = 2e-5,
    seed: int = 42,
) -> dict:
    """Train with real optimizer updates and record validation and checkpoint results."""
    device = torch.device(device_name or ("cpu" if smoke else "cuda"))
    if smoke and (device.type != "cpu" or epochs != 1):
        raise ValueError("The smoke test runs on CPU for one epoch")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to PyTorch")
    if batch_size is None:
        batch_size = 2 if smoke else 8
    if epochs < 1 or batch_size < 1 or not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs, batch size, and learning rate must be positive")

    torch.manual_seed(seed)
    data = load_klue_nli()
    train_examples, validation_examples = data.train, data.validation
    if smoke:
        sampler = Random(seed)
        train_examples = sampler.sample(train_examples, k=2)
        validation_examples = sampler.sample(validation_examples, k=6)

    tokenizer = load_tokenizer()
    overlong = find_overlong_examples(train_examples + validation_examples, tokenizer)
    if overlong:
        raise ValueError(f"Examples exceed {MAX_INPUT_TOKENS} tokens: {overlong}")

    collate = NLICollator(tokenizer)
    train = DataLoader(
        train_examples,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate,
    )
    validation = DataLoader(validation_examples, batch_size=batch_size, collate_fn=collate)

    output_dir.mkdir(parents=True, exist_ok=False)
    model = load_model().to(device)
    if smoke:
        tracked = {
            "encoder": model.roberta.encoder.layer[0].attention.self.query.weight,
            "classifier": model.classifier.out_proj.weight,
        }
        before = {name: weight.detach().clone() for name, weight in tracked.items()}

    checkpoint, history = _fit(
        model, tokenizer, train, validation, output_dir, device, epochs, learning_rate
    )
    report = {
        "mode": "smoke" if smoke else "full",
        "device": str(device),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "dataset": {"id": KLUE_DATASET_ID, "revision": KLUE_DATASET_REVISION},
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "history": history,
        "best_checkpoint": checkpoint.name,
    }

    if smoke:
        changed = {
            name: not torch.equal(weight.detach(), before[name]) for name, weight in tracked.items()
        }
        if not all(changed.values()):
            raise RuntimeError(f"Expected optimizer updates in the encoder and classifier: {changed}")

        probe = validation_examples[:1]
        inputs = collate(probe)
        with torch.no_grad():
            expected = model.eval()(**inputs).logits
        del model, tracked, before
        actual = _reload_logits(checkpoint, probe, inputs)
        torch.testing.assert_close(actual, expected)
        report["smoke_checks"] = {"weights_changed": changed, "checkpoint_logits_match": True}

    report_path = output_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        report = run_baseline(
            args.output_dir,
            smoke=args.mode == "smoke",
            device_name=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
