"""Construct the pretrained encoder with a new NLI classification head."""

from transformers import AutoModelForSequenceClassification, PreTrainedModel

from .config import ID2LABEL, LABEL2ID, LABELS, MODEL_ID, MODEL_REVISION


def load_model() -> PreTrainedModel:
    """Load a trainable RoBERTa classifier with the V1 label mapping."""
    model, loading_info = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        use_safetensors=True,
        num_labels=len(LABELS),
        id2label=ID2LABEL.copy(),
        label2id=LABEL2ID.copy(),
        problem_type="single_label_classification",
        output_loading_info=True,
    )

    missing_encoder_keys = [
        key for key in loading_info["missing_keys"] if key.startswith("roberta.")
    ]
    if missing_encoder_keys:
        raise RuntimeError(
            f"The checkpoint is missing RoBERTa weights: {', '.join(missing_encoder_keys)}"
        )

    return model
