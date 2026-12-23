"""Encode premise and hypothesis pairs for the KLUE RoBERTa encoder."""

from collections.abc import Sequence

from transformers import AutoTokenizer, BatchEncoding, PreTrainedTokenizerBase

from .config import MAX_INPUT_TOKENS, MODEL_ID, MODEL_REVISION


def load_tokenizer() -> PreTrainedTokenizerBase:
    """Load the tokenizer paired with the pinned encoder checkpoint."""
    return AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)


def _tokenize_pairs(
    tokenizer: PreTrainedTokenizerBase,
    premises: Sequence[str],
    hypotheses: Sequence[str],
) -> BatchEncoding:
    if isinstance(premises, str) or isinstance(hypotheses, str):
        raise ValueError("premises and hypotheses must be batches of strings")
    if not premises or len(premises) != len(hypotheses):
        raise ValueError("premises and hypotheses must have the same nonzero batch size")

    return tokenizer(
        list(premises),
        text_pair=list(hypotheses),
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_attention_mask=True,
        return_token_type_ids=False,
        verbose=False,
    )


def pair_token_lengths(
    tokenizer: PreTrainedTokenizerBase,
    premises: Sequence[str],
    hypotheses: Sequence[str],
) -> list[int]:
    """Count unpadded pair tokens, including the model's special tokens."""
    encoded = _tokenize_pairs(tokenizer, premises, hypotheses)
    return [len(input_ids) for input_ids in encoded["input_ids"]]


def encode_pairs(
    tokenizer: PreTrainedTokenizerBase,
    premises: Sequence[str],
    hypotheses: Sequence[str],
) -> BatchEncoding:
    """Encode and right-pad a batch without truncating either sentence."""
    encoded = _tokenize_pairs(tokenizer, premises, hypotheses)
    for index, input_ids in enumerate(encoded["input_ids"]):
        if len(input_ids) > MAX_INPUT_TOKENS:
            raise ValueError(
                f"Sentence pair at batch index {index} has {len(input_ids)} tokens. "
                f"The maximum is {MAX_INPUT_TOKENS}, including special tokens."
            )

    return tokenizer.pad(
        encoded,
        padding="longest",
        padding_side="right",
        return_tensors="pt",
        verbose=False,
    )
