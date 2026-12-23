import pytest
import torch

from citelens_kr.config import MAX_INPUT_TOKENS
from citelens_kr.tokenization import encode_pairs


def test_encode_pairs_preserves_order_and_right_pads(tokenizer):
    tokenizer.padding_side = "left"
    inputs = encode_pairs(tokenizer, ["근거", "근거 근거"], ["주장", "주장"])

    assert set(inputs) == {"input_ids", "attention_mask"}
    assert inputs.input_ids.dtype == torch.long
    assert inputs.attention_mask.dtype == torch.long
    assert inputs.input_ids.shape == inputs.attention_mask.shape == (2, 6)
    assert tokenizer.convert_ids_to_tokens(inputs.input_ids[0].tolist()) == [
        "[CLS]", "근거", "[SEP]", "주장", "[SEP]", "[PAD]",
    ]
    assert inputs.attention_mask.tolist() == [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]]


@pytest.mark.parametrize("length", [255, 256])
def test_encode_pairs_accepts_inputs_up_to_the_limit(tokenizer, length):
    inputs = encode_pairs(tokenizer, ["근거 " * (length - 4)], ["주장"])

    assert inputs.input_ids.shape == inputs.attention_mask.shape == (1, length)
    assert inputs.input_ids[0, -1] == tokenizer.sep_token_id
    assert inputs.attention_mask.sum().item() == length


@pytest.mark.parametrize("premises", [[], ["근거", "근거"]])
def test_encode_pairs_rejects_invalid_batch_sizes(tokenizer, premises):
    with pytest.raises(ValueError, match="same nonzero batch size"):
        encode_pairs(tokenizer, premises, ["주장"] if premises else [])


def test_encode_pairs_requires_a_batch_for_single_pairs(tokenizer):
    with pytest.raises(ValueError, match="must be batches of strings"):
        encode_pairs(tokenizer, "근거", "주장")


@pytest.mark.parametrize("mixed_batch", [False, True])
def test_encode_pairs_rejects_overlong_inputs(tokenizer, mixed_batch):
    premises = ["근거 " * (MAX_INPUT_TOKENS - 3)]
    if mixed_batch:
        premises.insert(0, "근거")

    with pytest.raises(
        ValueError,
        match=rf"batch index {int(mixed_batch)} has 257 tokens\. The maximum is 256",
    ):
        encode_pairs(tokenizer, premises, ["주장"] * len(premises))
