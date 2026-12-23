import pytest
import torch
from transformers import RobertaConfig, RobertaForSequenceClassification

from citelens_kr.config import ID2LABEL
from citelens_kr.tokenization import encode_pairs


@pytest.mark.parametrize("batch_size", [1, 2])
def test_small_roberta_forward_backward(tokenizer, batch_size, check_forward_backward):
    config = RobertaConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
        type_vocab_size=1,
        pad_token_id=tokenizer.pad_token_id,
        num_labels=len(ID2LABEL),
        problem_type="single_label_classification",
    )
    model = RobertaForSequenceClassification(config).eval()
    inputs = encode_pairs(tokenizer, ["근거", "근거 근거"][:batch_size], ["주장"] * batch_size)

    with torch.no_grad():
        outputs = model(**inputs)
    assert outputs.loss is None
    assert outputs.logits.shape == (batch_size, 3)
    labels = torch.tensor([0, 2][:batch_size], dtype=torch.long)
    check_forward_backward(model, inputs, labels)
