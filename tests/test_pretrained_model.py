import pytest
import torch

from citelens_kr.config import ID2LABEL, LABEL2ID, MAX_INPUT_TOKENS
from citelens_kr.modeling import load_model
from citelens_kr.tokenization import encode_pairs, load_tokenizer


@pytest.mark.pretrained
def test_pretrained_checkpoint_on_cpu(check_forward_backward):
    tokenizer = load_tokenizer()
    model = load_model()

    assert next(model.parameters()).device.type == "cpu"
    assert model.config.model_type == "roberta"
    assert model.config.hidden_size == 768
    assert model.config.num_hidden_layers == model.config.num_attention_heads == 12
    assert model.config.type_vocab_size == 1
    assert model.config.max_position_embeddings == 514
    assert tokenizer.model_max_length == 512
    assert len(tokenizer) == model.config.vocab_size
    assert tokenizer.pad_token_id == model.config.pad_token_id
    assert model.config.id2label == ID2LABEL
    assert model.config.label2id == LABEL2ID
    assert model.config.problem_type == "single_label_classification"

    at_limit = encode_pairs(tokenizer, ["나 " * 252], ["나"])
    assert at_limit.input_ids.shape == (1, MAX_INPUT_TOKENS)

    inputs = encode_pairs(
        tokenizer,
        ["물이 얼었다.", "기차가 늦게 출발했다.", "회의가 시작됐다."],
        ["물은 고체가 됐다.", "기차는 정시에 출발했다.", "참석자는 다섯 명이다."],
    )
    assert set(inputs) == {"input_ids", "attention_mask"}
    first_pair_ids = inputs.input_ids[0].tolist()
    assert first_pair_ids[0] == tokenizer.cls_token_id
    assert first_pair_ids.count(tokenizer.sep_token_id) == 2
    check_forward_backward(model, inputs, torch.tensor([0, 2, 1], dtype=torch.long))


@pytest.mark.pretrained
@pytest.mark.cuda
def test_pretrained_checkpoint_on_cuda(check_forward_backward):
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is unavailable to PyTorch")

    tokenizer = load_tokenizer()
    device = torch.device("cuda:0")
    model = load_model().to(device=device, dtype=torch.float32)
    inputs = encode_pairs(tokenizer, ["나 " * 252], ["나"]).to(device)

    assert inputs.input_ids.shape == inputs.attention_mask.shape == (1, MAX_INPUT_TOKENS)
    assert next(model.parameters()).device == device
    assert all(tensor.device == device for tensor in inputs.values())
    labels = torch.tensor([1], dtype=torch.long, device=device)
    check_forward_backward(model, inputs, labels)
