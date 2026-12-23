import pytest
import torch
from torch.nn import functional as F
from transformers import BertTokenizerFast, RobertaConfig, RobertaForSequenceClassification

from citelens_kr.config import ID2LABEL, LABEL2ID, MAX_INPUT_TOKENS
from citelens_kr.modeling import load_model
from citelens_kr.tokenization import encode_pairs, load_tokenizer


@pytest.fixture
def tokenizer(tmp_path):
    vocabulary = tmp_path / "vocab.txt"
    vocabulary.write_text(
        "[CLS]\n[PAD]\n[SEP]\n[UNK]\n[MASK]\n근거\n주장\n",
        encoding="utf-8",
    )
    return BertTokenizerFast(vocab_file=str(vocabulary), do_lower_case=False)


def test_label_mapping():
    assert ID2LABEL == {0: "entailment", 1: "neutral", 2: "contradiction"}
    assert LABEL2ID == {label: index for index, label in ID2LABEL.items()}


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


def assert_forward_backward(model, inputs, labels):
    model.train()
    outputs = model(**inputs, labels=labels)

    assert outputs.logits.shape == (labels.numel(), len(ID2LABEL))
    assert outputs.logits.device == labels.device
    assert outputs.logits.dtype == torch.float32
    assert outputs.loss.ndim == 0
    assert outputs.loss.device == labels.device
    assert torch.isfinite(outputs.logits).all()
    assert torch.isfinite(outputs.loss)
    torch.testing.assert_close(outputs.loss, F.cross_entropy(outputs.logits, labels))

    assert all(parameter.requires_grad for parameter in model.parameters())
    outputs.loss.backward()
    encoder_weight = model.roberta.encoder.layer[0].attention.self.query.weight
    classifier_weight = model.classifier.out_proj.weight
    for parameter in (encoder_weight, classifier_weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad).item() > 0


@pytest.mark.parametrize("batch_size", [1, 2])
def test_small_roberta_forward_backward(tokenizer, batch_size):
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
    assert_forward_backward(model, inputs, labels)


@pytest.mark.pretrained
def test_pretrained_checkpoint_on_cpu():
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
    assert_forward_backward(model, inputs, torch.tensor([0, 2, 1], dtype=torch.long))


@pytest.mark.pretrained
@pytest.mark.cuda
def test_pretrained_checkpoint_on_cuda():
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
    assert_forward_backward(model, inputs, labels)
