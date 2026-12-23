import pytest
import torch
from torch.nn import functional as F
from transformers import BertTokenizerFast

from citelens_kr.config import ID2LABEL


@pytest.fixture
def tokenizer(tmp_path):
    vocabulary = tmp_path / "vocab.txt"
    vocabulary.write_text(
        "[CLS]\n[PAD]\n[SEP]\n[UNK]\n[MASK]\n근거\n주장\n",
        encoding="utf-8",
    )
    return BertTokenizerFast(vocab_file=str(vocabulary), do_lower_case=False)


@pytest.fixture
def check_forward_backward():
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

    return assert_forward_backward
