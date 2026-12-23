from citelens_kr.config import ID2LABEL, LABEL2ID


def test_label_mapping():
    assert ID2LABEL == {0: "entailment", 1: "neutral", 2: "contradiction"}
    assert LABEL2ID == {label: index for index, label in ID2LABEL.items()}
