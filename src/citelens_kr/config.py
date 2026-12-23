"""Shared configuration for the V1 NLI model."""

MODEL_ID = "klue/roberta-base"
MODEL_REVISION = "02f94ba5e3fcb7e2a58a390b8639b0fac974a8da"
MAX_INPUT_TOKENS = 256

# Keep the KLUE-NLI class order for future dataset integration.
LABELS = ("entailment", "neutral", "contradiction")
ID2LABEL = dict(enumerate(LABELS))
LABEL2ID = {label: index for index, label in ID2LABEL.items()}
