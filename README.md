# CiteLens-KR V1

한국어 근거(Premise)와 주장(Hypothesis) 사이의 논리적 관계를 판별하는 자연어 추론(NLI) 모델.

**상태:** 모델 아키텍처, 데이터 파이프라인, 기준 학습 코드 구현. 전체 학습과 분류 성능 검증은 후속 실행에서 진행합니다.

## V1 범위

- 기반 모델: `klue/roberta-base` (Encoder-only Transformer)
- 입력: 짧은 근거와 주장 한 쌍. 특수 토큰을 포함해 256토큰을 초과하면 `ValueError`가 발생합니다.
- 출력: `0=entailment`(지지), `1=neutral`(근거 불충분), `2=contradiction`(모순) 순서의 로짓
- 구조: AutoTokenizer → [CLS] premise [SEP] hypothesis [SEP] → RoBERTa Encoder → 3-class Classification Head
- 학습: Full Fine-tuning, Cross Entropy Loss
- 주어진 근거에 대한 관계만 판정하고 객관적 사실 자체를 검증하지 않음
- 실시간 검색 API, RAG/RAFT, Agent, 장문 분할, 오류 위치 탐지는 V1에서 제외
- 개발 자원: GPU 1대, 약 4주

## Git Flow

| Branch | 역할 | 분기 및 통합 |
| --- | --- | --- |
| main | 안정 버전 | 개발 완료 후 develop에서 PR |
| develop | 기능 통합 | main에서 분기 |
| feature/<task> | 개별 기능 개발 | 최신 develop에서 분기 → develop으로 PR |
| hotfix/<issue> | 배포 후 긴급 수정 | main에서 분기 → main과 develop에 반영 |

초기 설정, 모델 아키텍처, 데이터 파이프라인, 기준 모델 학습 순으로 진행합니다. 각 기능 브랜치는 이전 단계 PR을 통합한 최신 `develop`에서 분기합니다. hotfix는 실제 긴급 수정이 필요할 때 생성합니다.

## V1 구현 계획

| 순서 | 브랜치 | 작업 | 완료 기준 |
| --- | --- | --- | --- |
| 1 | feature/project-setup | 환경 설정, 의존성, 프로젝트 구조 및 테스트 기반 | 설치 및 GPU/CPU 확인, 기본 테스트 성공 |
| 2 | feature/model-architecture | 토크나이저, 기반 인코더 및 분류 헤드 | 256토큰 입력 경계, logits [batch, 3], CPU·CUDA loss/gradient 검증 |
| 3 | feature/dataset-pipeline | KLUE-NLI 확보, 자체 데이터 검수, 라벨 통일, 전처리 및 그룹 단위 split | 데이터 로더 및 중복·누수·라벨 검증 |
| 4 | feature/training-baseline | KLUE-NLI Full Fine-tuning, 체크포인트 및 검증 | Model A 저장·재로드, smoke training |
| 5 | feature/domain-finetuning | 자체 데이터 및 KLUE-NLI 일부로 추가 Full Fine-tuning | Model B 저장 및 검증 결과 |
| 6 | feature/evaluation | 고정 테스트셋 A/B 비교, 오류 분석, 속도·처리량 | 재현 가능한 평가 결과 |
| 7 | feature/inference-demo | 로컬 추론, 분류 점수, 피드백, 선택적 Gradio 데모 | 정상·빈·길이 초과 입력 테스트 |
| 8 | feature/release-prep | 최종 README, 재현 명령, 모델 카드 및 배포 준비 | 전체 테스트, 라이선스 검토 |

## 모델 사용과 검증

Python 3.11 이상 환경에서 `python -m pip install -e ".[test]"`로 패키지와 테스트 의존성을 설치합니다.

```python
import torch

from citelens_kr.modeling import load_model
from citelens_kr.tokenization import encode_pairs, load_tokenizer

tokenizer = load_tokenizer()
model = load_model().eval()
inputs = encode_pairs(tokenizer, ["물이 얼었다."], ["물은 고체가 됐다."])

with torch.no_grad():
    logits = model(**inputs).logits  # [1, 3]
```

`encode_pairs()`는 근거와 주장을 같은 크기의 배치로 받아 토크나이징합니다. 길이 초과 오류에는 배치 인덱스와 실제 토큰 수가 포함됩니다. 모델에 `torch.long` 타입의 `labels` 텐서 `[batch]`를 함께 전달하면 Cross Entropy 손실도 반환합니다. 분류 헤드는 처음 로드할 때 초기화됩니다.

| 검증 | 명령 |
| --- | --- |
| 오프라인 CPU 단위 테스트 | `python -m pytest` |
| 실제 체크포인트 CPU 검증 | `python -m pytest -m "pretrained and not cuda"` |
| 실제 체크포인트 CUDA 검증 | `python -m pytest -m "pretrained and cuda"` |

실제 체크포인트 테스트는 최초 실행 시 Hugging Face에서 토크나이저와 약 443MB의 가중치를 받습니다. CUDA 검증은 PyTorch가 인식하는 NVIDIA GPU가 필요하며, CUDA 장치가 없으면 해당 테스트를 건너뜁니다.

## 데이터 및 학습

### 데이터 준비

공개 KLUE-NLI를 로드하려면 `python -m pip install -e ".[data,test]"`를 실행합니다.
`load_klue_nli()`는 지정된 리비전의 공식 train·validation 분할을 사용합니다. 같은 라벨이 붙은
학습 중복은 첫 항목을 보존하고, 제외한 ID를 `dropped_train_ids`로 제공합니다. 라벨 충돌과
분할 간 근거 겹침은 오류로 보고합니다. 검증 분할의 예제 구성은 유지합니다.
[KLUE-NLI 데이터 카드와 라이선스](https://huggingface.co/datasets/klue/klue/blob/349481ec73fff722f88e0453ca05c77a447d967c/README.md)

```python
from torch.utils.data import DataLoader

from citelens_kr.data import NLICollator, find_overlong_examples
from citelens_kr.klue_nli import load_klue_nli
from citelens_kr.tokenization import load_tokenizer

corpus = load_klue_nli()
tokenizer = load_tokenizer()
overlong = find_overlong_examples(corpus.train + corpus.validation, tokenizer)
if overlong:
    raise ValueError(f"입력 길이 초과 예제와 토큰 수: {overlong}")

batches = DataLoader(corpus.train, batch_size=8, collate_fn=NLICollator(tokenizer))
batch = next(iter(batches))
```

자체 데이터는 사람이 검수한 UTF-8 JSONL을 `data/`에 둘 수 있습니다. 각 줄에 `id`, `premise`,
`hypothesis`, `label`, `source`, `license`를 기록합니다. 라벨은 이름 또는 정수 ID를 받습니다.
같은 문서에서 나온 예제는 동일한 `document_id`를 지정합니다. `load_reviewed_jsonl()`로 읽고
`find_overlong_examples()`로 입력 길이를 확인합니다. `split_by_group()`으로 분할하면 같은 근거
또는 문서로 연결된 예제가 함께 배정됩니다. 기본 시드는
42이며, 검증과 테스트는 각각 그룹의 약 10%를 배정합니다. 분할은 같은 입력과 시드에서 재현됩니다.

### 학습 단계

먼저 실제 KLUE-NLI 학습 2건과 검증 6건으로 CPU 스모크 테스트를 실행합니다.
기본 설정에서 AdamW 업데이트 1회, 인코더와 분류 헤드 가중치 변화,
모델·토크나이저 저장과 재로드 후 동일한 logits를 확인합니다.

```bash
python -m citelens_kr.train_baseline --mode smoke --output-dir runs/baseline-smoke
```

각 실행은 새 출력 폴더에 체크포인트와 `training_report.json`을 저장합니다.
스모크 테스트의 검증 점수는 적은 표본에서 계산한 동작 확인용 값입니다.
Model A 전체 학습은 CUDA를 지원하는 PyTorch 환경에서 `--mode full --device cuda`로 실행하고
`--epochs`로 반복 횟수를 지정합니다. 공식 검증 Macro-F1이 개선될 때 체크포인트를 저장합니다.

- Stage 1: KLUE-NLI → Model A (범용 NLI baseline)
- Stage 2: Model A + 자체 CiteLens-KR Train + KLUE-NLI 일부 → Model B (교육용 NLI 특화)
- 자체 데이터는 사람 검수를 거쳐 pilot 300개, V1 목표 600개(제안)로 구성한다. 기존 확보 데이터의 출처, 라이선스, 라벨을 확인한다.
- 같은 근거·문서에서 파생된 데이터는 같은 그룹으로 분할하고 테스트셋은 튜닝에 사용하지 않는다.
- 초기 AdamW, 학습률 2e-5 / 5e-6~1e-5, batch 8, max length 256으로 시작한다. GPU 및 검증 결과에 따라 변경한다.
- 평가: Macro-F1(주 지표), Accuracy, 클래스별 Precision/Recall/F1, Confusion Matrix, False Support Rate, 오류 유형별 성능, Latency, Throughput, GPU 메모리.

## 4주 일정

1. 환경 설정 → 모델 구성 → 데이터 검수·전처리
2. 기준 모델(Model A) 학습, 자체 데이터 구축
3. 도메인 특화(Model B) 학습 및 오류 분석
4. 비교 평가, 로컬 데모, Hugging Face/GitHub 공개 준비

대형 데이터, 체크포인트, 비밀정보 및 환경 파일은 Git에 직접 커밋하지 않는다. 공개 전에 모델 및 데이터 라이선스를 확인한다. 장문 분할과 여러 주장별 근거 검증은 V2에서 개발한다.
