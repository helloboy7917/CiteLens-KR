# CiteLens-KR V1

한국어 근거(Premise)와 주장(Hypothesis) 사이의 논리적 관계를 판별하는 자연어 추론(NLI) 모델.

**Status:** Planning — 아직 모델 학습 및 성능 검증을 진행하지 않았습니다.

## V1 범위

- 기반 모델: `klue/roberta-base` (Encoder-only Transformer)
- 입력: 단일 짧은 근거와 주장 (초기 합산 최대 256 tokens, 특수 토큰 포함)
- 출력: entailment(지지), contradiction(모순), neutral(근거 불충분) 및 클래스별 분류 점수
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

기능 브랜치는 이전 단계 PR을 통합한 최신 develop에서 순차적으로 생성한다. 첫 작업 브랜치는 feature/project-setup이다. hotfix는 실제 긴급 수정이 필요할 때만 생성한다.

## V1 구현 계획

| 순서 | 브랜치 | 작업 | 완료 기준 |
| --- | --- | --- | --- |
| 1 | feature/project-setup | 환경 설정, 의존성, 프로젝트 구조 및 테스트 기반 | 설치 및 GPU/CPU 확인, 기본 테스트 성공 |
| 2 | feature/dataset-pipeline | KLUE-NLI 확보, 자체 데이터 검수, 라벨 통일, 전처리 및 그룹 단위 split | 데이터 로더 및 중복·누수·라벨 검증 |
| 3 | feature/model-architecture | 토크나이저, 기반 인코더 및 분류 헤드 | logits [batch, 3], loss/gradient 테스트 |
| 4 | feature/training-baseline | KLUE-NLI Full Fine-tuning, 체크포인트 및 검증 | Model A 저장·재로드, smoke training |
| 5 | feature/domain-finetuning | 자체 데이터 및 KLUE-NLI 일부로 추가 Full Fine-tuning | Model B 저장 및 검증 결과 |
| 6 | feature/evaluation | 고정 테스트셋 A/B 비교, 오류 분석, 속도·처리량 | 재현 가능한 평가 결과 |
| 7 | feature/inference-demo | 로컬 추론, 분류 점수, 피드백, 선택적 Gradio 데모 | 정상·빈·길이 초과 입력 테스트 |
| 8 | feature/release-prep | 최종 README, 재현 명령, 모델 카드 및 배포 준비 | 전체 테스트, 라이선스 검토 |

## 데이터 및 학습

- Stage 1: KLUE-NLI → Model A (범용 NLI baseline)
- Stage 2: Model A + 자체 CiteLens-KR Train + KLUE-NLI 일부 → Model B (교육용 NLI 특화)
- 자체 데이터는 사람 검수를 거쳐 pilot 300개, V1 목표 600개(제안)로 구성한다. 기존 확보 데이터의 출처, 라이선스, 라벨을 확인한다.
- 같은 근거·문서에서 파생된 데이터는 같은 그룹으로 분할하고 테스트셋은 튜닝에 사용하지 않는다.
- 초기 AdamW, 학습률 2e-5 / 5e-6~1e-5, batch 8, max length 256으로 시작한다. GPU 및 검증 결과에 따라 변경한다.
- 평가: Macro-F1(주 지표), Accuracy, 클래스별 Precision/Recall/F1, Confusion Matrix, False Support Rate, 오류 유형별 성능, Latency, Throughput, GPU 메모리.

## 4주 일정

1. 환경 설정, 데이터 검수·전처리 및 모델 구성
2. 기준 모델(Model A) 학습, 자체 데이터 구축
3. 도메인 특화(Model B) 학습 및 오류 분석
4. 비교 평가, 로컬 데모, Hugging Face/GitHub 공개 준비

대형 데이터, 체크포인트, 비밀정보 및 환경 파일은 Git에 직접 커밋하지 않는다. 공개 전에 모델 및 데이터 라이선스를 확인한다. 장문 분할과 여러 주장별 근거 검증은 V2에서 개발한다.
