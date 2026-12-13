# Same Model, Different Verdict

Masked diffusion 언어모델(LLaDA, Dream)의 문법 지식을 BLiMP minimal pair로 평가할 때, 문장 점수를 매기는 방법에 따라 판정이 얼마나 달라지는지, 그리고 어떤 점수를 써야 하는지를 다룬 NLP Basics 기말 프로젝트입니다.

## 질문

1. 같은 모델에서 점수 방식만 바꾸면 문법 판정이 노이즈 이상으로 달라지는가?
2. 달라진다면 문법 채점에는 어떤 점수를 써야 하는가?

비교한 점수는 네 가지입니다.

| 점수 | 계산 방법 |
| --- | --- |
| PLL | 토큰을 하나씩 가리고 나머지 문장 전체를 보여 준 채 맞힌 log 확률의 합 |
| ELBO | 무작위 비율로 가리고 맞히는 학습 목표. 8토큰 이하는 정확한 값, 그 밖은 표본 512개 |
| 왼쪽부터 (DUEL) | 왼쪽부터 채우는 순서로 chain rule을 적용한 정확한 확률 |
| 자신 있는 것부터 (DUEL) | 모델이 가장 확신하는 칸부터 채우는 순서 (float32) |

## 주요 결과

보류 집합(설계 결정에 쓰지 않은 60,300쌍) 중 두 문장의 토큰 수가 같은 쌍 기준입니다.

| | LLaDA-8B-Base | Dream-v0-Base-7B |
| --- | --- | --- |
| 정확도 (paradigm 평균, %): PLL / ELBO / 왼쪽부터 / 자신 있는 것부터 | 85.8 / 82.9 / 78.7 / 78.6 | 83.5 / 80.5 / 77.6 / 75.5 |
| PLL − ELBO (점, 95% 구간) | +2.8 [+2.5, +3.1] | +2.9 [+2.6, +3.2] |
| PLL과 왼쪽부터의 판정이 반대인 쌍 (8토큰 이하 / 초과) | 12.5% / 19.8% | 14.6% / 20.2% |
| 같은 PLL을 정밀도만 바꿔 다시 쟀을 때 바뀌는 판정 (최대) | 0.74% | 1.67% |
| PLL이 1위인 문법 현상군 (12개 중) | 10 | 9 |

- 점수를 바꾸면 판정이 재측정 노이즈의 10배 넘게 뒤집힙니다.
- 정확도 순위는 두 모델, 두 길이 구간에서 모두 PLL > ELBO > DUEL입니다.
- 미리 정한 규칙(`docs/test_plan_2026-12-01.md`의 C1, C2)에 따라 길이가 같은 쌍에는 PLL을 권고합니다.
- 단서: 길이가 다른 쌍에서는 PLL이 긴 문장 쪽으로 치우칩니다. binding과 anaphor agreement(Dream은 quantifiers도)에서는 ELBO가 더 정확합니다.

자세한 수치와 근거, 12월 8일 추가 강건성 점검(R1~R4)은 `docs/results_summary.md`에 있습니다.

## 폴더 구조

```
data/
  blimp/            BLiMP 67개 paradigm (parquet, nyu-mll/blimp, CC-BY-4.0)
  blimp_human/      BLiMP 사람 검증 요약 (paradigm별 일치율)
  splits/           개발용 6,700쌍 목록 (paradigm당 100쌍, seed 20261117)
scripts/
  common.py         모델 목록, 토크나이저, BLiMP 로딩
  table.py          조건부 표에서 PLL, DUEL, 정확한 ELBO, 표본 ELBO 계산 (numpy)
  scoring.py        모델 실행 (같은 길이 배치, 앞뒤 토큰)
  score_blimp.py    표 기반 채점 (8토큰 이하), AR·PLL 기준 모델 채점
  score_direct.py   모든 길이의 직접 채점
  analyze_*.py      분석 (GPU 불필요, results/runs를 읽음)
  compare_*.py      정밀도·설정·공식 코드 비교
  slurm/            Slurm 작업 스크립트
tests/              단위 테스트
results/
  runs/             실행별 결과 (pairs.csv, 요약, meta.json)
  analysis_*/       분석 보고서와 CSV
logs/               Slurm 작업 로그
third_party/        LLaDA 공식 likelihood 스크립트를 받는 방법
docs/               실험 계획, 결과 정리 (아래)
```

## 문서

| 파일 | 내용 |
| --- | --- |
| `docs/results_summary.md` | 결론과 근거, 실험 설계 요약, 추가 강건성 점검 |
| `docs/test_plan_2026-12-01.md` | 후속 실험 계획과 권고 규칙 C1~C3 (보류 집합 실행 전 확정) |
| `docs/gpu_usage.md` | GPU 사용 기록 (`scripts/gpu_usage.py`가 생성) |

## 실행

모델은 GPU 메모리 20 GB 이상이 필요하고, 실험은 Slurm 클러스터의 A100/H100 80GB에서 돌렸습니다. Dream과 LLaDA가 서로 다른 `transformers` 버전을 요구해 환경을 둘로 나눴습니다.

```bash
# 환경 (Python 3.11)
uv venv --python 3.11 ~/envs/dream && uv pip install --python ~/envs/dream/bin/python \
    torch==2.5.1 transformers==4.46.2 huggingface_hub pandas pyarrow
uv venv --python 3.11 ~/envs/llada && uv pip install --python ~/envs/llada/bin/python \
    torch==2.5.1 transformers==4.38.2 huggingface_hub pandas pyarrow

# 모델 내려받기
~/envs/dream/bin/python scripts/download.py gpt2 roberta qwen dream llada

# 단위 테스트 (GPU 불필요)
~/envs/dream/bin/python -m pytest tests/

# 채점 (GPU): Slurm에서는 scripts/slurm/gpu.sbatch <env> <script와 인자>
sbatch scripts/slurm/gpu.sbatch llada scripts/score_direct.py llada --subset test --start eos --end eos
sbatch scripts/slurm/gpu.sbatch llada scripts/score_blimp.py table llada --subset test --start eos --end eos

# 분석 (GPU 불필요, results/runs를 읽음). 보류 집합 전체 분석은 scripts/slurm/analyze_test.sbatch
~/envs/dream/bin/python scripts/analyze_recommend.py llada test
```

`scripts/slurm/*.sbatch`의 partition 이름은 실험한 클러스터에 맞춰져 있으므로 환경에 맞게 바꿔야 합니다. 각 실행의 정확한 인자와 코드 커밋은 `results/runs/<run>/meta.json`에, 작업 번호별 내용은 `docs/gpu_usage.md`에 있습니다. `logs/`의 홈 디렉터리와 캐시 경로는 `~`, `$HF_HOME`으로 바꿔 두었습니다. `meta.json`에 적힌 코드 커밋 해시는 저장소를 정리하기 전의 history 기준이라 현재 history에는 없습니다.

용량이 큰 실행별 배열(`.npz`)과 일부 전체 BLiMP `pairs.csv`는 저장소에 넣지 않았습니다(`.gitignore` 참고).

## 데이터와 모델

- BLiMP: Warstadt et al. 2020, `nyu-mll/blimp` (CC-BY-4.0)
- LLaDA-8B-Base (`GSAI-ML/LLaDA-8B-Base`), Dream-v0-Base-7B (`Dream-org/Dream-v0-Base-7B`), Qwen2.5-7B (`Qwen/Qwen2.5-7B`)
- 채점 코드 검증용: GPT-2, GPT-2 medium, RoBERTa-base

## 참고문헌

- Warstadt et al. 2020. BLiMP: The Benchmark of Linguistic Minimal Pairs for English. TACL. https://arxiv.org/abs/1912.00582
- Linzen, Dupoux & Goldberg 2016. Assessing the Ability of LSTMs to Learn Syntax-Sensitive Dependencies. TACL 4:521–535. https://aclanthology.org/Q16-1037/
- Marvin & Linzen 2018. Targeted Syntactic Evaluation of Language Models. https://arxiv.org/abs/1808.09031
- Goldberg 2019. Assessing BERT's Syntactic Abilities. https://arxiv.org/abs/1901.05287
- Salazar et al. 2020. Masked Language Model Scoring. ACL. https://arxiv.org/abs/1910.14659
- Kauf & Ivanova 2023. A Better Way to Do Masked Language Model Scoring. ACL. https://arxiv.org/abs/2305.10588
- Sinha et al. 2023. Language Model Acceptability Judgements Are Not Always Robust to Context. https://arxiv.org/abs/2212.08979
- Hu & Levy 2023. Prompting Is Not a Substitute for Probability Measurements in Large Language Models. https://arxiv.org/abs/2305.13264
- Austin et al. 2021. Structured Denoising Diffusion Models in Discrete State-Spaces. https://arxiv.org/abs/2107.03006
- Sahoo et al. 2024. Simple and Effective Masked Diffusion Language Models. https://arxiv.org/abs/2406.07524
- Ou et al. 2024. Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data. https://arxiv.org/abs/2406.03736
- Gong et al. 2025. Scaling Diffusion Language Models via Adaptation from Autoregressive Models. ICLR. https://arxiv.org/abs/2410.17891
- Nie et al. 2025. Large Language Diffusion Models (LLaDA). https://arxiv.org/abs/2502.09992
- Ye et al. 2025. Dream 7B: Diffusion Large Language Models. https://arxiv.org/abs/2508.15487
- Turok, Schiff, De Sa & Kuleshov 2026. DUEL: Exact Likelihood Reshapes Masked Diffusion Scaling Laws and Beyond. https://arxiv.org/abs/2603.01367
- Qwen Team 2024. Qwen2.5 Technical Report. https://arxiv.org/abs/2412.15115
- Radford et al. 2019. Language Models are Unsupervised Multitask Learners (GPT-2). OpenAI 기술 보고서. https://github.com/openai/gpt-2
- Liu et al. 2019. RoBERTa: A Robustly Optimized BERT Pretraining Approach. https://arxiv.org/abs/1907.11692
