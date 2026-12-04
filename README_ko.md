# 한·미 무위험 이자율 평형설(UIP) 실증 분석 및 달러 부채 매칭 전략

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-FRED-green.svg)](https://fred.stlouisfed.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](README.md) | [한국어](README_ko.md)

2010년부터 2026년까지의 한·미 단기금리와 원/달러 환율 데이터를 바탕으로 **무위험 이자율 평형설(Uncovered Interest Parity, UIP)**을 계량경제학적으로 검증하고, 향후 달러 지출(해외 유학 학비·생활비 등)을 준비하는 원화 소득자를 위한 **36개월 롤링 달러 부채 매칭(Liability Matching) 전략**을 백테스트한 정량 리서치 프로젝트입니다.

---

## 핵심 요약 (Executive Summary)

* **실증 분석 결과 (Fama 회귀):** 202개월(2010년 1월 ~ 2026년 10월)의 FRED 데이터를 대상으로 12개월 후 환율 변화율을 한·미 3개월 금리차에 회귀한 결과 $\beta = -0.8717$ ($t = -1.953$, Newey-West HAC $p = 0.051$, $R^2 = 0.048$)로 추정되어, UIP 이론치($\beta = 1$)가 경계적으로 기각되는 **선물환 프리미엄 퍼즐(Forward Premium Puzzle)** 양상을 확인했습니다.
* **백테스트 성과 (부채 매칭):** 월 100만 원 적립식 36개월 롤링 백테스트(환전 스프레드 0.1% 가정)에서 매월 미국 단기국채(USD T-Bill)로 분할 매수(DCA)하는 전략은 원화 예금 적립 후 만기 일시 환전 대비 **승률 57.5%**, **평균 초과성과 +1.89%**를 기록했습니다.
* **리스크 절감 효과 (핵심 결론):** 단순 과거 초과수익률보다 중요한 점은 환율 리스크 통제입니다. 월별 달러 적립식 매수는 자연 헤지(Natural Hedge)로 작용하여 만기 시점 최종 달러 자산의 **변동성을 일시 환전 대비 46.9% 낮추었습니다.**

---

## 1. 계량경제학 검증: Fama (1984) UIP 회귀 분석

### 모형 설정

UIP 이론에 따르면 두 국가의 명목금리 차이는 향후 기대 환율 변동률로 상쇄되어야 합니다. 이를 검증하기 위해 Fama(1984) 회귀식을 추정합니다.

$$s_{t+12} - s_t = \alpha + \beta \left(i_{\text{KR}, t} - i_{\text{US}, t}\right) + \varepsilon_{t+12}$$

* $s_t = \ln(\text{USD/KRW}_t)$: 월평균 원/달러 환율의 자연로그 값
* $i_{\text{KR}, t} - i_{\text{US}, t}$: 연율화 기준 한·미 3개월 단기금리 격차
* **귀무가설 ($H_0$):** $\alpha = 0, \ \beta = 1$ (UIP 성립)
* **표준오차 보정:** 월별 데이터로 12개월 수익률을 측정할 때 발생하는 중첩(overlapping) 오차항의 자기상관 문제를 보정하기 위해 **Newey-West HAC 표준오차(`maxlags=12`)**를 적용했습니다.

### 데이터 출처 (FRED)

| 변수 | FRED 시리즈 코드 | 설명 | 주기 |
| :--- | :--- | :--- | :--- |
| $i_{\text{KR}}$ | `IR3TIB01KRM156N` | 한국 3개월 은행 간 단기금리 (%) | 월별 |
| $i_{\text{US}}$ | `TB3MS` | 미국 3개월 단기국채(T-Bill) 유통수익률 (%) | 월별 |
| $\text{USD/KRW}$ | `EXKOUS` | 원/달러 월평균 환율 | 월별 |

* **분석 기간:** 2010년 1월 ~ 2026년 10월 (총 202개월 관측치)

### 회귀 추정 결과

| 지표 | 추정치 | 해석 |
| :--- | :---: | :--- |
| 절편 ($\alpha$) | `+0.0222` | 연율화 기준 추세 성분 |
| 기울기 ($\beta$) | **`-0.8717`** | UIP 이론치($+1.0$)와 반대 부호 |
| $t$-통계량 ($\beta$) | `-1.953` | Newey-West HAC (`maxlags=12`) 기준 |
| $p$-값 ($\beta$) | **`0.051`** | 5% 유의수준 경계선상 기각 가능성 |
| 결정계수 ($R^2$) | `0.048` | 단기 금리차의 환율 설명력은 낮음 |

![한·미 Fama UIP 회귀 분석 결과](images/uip_test_result.png)

**경제적 해석:** 12개월 단기 시계에서 한·미 금리차는 환율 변동을 이론대로 상쇄하지 못합니다. 따라서 국내 금리가 상대적으로 높다는 이유만으로 원화 보유를 고수하면 향후 달러 지출 시점의 환율 급등 리스크에 무방비로 노출됩니다.

---

## 2. 포트폴리오 백테스트: 36개월 롤링 달러 부채 매칭

### 전략 비교 설계

향후 3년 뒤 확정된 달러 지출을 목표로 **매월 100만 원**을 적립하는 상황을 모든 **36개월 롤링 구간**에서 시뮬레이션했습니다.

1. **원화 예금 $\rightarrow$ 만기 일시 환전 (기준 전략):** 매월 원화를 $i_{\text{KR}}$로 복리 운용한 뒤 36개월 만기 시점에 전액 달러로 일시 환전.
2. **USD T-Bill 월 적립식 매수 (Monthly DCA):** 매월 100만 원을 환전 스프레드 차감 후 즉시 달러로 바꿔 미국 3개월 T-Bill($i_{\text{US}}$)로 복리 운용.
3. **금리차 동적 적립식 (Rate-Spread Dynamic DCA):** 한·미 금리차 부호에 따라 월별 달러 환전 비중 조절 ($i_{\text{KR}} > i_{\text{US}}$ 구간은 50% 달러, 역전 구간은 100% 달러).

* **기본 환전 스프레드:** 편도 `0.1%` (10 bps)

### 백테스트 핵심 지표 (USD T-Bill DCA vs. 원화 만기 일시 환전)

| 평가 지표 | 결과 | 실무적 의미 |
| :--- | :---: | :--- |
| **승률 (USD DCA > 원화 일시 환전)** | **57.5%** | 전체 3년 롤링 구간 중 과반에서 우위 |
| **평균 초과성과** | **+1.89%** | 평균 최종 달러 자산의 완만한 우위 |
| **최악 구간 상대 성과** | **-11.48%** | 원화 강세 지속 국면에서의 기회비용 한계 |
| **만기 달러 자산 변동성 감소율** | **-46.9%** | 미래 달러 예산 불확실성의 대폭 축소 |

![36개월 롤링 백테스트 요약 결과](images/dollar_backtest_summary.png)

### 환전 스프레드 민감도 분석 (0.0% ~ 1.0%)

편도 환전 스프레드를 `0 bps`에서 `100 bps`까지 변화시켜 검증한 결과, **두 전략 간 상대 승률(57.49%)과 평균 초과성과(+1.89%)는 동일하게 유지**되었습니다. 월 적립식과 만기 일시 환전 모두 투입된 원화 1원당 환전을 정확히 1회 수행하므로, 비례적 환전 비용은 절대 달러 자산 규모를 선형적으로 낮출 뿐 두 전략의 상대 우위 비율을 훼손하지 않습니다.

---

## 3. 한계점 및 해석 시 유의사항

* **경로 의존성 및 표본 내 편향:** 평균 초과성과(`+1.89%`)는 2010~2026년 환율 추세가 반영된 표본 내 결과이므로 미래 확정 알파로 외삽해서는 안 됩니다. 본 전략의 핵심 근거는 환율 방향성 예측이 아닌 **부채 매칭과 변동성 축소(-46.9%)**입니다.
* **금리 대리변수(Proxy) 편향:** 실제 개인이 접하는 예금·CMA 금리 대신 FRED의 은행 간 단기금리(`IR3TIB01KRM156N`)를 사용해 원화 예금 측에 다소 유리하게 작동하는 보수적 편향이 존재합니다.
* **세금 및 상품 보수:** 기본 리포트 수치에는 이자·배당소득세와 단기채 ETF 운용보수(Expense Ratio)가 제외되어 있습니다. 현실적인 세후·비용 차감 시뮬레이션을 위해 `src/backtest.py`에 `tax_rate` 및 `etf_expense_ratio` 파라미터를 확장 구현해 두었습니다.

---

## 4. 저장소 구조

```text
UIP-dollar-strategy/
├── data/
│   ├── processed/                  # 최초 실행 시 자동 생성되는 FRED CSV 스냅샷
│   └── README.md                   # FRED 시리즈 코드 및 캐싱 가이드
├── images/
│   ├── uip_test_result.png         # Fama 회귀 산점도 및 Newey-West HAC 적합선
│   └── dollar_backtest_summary.png # 36개월 롤링 초과성과 및 만기 자산 분포 차트
├── notebooks/
│   ├── 01_fama_uip_test.ipynb      # UIP 가설 검정 실행 노트북
│   └── 02_dollar_backtest.ipynb    # 36개월 롤링 백테스트 및 민감도 분석 노트북
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # FRED 데이터 수집 및 로컬 CSV 캐싱 모듈
│   ├── fama_regression.py          # OLS + Newey-West HAC (maxlags=12) 추정 모듈
│   ├── backtest.py                 # 36개월 롤링 백테스트, 세금/보수 반영 및 민감도 모듈
│   └── visualizer.py               # 리포트용 차트 자동 생성 모듈
├── .gitignore
├── LICENSE
├── README.md
├── README_ko.md
└── requirements.txt
```

---

## 5. 설치 및 재현 방법

### 환경 구성

```bash
git clone [https://github.com/mingikwak/UIP-dollar-strategy.git](https://github.com/mingikwak/UIP-dollar-strategy.git)
cd UIP-dollar-strategy
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 노트북 실행

```bash
jupyter notebook notebooks/
```

1. `notebooks/01_fama_uip_test.ipynb`를 실행하면 FRED 데이터를 불러와 `data/processed/uip_fred_snapshot.csv`에 캐싱하고, Fama 회귀 분석과 `images/uip_test_result.png` 생성을 수행합니다.
2. `notebooks/02_dollar_backtest.ipynb`를 실행하면 36개월 롤링 백테스트, 환전 스프레드 민감도 분석, `images/dollar_backtest_summary.png` 생성을 재현할 수 있습니다.

### 파이썬 모듈 직접 호출 (세금·ETF 보수 반영 스트레스 테스트 예시)

```python
from src.data_loader import load_uip_dataset
from src.fama_regression import run_fama_regression
from src.backtest import run_rolling_backtest, run_spread_sensitivity

df = load_uip_dataset()

# 1. Newey-West HAC (maxlags=12) Fama UIP 회귀 분석
fama_res = run_fama_regression(df, maxlags=12)
print(fama_res.summary_text)

# 2. 36개월 롤링 백테스트 (세율 및 ETF 운용보수 선택 적용)
bt = run_rolling_backtest(
    df,
    monthly_krw=1_000_000,
    horizon_months=36,
    fx_spread=0.001,
    tax_rate=0.154,          # 선택: 국내 이자·배당소득세 15.4%
    etf_expense_ratio=0.0009 # 선택: 예) SGOV 운용보수 0.09%
)

# 3. 환전 스프레드 민감도 분석
sens = run_spread_sensitivity(df)
print(sens)
```

---

## 6. 라이선스

본 프로젝트는 MIT 라이선스를 따릅니다. 자세한 내용은 [LICENSE](LICENSE) 파일을 참고하세요.
