# KDT 3기 운영 질문 라우팅 에이전트

KDT 과정 수강생이 보내는 **운영 질문**(출결, 공가, 장려금 등)을 범주로 나눕니다. 그런 다음 범주마다 **다른 규정 장이나 계산 도구**로 답하는 LangGraph 에이전트입니다.

다음 질문은 직접 답하지 않습니다.

- 애매한 질문, 개인 사정이 걸린 질문, 규정에 근거가 없는 질문은 **운영 매니저에게 넘깁니다**.
- 운영과 관계없는 질문은 **범위 밖으로 안내**합니다.

AI 에이전트 과정의 실습 프로젝트 "나만의 라우팅 에이전트"로 만든 **학습용** 저장소입니다. 범주를 나눈 이유, 평가셋, 측정과 개선 기록, 회고는 **[REPORT.md](REPORT.md)** 에 있습니다.

![데모 화면: 공가 질문에 답한 예](docs/images/demo_leave.png)

## 범주와 처리

| 범주 | 처리 |
|---|---|
| 출결·일정 | 규정 문서의 0장(과정 기본 정보)과 1~3장만 읽고 답변 |
| 공가·휴가 | 0장과 4~5장만 읽고 답변 |
| 장려금·카드·고용형태 | 0장과 6~9장만 읽고 답변 |
| 내 출석 계산 | 질문에서 숫자를 뽑아 출석 계산 함수로 계산. 문서는 읽지 않음. 숫자가 빠지면 되묻기 |
| 범위 밖 | 정해진 안내 문구. 분류 뒤에는 모델을 부르지 않음 |

사람에게 넘기는 경우는 네 가지입니다.

1. 확신도가 0.5보다 낮을 때
2. 개인 사정이 걸린 질문일 때
3. 규정 문서에서 근거를 찾지 못했을 때
4. 계산해 보니 제적 위험일 때

```mermaid
flowchart LR
  Q(["질문"]) --> C["classify<br/>LLM 범주 + Decisions 개인 사정"]
  C --> G{{"gate"}}
  G -->|"확신도 낮음 · 개인 사정"| ES["escalate<br/>매니저에게 넘김"]
  G -->|"범위 밖"| GU["guide<br/>안내 문구"]
  G -->|"출결 · 공가 · 장려금"| DA["doc_answer<br/>범주의 장만 읽고 답"]
  G -->|"내 출석 계산"| CE["calc_extract<br/>숫자 뽑기"]
  DA -->|"근거 있음"| AN["answer"]
  DA -->|"근거 없음"| ES
  CE -->|"숫자 빠짐"| AS["ask<br/>되묻기"]
  CE -->|"숫자 충분"| CT["calc_tool<br/>출석 계산"]
  CT -->|"정상"| AN
  CT -->|"제적 위험"| ES
```

## 결과 (holdout 48건, 한 번만 측정)

| 지표 | 값 |
|---|---|
| 범주 정확도 | 0.938 |
| 범주 macro F1 | 0.937 |
| 최종 동작 정확도 (답변 / 되묻기 / 넘김 사유 / 안내) | 0.979 |
| 답변 내용 통과 (LLM 채점) | 0.800 |
| 처리 성공 (동작과 내용 모두 맞음) | 0.812 |

- 처리 성공은 dev에서 세 번 돌린 평균이 0.924였고, holdout에서 0.812로 떨어졌습니다.
- 원인 분석은 [REPORT.md 4장](REPORT.md#4-측정-결과)에 있습니다.
- LLM 채점기는 모범 답안으로 먼저 검증한 뒤에 썼습니다.

## 실행 방법

Python 3.12에서 확인했습니다. OpenAI API 키가 필요하고, 실행하면 API 호출 비용이 듭니다.

```bash
pip install -r requirements.txt
cp .env.example .env              # Windows: copy .env.example .env
                                  # .env를 열어 OPENAI_API_KEY= 뒤에 키를 적는다

python -m streamlit run app.py --server.address localhost   # 데모 화면 (이 컴퓨터에서만 열림)

python evaluate.py router         # 라우터 채점 (dev)
python evaluate.py process --tag mine   # 전체 그래프 채점 (dev)
python evaluate.py grader-check   # 모범 답안으로 채점기 검증
python evaluate.py grade --tag mine     # 답변 내용 채점
```

holdout 채점은 `--final`을 붙여야만 돌아갑니다. 이미 한 번 측정했고, 결과는 `results/*_holdout.csv`에 있습니다.

## 웹 데모 (비밀번호 잠금)

데모는 운영자의 API 키로 모델을 부르므로, 웹에 올린 화면은 비밀번호를 넣어야 쓸 수 있습니다.

- **비밀번호가 설정돼 있으면** 어디서 접속하든 비밀번호를 묻습니다. 한 번 접속에 보낼 수 있는 질문은 `DEMO_MAX_QUESTIONS`개(기본 20)입니다.
- **비밀번호 설정이 없으면** 내 컴퓨터(`localhost`)로 들어온 접속만 엽니다. 다른 주소로 들어오면 막습니다. 설정을 빠뜨려도 공개 주소에서 키가 쓰이지 않게 하려는 것입니다.

Streamlit Community Cloud에 올릴 때는 저장소, 브랜치 `main`, 파일 `app.py`를 고르고 Advanced settings의 Secrets에 다음을 넣습니다.

```toml
OPENAI_API_KEY = "키"
DEMO_PASSWORD = "데모 비밀번호"
DEMO_MAX_QUESTIONS = "20"
```

## 파일 구성

| 파일 | 내용 |
|---|---|
| [agent.py](agent.py) | 라우터 7종, gate, 범주별 처리, LangGraph 그래프 |
| [evaluate.py](evaluate.py) | 라우터·처리·답변 내용 채점, 채점기 검증, 누수 검사 |
| [app.py](app.py) | Streamlit 데모 화면 |
| [data/evalset.csv](data/evalset.csv) | 평가셋 96건 (dev 48 / holdout 48) |
| [data/manual.md](data/manual.md) | 에이전트가 근거로 읽는 운영 규정 문서 |
| [data/schedule.json](data/schedule.json) | 단위기간과 출석 규칙 (계산 도구용) |
| [data/grader_reference.json](data/grader_reference.json) | 채점기 검증용 모범 답안 |
| [scripts/split_evalset.py](scripts/split_evalset.py) | 평가셋 검사와 dev / holdout 나누기 |
| [results/](results/) | 실행 결과와 단계별 조정 기록(`*.md`) |
| [docs/index.html](docs/index.html) | 단계별 진행 기록 페이지 |
| [REPORT.md](REPORT.md) | 보고서 |

## 알아 둘 점

- 평가셋은 LLM으로 만든 **합성 질문**입니다. 실제 수강생 질문이 아닙니다.
- `data/manual.md`는 3기 운영 공지와 국민내일배움카드 운영규정(고용노동부 고시)을 **다시 정리한 요약본**입니다. 공식 문서가 아니므로 실제 출결이나 장려금 판단에 쓰면 안 됩니다. 사람 이름, 내부 링크, 신청서 주소는 넣지 않았습니다.
- API 키는 내 컴퓨터에서는 `.env`, 웹에서는 Streamlit Secrets에만 둡니다. `.env`와 `.streamlit/secrets.toml`은 저장소에 올라가지 않습니다.
