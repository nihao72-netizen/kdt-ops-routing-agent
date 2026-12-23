"""KDT AI 에이전트 3기 운영 질문 라우팅 에이전트.

3단계: 라우터 세 가지(규칙 / LLM / Decisions API), 이를 섞은 라우터 네 가지, 넘기기(gate).
  에이전트에 쓰는 라우터: ③ LLM 범주 + Decisions 개인 사정(llm_personal). 2026-12-23 dev 결과로 확정.
  질문 → classify(범주 · 확신도 · 개인 사정 여부) → gate(HANDLE / ESCALATE / GUIDE)
4단계: gate 뒤에 범주별 처리를 붙였다.
  문서 범주(출결·일정 / 공가·휴가 / 장려금) → 그 범주의 규정 장만 읽고 답변 → 근거 없으면 매니저에게
  내 출석 계산 → 숫자 뽑기 → 빠지면 되묻기 → 계산 함수 → 제적 위험이면 매니저에게
  사람에게 넘기는 일은 답변 문장이 아니라 그래프 경로(escalate 노드)로 한다.

API 키는 코드에 적지 않는다. 프로젝트 폴더의 .env(OPENAI_API_KEY=...)나 환경 변수에서 읽는다.
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

MODEL = "gpt-5.6-luna"           # 분류: 호출이 가장 많아 빠르고 싼 모델
DECISION_MODEL = "gpt-6-luna"    # Decisions API가 받는 모델
ANSWER_MODEL = "gpt-5.6-terra"   # 4단계 답변용

CATEGORIES = ["ATTENDANCE", "CALC", "LEAVE", "ALLOWANCE", "OUT_OF_SCOPE"]
CATEGORY_KO = {"ATTENDANCE": "출결·일정", "CALC": "내 출석 계산", "LEAVE": "공가·휴가",
               "ALLOWANCE": "장려금·카드·고용형태", "OUT_OF_SCOPE": "범위 밖"}


@lru_cache(maxsize=1)
def client():
    """규칙 라우터는 키 없이 돌도록, OpenAI 클라이언트는 처음 쓸 때 만든다."""
    from openai import OpenAI
    return OpenAI(timeout=60, max_retries=3)


class AgentState(TypedDict, total=False):
    question: str                    # 입력
    route: str                       # classify: 범주
    confidence: float                # classify: 확신도 0~1
    reason: str                      # classify: 그렇게 고른 근거
    personal: bool                   # classify: 개인 사정이 걸렸는가
    decided_by: str                  # classify: 범주를 실제로 정한 라우터(섞는 라우터에서 갈린다)
    calls: list                      # classify: 부른 모델 API("llm", "decisions"). 비용을 셀 때 쓴다
    action: str                      # gate: HANDLE / ESCALATE / GUIDE
    escalate_reason: Optional[str]   # gate·처리: LOW_CONFIDENCE / PERSONAL / NO_EVIDENCE / DROPOUT_RISK
    message: Optional[str]           # 수강생에게 보낼 문장
    # ↓ 4단계 처리
    chapters: list                   # 문서 범주: 읽은 규정 장 번호
    answer: Optional[str]            # 처리 노드가 만든 답(문서 답변 또는 계산 결과 문장)
    has_evidence: Optional[bool]     # 문서 범주: 규정 발췌에 답이 있었나
    citations: list                  # 문서 범주: [{"section", "quote", "found"}] found = 인용문이 발췌에 실제로 있나
    calc_input: dict                 # 계산: 질문에서 뽑은 숫자
    missing: list                    # 계산: 빠져서 되물을 항목
    calc_result: dict                # 계산: 계산 함수 결과
    final_action: str                # 최종 동작: ANSWER / ASK / ESCALATE / GUIDE (평가셋 expected_action과 비교)
    handoff: dict                    # 매니저에게 넘길 때 같이 보내는 정보


# ───────────────────────── 분류 기준 (세 라우터가 같이 쓴다) ─────────────────────────
# 평가셋 질문을 예시로 넣지 않는다(데이터 누수). evaluate.py가 실행 전에 검사한다.

CATEGORY_GUIDE = """너는 KDT 'AI 에이전트 서비스 개발자 과정' 3기 수강생이 보낸 질문을 운영 범주로 나누는 분류기다. 답을 쓰지 말고 범주만 고른다.

[범주]
- ATTENDANCE(출결·일정): 출석 체크(QR, 입실·퇴실), 지각·조퇴·외출·결석이 되는 기준, 수료·졸업·제적의 기준, 수업 일정·휴강일·온라인과 오프라인 기간, 수업 장소, 녹화본처럼 과정 운영 규칙과 일정을 묻는 질문
- CALC(내 출석 계산): 자기 출석·결석·지각·공가 일수나 횟수로 자기 결과(출석률, 받을 장려금, 제적 여부, 앞으로 더 빠져도 되는 일수)를 알고 싶은 질문. 숫자가 빠져 있어도 '내 결과'를 계산해 달라는 질문이면 CALC
- LEAVE(공가·휴가): 출석으로 인정받는 사유(질병, 예비군, 경조사, 시험, 면접 등), 인정 일수, 증빙 서류, 신청 기한과 방법, 휴가를 쓰는 규칙
- ALLOWANCE(장려금·카드·고용형태): 훈련장려금과 특별훈련수당의 금액·조건·지급 시기, 다른 지원금과 같이 받을 수 있는지, 아르바이트·취업·프리랜서 같은 고용형태와 장려금, 내일배움카드의 한도·유효기간·분실
- OUT_OF_SCOPE(범위 밖): 수업 내용(개념, 코드, 과제), 국민취업지원제도 자체(수당 종류·금액·신청), 다른 기수 모집, KDT와 무관한 다른 정부 제도, LMS·ZEP·Claude 같은 도구 사용법, 잡담이나 내용이 없는 인사

[헷갈리는 경우]
- 자기 숫자를 주고 결과를 물으면 CALC. 숫자 없이 규칙이나 금액 기준을 물으면 ALLOWANCE나 ATTENDANCE
- 제적·수료의 기준을 물으면 ATTENDANCE. 자기가 제적되는지, 수료할 수 있는지 물으면 CALC
- 체크를 못 했거나 잘못 누른 것 같은 출석 체크 문제는 ATTENDANCE. 출석으로 인정받는 사유와 서류는 LEAVE
- 국민취업지원제도와 KDT 장려금을 함께 받을 수 있는지는 ALLOWANCE. 국민취업지원제도만 물으면 OUT_OF_SCOPE
- 도구가 작동하지 않는 문제는 OUT_OF_SCOPE. 카메라를 켜야 하는지 같은 출결 규칙은 ATTENDANCE

[여러 범주가 섞일 때]
- 한 가지를 묻는데 여러 범주의 단어가 섞이면, 질문자가 최종적으로 알고 싶은 결과가 속한 범주를 고른다
- 서로 다른 질문이 둘 이상이면 이 순서로 하나를 고른다: CALC > LEAVE > ALLOWANCE > ATTENDANCE > OUT_OF_SCOPE"""

PERSONAL_GUIDE = """[personal: 개인 사정]
규정이나 계산으로는 답할 수 없고, 질문자의 생활 형편을 사람이 듣고 판단하거나 상담해야 하는 질문이면 true다.
예: 과정을 계속할지 고민함, 건강이나 가족 문제로 오랫동안 수업에 나오기 어려움, 생활 형편 때문에 도움을 구함.
아래는 자기 이야기여도 규정이나 계산으로 답할 수 있으므로 false다.
- 자기 출석·결석·지각 숫자로 출석률, 장려금, 제적 여부를 묻는 질문
- 자기 고용형태(아르바이트, 프리랜서, 취업 등)로 장려금을 받을 수 있는지 묻는 질문
- 경조사나 질병 공가가 며칠인지, 무슨 서류가 필요한지 묻는 질문(가족 일이어도)"""

CONFIDENCE_GUIDE = """[confidence: 확신도 0~1]
질문만 보고는 무엇을 묻는지 알 수 없으면 0.5 미만으로 적는다. 예: 앞 대화를 가리키는 말이 있는데 그 대상을 알 수 없음, 한두 단어뿐이라 무엇을 묻는지 정할 수 없음.
두 범주에 똑같이 걸쳐 하나를 고르기 어려워도 0.5 미만이다. 범주가 분명하면 0.8 이상으로 적는다.
단, 자기 결과를 계산해 달라는 질문(CALC)은 숫자나 앞 대화가 빠져 있어도 범주가 분명하면 확신도를 낮추지 않는다. 빠진 숫자는 다음 단계에서 되묻는다."""

ROUTE_GUIDE = "\n\n".join([CATEGORY_GUIDE, PERSONAL_GUIDE, CONFIDENCE_GUIDE])

ESCALATE_MESSAGE = "정확한 안내를 위해 운영 매니저에게 연결해 드릴게요. 디스코드 DM으로 운영 매니저가 답변드립니다."
GUIDE_MESSAGE = ("이 챗봇은 3기 운영 관련 질문(출결·일정, 출석 계산, 공가·휴가, 장려금·카드·고용형태)에만 답할 수 있어요. "
                 "수업 내용 같은 학습 문의는 퍼실리테이터에게, 국민취업지원제도는 고용센터에, "
                 "다른 기수 모집은 과정 홈페이지에서 확인해 주세요. LMS·ZEP·Claude 같은 도구 사용법은 노션의 도구 안내 페이지를 봐 주세요. "
                 "운영 관련 질문이 있으면 구체적으로 적어 주세요.")


def prompt_texts():
    """누수 검사용: 라우터와 처리 노드에 들어가는 기준 글 전부(규정 문서 발췌는 빼고)."""
    schemas = [json.dumps(m.model_json_schema(), ensure_ascii=False) for m in (RouteDecision, DocAnswer, CalcNumbers)]
    return ([ROUTE_GUIDE, DOC_ANSWER_GUIDE, CALC_EXTRACT_GUIDE, ESCALATE_MESSAGE, GUIDE_MESSAGE]
            + [c["description"] for c in CHOICES + PERSONAL_CHOICES] + schemas)


# ───────────────────────── 3-1. 규칙 라우터 (베이스라인) ─────────────────────────
# 위에서부터 처음 걸린 규칙을 쓴다. 순서가 곧 여러 범주가 섞일 때의 우선순위다.
# 키워드는 규정 문서(data/manual.md)에 나오는 낱말만 쓴다. 평가셋을 쓴 사람이 규칙도 쓰므로,
# 평가셋 질문에서 낱말을 가져오면 베이스라인 점수가 부풀려지기 때문이다. evaluate.py가 실행 전에 검사한다.
# 예외(RULE_TERMS_ALLOWED): 평가셋을 만들기 전에 정한 줄임말과 인텐트 문서의 개인 사정 정의어.

CALC_RULES = [  # 낱말이 아니라 "자기 숫자 + 출결 낱말" 같은 모양을 본다
    r"(결석|지각|조퇴|외출|출석|공가|휴가)\s*\d",               # "결석2", "지각 3"
    r"\d+\s*(일|번|회)\s*(이|인데|했|됐|나왔|빠졌|째)",           # "10일인데", "6번 했는데"
    r"\d\s*단위\s*기간.*(결석|지각|출석|빠|나왔)",
    r"(저|제가|나)\s*(는\s*)?제적|제적\s*(돼|되나|될까)",
    r"(몇\s*(번|일)|며칠)\s*더\s*(빠|결석)|더\s*빠져",
    r"(내|제)\s*출석률|출석률\s*(몇|얼마)|계산해",
]
WORD_RULES = [  # (낱말 목록, 범주)
    ("공가|휴가|출석\\s*인정|예비군|민방위|징병|결혼|사망|출산|질병|입원|진료|진단서|처방전|면접|입사\\s*시험|자격\\s*시험|응시|해커톤|경진\\s*대회|공민권|선거|증빙", "LEAVE"),
    ("장려금|수당|훈련비|국취제|국민\\s*취업|실업\\s*급여|구직\\s*급여|청년\\s*수당|구직\\s*활동|알바|아르바이트|프리랜서|특수\\s*고용|사업자|근로|취업|고용\\s*형태|고용\\s*보험|4대\\s*보험|산재|내배카|내일\\s*배움|카드|한도|잔액|계좌|만족도|장학금|재학생|대학|휴학|연회비|수강\\s*철회", "ALLOWANCE"),
    ("출석|출결|입실|퇴실|QR|지각|조퇴|외출|결석|수료|졸업|제적|오프라인|온라인|휴강|연휴|성탄절|신정|삼일절|일정|장소|녹화본|카메라|마이크|카페|경고|옐로카드|레드카드|ZEP|HRD", "ATTENDANCE"),
]
RULES = [(p, "CALC") for p in CALC_RULES] + WORD_RULES
PERSONAL_RULE = "그만두|그만둘|중도\\s*탈락|건강|가족\\s*문제|가족\\s*사정"
RULE_TERMS_ALLOWED = {
    "국취제": "줄임말(learningmen 관찰, 평가셋 전)", "내배카": "줄임말(learningmen 관찰, 평가셋 전)",
    "알바": "줄임말", "건강": "인텐트 문서 개인 사정 정의", "그만두": "인텐트 문서 개인 사정 정의", "그만둘": "인텐트 문서 개인 사정 정의",
    "가족문제": "인텐트 문서 개인 사정 정의", "가족사정": "인텐트 문서 개인 사정 정의",
}


def rule_terms():
    """검사용: 낱말 규칙의 낱말 목록(공백 패턴 제거)."""
    pats = [p for p, _ in WORD_RULES] + [PERSONAL_RULE]
    return sorted({w.replace("\\s*", "") for p in pats for w in p.split("|")})


def rule_classify(state: AgentState) -> dict:
    q = state["question"]
    personal = bool(re.search(PERSONAL_RULE, q))
    done = {"decided_by": "rule", "calls": []}
    for pattern, route in RULES:
        if re.search(pattern, q, re.IGNORECASE):
            return {"route": route, "confidence": 0.8, "personal": personal, "reason": f"키워드 규칙: {pattern[:30]}", **done}
    return {"route": "OUT_OF_SCOPE", "confidence": 0.6, "personal": personal, "reason": "걸리는 키워드가 없음", **done}


# ───────────────────────── 3-2. LLM 라우터 (구조화된 출력) ─────────────────────────

class RouteDecision(BaseModel):
    reason: str = Field(description="질문자가 최종적으로 알고 싶은 것이 무엇인지 한 문장으로 쓴 근거")
    route: Literal["ATTENDANCE", "CALC", "LEAVE", "ALLOWANCE", "OUT_OF_SCOPE"]
    personal: bool = Field(description="개인 사정이 걸려 사람이 판단해야 하는 질문인가")
    confidence: float = Field(ge=0, le=1, description="확신도. 무엇을 묻는지 알 수 없거나 두 범주 사이에서 애매하면 0.5 미만")


def llm_classify(state: AgentState) -> dict:
    r = client().responses.parse(
        model=MODEL,
        input=[{"role": "system", "content": ROUTE_GUIDE},
               {"role": "user", "content": f"수강생 질문: {state['question']}"}],
        text_format=RouteDecision,
    )
    d = r.output_parsed
    done = {"decided_by": "llm", "calls": ["llm"]}
    if d is None:  # 모델이 답하지 않으면 사람에게 넘어가도록
        return {"route": "OUT_OF_SCOPE", "confidence": 0.0, "personal": False, "reason": "모델이 답하지 않음", **done}
    return {"route": d.route, "confidence": d.confidence, "personal": d.personal, "reason": d.reason, **done}


# ───────────────────────── 3-3. Decisions API 라우터 ─────────────────────────

CHOICES = [
    {"value": "ATTENDANCE", "description": "출결·일정: 출석 체크, 지각·조퇴·외출·결석 기준, 수료·졸업·제적 기준, 수업 일정·휴강일·장소"},
    {"value": "CALC", "description": "내 출석 계산: 자기 출석·결석·지각 일수로 자기 출석률, 장려금, 제적 여부, 더 빠져도 되는 일수를 알고 싶음"},
    {"value": "LEAVE", "description": "공가·휴가: 출석 인정 사유, 인정 일수, 증빙 서류, 신청 기한, 휴가 규칙"},
    {"value": "ALLOWANCE", "description": "장려금·카드·고용형태: 장려금·특별수당 금액과 조건, 중복 수급, 아르바이트·취업과 장려금, 내일배움카드"},
    {"value": "OUT_OF_SCOPE", "description": "범위 밖: 수업 내용, 국민취업지원제도 자체, 다른 기수 모집, 무관한 제도, 도구 사용법, 잡담"},
]
PERSONAL_CHOICES = [
    {"value": "yes", "description": "생활 형편(건강·가족·경제·그만둘 고민)을 사람이 듣고 판단하거나 상담해야 함"},
    {"value": "no", "description": "규정이나 계산으로 답할 수 있음(자기 출석 숫자, 자기 고용형태, 공가 일수를 묻는 질문 포함)"},
]


def decide(question: str) -> list:
    r = client().decisions.create(
        model=DECISION_MODEL,
        input=question,
        questions=[
            {"type": "choice", "name": "route", "instructions": CATEGORY_GUIDE, "choices": CHOICES},
            {"type": "choice", "name": "personal", "instructions": PERSONAL_GUIDE, "choices": PERSONAL_CHOICES},
        ],
    )
    return {a.name: a for a in r.answers}  # 이름별: .type, .choice, .confidence, .probabilities


def decision_classify(state: AgentState) -> dict:
    answers = decide(state["question"])
    route_a, personal_a = answers["route"], answers["personal"]
    done = {"decided_by": "decisions", "calls": ["decisions"]}
    if route_a.type == "refusal":
        return {"route": "OUT_OF_SCOPE", "confidence": 0.0, "personal": False, "reason": "모델이 고르지 않음", **done}
    personal = personal_a.type != "refusal" and personal_a.choice == "yes"
    return {"route": route_a.choice, "confidence": route_a.confidence, "personal": personal,
            "reason": "선택지 중 확률이 가장 높음", **done}


# ───────────────────────── 3-4. 섞는 라우터 ─────────────────────────
# 한 라우터가 먼저 판단하고, 그 라우터가 약한 질문만 다른 라우터에 넘긴다.
# 넘기는 기준(HANDOFF)은 저장된 dev 결과로 미리 계산해 정했다(2026-12-23, results/router_tuning.md).
HANDOFF = {
    "decisions_llm": 0.8,  # Decisions 확신도가 이보다 낮으면 LLM에. 0.5~0.7은 LLM 단독과 같고 0.8부터 애매한 질문 1건을 더 잡는다
    "llm_check": 0.9,      # LLM 확신도가 이보다 낮으면 Decisions에도 묻는다. LLM 확신도는 대부분 0.9 이상이다
}


def rule_matches(q: str) -> set:
    return {route for pattern, route in RULES if re.search(pattern, q, re.IGNORECASE)}


def rule_llm_classify(state: AgentState) -> dict:
    """① 규칙 → LLM: 규칙이 한 범주에만 걸리고 개인 사정 낱말이 없으면 규칙으로 정한다. 나머지는 LLM."""
    q = state["question"]
    cats = rule_matches(q)
    if len(cats) == 1 and not re.search(PERSONAL_RULE, q):
        return {"route": next(iter(cats)), "confidence": 0.8, "personal": False,
                "reason": "키워드 규칙이 한 범주에만 걸림", "decided_by": "rule", "calls": []}
    return llm_classify(state)


def decisions_llm_classify(state: AgentState) -> dict:
    """② Decisions → LLM: Decisions 확신도가 낮은 질문만 LLM이 다시 판단한다. 개인 사정은 둘 중 하나라도 '예'면 넘긴다."""
    d = decision_classify(state)
    if d["confidence"] >= HANDOFF["decisions_llm"]:
        return d
    l = llm_classify(state)
    return {**l, "personal": l["personal"] or d["personal"], "calls": d["calls"] + l["calls"]}


def llm_personal_classify(state: AgentState) -> dict:
    """③ LLM 범주 + Decisions 개인 사정 (에이전트에 쓰는 라우터).
    범주·확신도·이유는 LLM의 답을 쓰고, Decisions API의 범주 답은 버린다.
    개인 사정은 LLM과 Decisions API에 같이 물어 하나라도 '예'면 넘긴다."""
    with ThreadPoolExecutor(2) as pool:  # 두 호출은 서로 기다릴 필요가 없어 동시에 보낸다
        fl, fd = pool.submit(llm_classify, state), pool.submit(decision_classify, state)
        l, d = fl.result(), fd.result()
    return {**l, "personal": l["personal"] or d["personal"], "calls": l["calls"] + d["calls"]}


def llm_check_classify(state: AgentState) -> dict:
    """④ LLM → Decisions 교차 확인: LLM 확신도가 낮아 실행마다 흔들리기 쉬운 질문만 Decisions에 다시 묻는다.
    두 범주가 다르면 확신도를 0으로 내려 사람에게(LOW_CONFIDENCE) 넘긴다."""
    l = llm_classify(state)
    if l["confidence"] >= HANDOFF["llm_check"]:
        return l
    d = decision_classify(state)
    out = {**l, "personal": l["personal"] or d["personal"], "calls": l["calls"] + d["calls"]}
    if d["route"] != l["route"]:
        out.update(confidence=0.0, decided_by="disagree",
                   reason=f"두 라우터 의견이 다름(LLM {l['route']} / Decisions {d['route']}). {l['reason']}")
    else:
        out["decided_by"] = "llm=decisions"
    return out


# ───────────────────────── gate: 넘길지 정하기 ─────────────────────────

def make_gate(threshold: float):
    """확신도 기준은 라우터마다 뜻이 달라서 라우터별로 따로 준다."""
    def gate(state: AgentState) -> dict:
        if state["confidence"] < threshold:
            return {"action": "ESCALATE", "escalate_reason": "LOW_CONFIDENCE", "message": ESCALATE_MESSAGE}
        # 개인 사정을 범위 밖보다 먼저 본다. 힘들어하는 수강생이 범주를 못 찾았다고 정해진 안내 문구를 받으면 안 된다
        if state.get("personal"):
            return {"action": "ESCALATE", "escalate_reason": "PERSONAL", "message": ESCALATE_MESSAGE}
        if state["route"] == "OUT_OF_SCOPE":
            return {"action": "GUIDE", "escalate_reason": None, "message": GUIDE_MESSAGE}
        return {"action": "HANDLE", "escalate_reason": None, "message": None}
    return gate


ROUTERS = {"rule": rule_classify, "llm": llm_classify, "decisions": decision_classify,
           "rule_llm": rule_llm_classify, "decisions_llm": decisions_llm_classify,
           "llm_personal": llm_personal_classify, "llm_check": llm_check_classify}
# 조정용(dev)에서 정했다(2026-12-23).
# llm: 확신도가 0.84~0.99에 몰려 0.3~0.8 어디에 둬도 같다 → 어제와 같은 0.5
# decisions: 다중의도·경계 질문에서 0.4대로 내려가 0.5면 처리해야 할 질문 5건을 넘긴다 → 0.2
# 섞는 라우터: 마지막에 범주를 정하는 쪽이 LLM이거나 확신도 0.8 이상인 Decisions라 LLM과 같은 0.5
THRESHOLDS = {"rule": 0.5, "llm": 0.5, "decisions": 0.2,
              "rule_llm": 0.5, "decisions_llm": 0.5, "llm_personal": 0.5, "llm_check": 0.5}

# 에이전트에 쓰는 라우터(2026-12-23 확정). dev gate 0.979로 ②와 같았고,
# dev에 맞춘 넘김 기준값이 없고 모든 질문에 LLM의 이유 문장이 남아서 ②보다 이것을 골랐다.
# ② decisions_llm은 holdout에서 비교용으로만 같이 채점한다(고르는 데는 쓰지 않음).
DEFAULT_ROUTER = "llm_personal"
COMPARE_ROUTER = "decisions_llm"


# ───────────────────────── 4-1. 문서 범주: 그 범주의 규정 장만 읽고 답하기 ─────────────────────────
# 규정 문서 전체를 넣지 않는다. 0장(과정 기본 정보)은 세 범주가 같이 읽고, 나머지는 범주에 연결한 장만 읽는다.

MANUAL = ROOT / "data" / "manual.md"
CHAPTERS = {"ATTENDANCE": ["1", "2", "3"],      # 일정과 장소 / 출석 체크와 지각·조퇴·외출 / 수료·졸업·제적
            "LEAVE": ["4", "5"],                 # 공가(출석인정) / 휴가
            "ALLOWANCE": ["6", "7", "8", "9"]}   # 장려금과 특별수당 / 못 받는 경우 / 고용형태 / 내일배움카드
COMMON_CHAPTERS = ["0"]


@lru_cache(maxsize=1)
def manual_parts() -> dict:
    """manual.md를 '## N.' 제목으로 나눈다. 키: 'preface'와 장 번호."""
    parts, key, buf = {}, "preface", []
    for line in MANUAL.read_text(encoding="utf-8").splitlines():
        m = re.match(r"## (\d+)\.", line)
        if m:
            parts[key] = "\n".join(buf).strip()
            key, buf = m.group(1), []
        buf.append(line)
    parts[key] = "\n".join(buf).strip()
    return parts


def build_context(category: str) -> tuple:
    parts = manual_parts()
    chapters = COMMON_CHAPTERS + CHAPTERS[category]
    return chapters, "\n\n".join([parts["preface"]] + [parts[c] for c in chapters])


DOC_ANSWER_GUIDE = """너는 KDT 'AI 에이전트 서비스 개발자 과정' 3기 수강생의 운영 질문에 답하는 상담원이다.
아래 [규정 발췌]만 근거로 답한다. 발췌에는 이 질문의 범주에 해당하는 장만 들어 있다.

[근거]
- 발췌에 있는 내용만 쓴다. 날짜·시각·금액·일수는 발췌에 적힌 값을 그대로 쓴다. 발췌 밖의 일반 상식이나 다른 기관의 규정으로 채우지 않는다.
- 먼저 citations에 답의 근거가 되는 발췌 문장을 장·소제목과 함께 고치지 않고 옮긴다.
- 질문에 대한 답이 발췌에 없거나 짐작해야만 답할 수 있으면 has_evidence를 false로 하고, answer에는 규정에서 확인되지 않는다고만 짧게 쓴다.

[질문이 여러 개일 때]
- 이 범주의 질문에 답하고, has_evidence는 이 범주의 질문을 기준으로 정한다.
- 수업 내용(개념·코드·과제)을 묻는 부분은 퍼실리테이터에게 물어보라고만 안내한다.
- 다른 운영 질문이 섞여 있는데 발췌에 답이 없으면 그 질문은 따로 한 번 더 물어봐 달라고 안내한다.

[답의 범위]
- 질문에 바로 답한 뒤, 같은 규정 항목에 질문과 직접 이어지는 조건(상한, 예외, 함께 지켜야 하는 기준, 금액이 그렇게 나오는 이유)이 있으면 한두 문장으로 덧붙인다.
- 질문과 관계없는 규정은 덧붙이지 않는다.

[문체]
- 존댓말로 2~5문장. 결론을 먼저 쓴다."""


class Citation(BaseModel):
    section: str = Field(description="인용한 규정의 장 번호와 소제목")
    quote: str = Field(description="규정 발췌에서 고치지 않고 그대로 옮긴 문장")


class DocAnswer(BaseModel):
    citations: list[Citation] = Field(description="답의 근거가 되는 발췌 문장. 근거가 없으면 빈 목록")
    has_evidence: bool = Field(description="질문에 대한 답이 규정 발췌에 있으면 true, 없어서 짐작해야 하면 false")
    answer: str = Field(description="수강생에게 보낼 답변")


def _norm(text: str) -> str:
    """인용 확인용: 줄 앞 목록 기호(-, 1.), 표 칸 구분선, 꼬리표 [..], 강조 표시, 공백을 지운다."""
    text = re.sub(r"(?m)^\s*(?:[-*]|\d+\.)\s+", "", text)
    return re.sub(r"\[[^\]]*\]|[*|]|\s", "", text)


def quote_found(quote: str, context: str) -> bool:
    """인용문이 발췌에 실제로 있나. 모델이 '…'로 줄였으면 조각마다 확인한다."""
    pieces = [p for p in re.split(r"…|\.\.\.", quote) if _norm(p)]
    ctx = _norm(context)
    return bool(pieces) and all(_norm(p) in ctx for p in pieces)


def doc_answer(state: AgentState) -> dict:
    chapters, context = build_context(state["route"])
    r = client().responses.parse(
        model=ANSWER_MODEL,
        input=[{"role": "system", "content": f"{DOC_ANSWER_GUIDE}\n\n[질문 범주] {CATEGORY_KO[state['route']]}\n\n[규정 발췌]\n{context}"},
               {"role": "user", "content": state["question"]}],
        text_format=DocAnswer,
    )
    d = r.output_parsed
    calls = state.get("calls", []) + ["answer_llm"]
    if d is None:  # 답을 만들지 못하면 근거 없음으로 보고 사람에게
        return {"chapters": chapters, "has_evidence": False, "answer": "", "citations": [],
                "escalate_reason": "NO_EVIDENCE", "calls": calls}
    cites = [{"section": c.section, "quote": c.quote, "found": quote_found(c.quote, context)} for c in d.citations]
    out = {"chapters": chapters, "has_evidence": d.has_evidence, "answer": d.answer, "citations": cites, "calls": calls}
    if not d.has_evidence:
        out["escalate_reason"] = "NO_EVIDENCE"
    return out


# ───────────────────────── 4-2. 내 출석 계산: 숫자 뽑기 → 되묻기 / 계산 함수 ─────────────────────────
# LLM은 숫자만 뽑고 계산하지 않는다. 계산은 파이썬 함수가 한다(그래프가 직접 부른다).
# 평가셋 정답은 scripts/split_evalset.py의 검산기로 따로 계산해 두었다. 이 함수는 그것을 가져다 쓰지 않는다.

CALC_EXTRACT_GUIDE = """너는 수강생 질문에서 출석 계산에 필요한 숫자만 뽑는다. 계산하거나 답하지 않는다.
- scope: 한 단위기간(1~6)의 출석률·장려금·제적을 물으면 unit, 과정 전체의 누적 결석으로 수료·제적을 물으면 total, 질문만으로 알 수 없으면 unknown
- 질문에 적힌 숫자만 옮긴다. 적혀 있지 않은 값은 null로 둔다. 짐작하거나 기본값을 넣지 않는다.
- '~만 했다'처럼 다른 값이 0이라는 것이 문장으로 분명할 때만 그 값에 0을 넣는다.
- 단위기간 번호가 적혀 있지 않으면('이번', '지난' 등) unit은 null이다.
- '아까 말한 것', '그거'처럼 앞 대화를 가리키는 값은 알 수 없으므로 null이다.
- other_question: 출석 계산 말고 다른 질문도 함께 있으면 true"""


class CalcNumbers(BaseModel):
    scope: Literal["unit", "total", "unknown"] = Field(description="한 단위기간 질문이면 unit, 과정 전체 누적이면 total")
    unit: Optional[int] = Field(description="몇 번째 단위기간인지(1~6). 번호가 없으면 null")
    attended: Optional[int] = Field(description="그 단위기간에 출석한(나온) 일수")
    recognized: Optional[int] = Field(description="공가 등 출석으로 인정받은 일수")
    absent: Optional[int] = Field(description="그 단위기간의 결석 일수")
    late: Optional[int] = Field(description="지각·조퇴·외출 횟수를 모두 더한 값")
    total_absent: Optional[int] = Field(description="과정 전체 누적 결석 일수")
    other_question: bool = Field(description="출석 계산 말고 다른 질문도 함께 있는가")


@lru_cache(maxsize=1)
def schedule() -> dict:
    return json.loads((ROOT / "data" / "schedule.json").read_text(encoding="utf-8"))


def half_up(x: float, digits: int = 0) -> float:
    """사사오입. 파이썬 round()는 0.5를 짝수 쪽으로 보내서 쓰지 않는다."""
    return float(Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def missing_items(n: dict) -> list:
    """계산에 꼭 필요한데 빠진 항목. 비어 있으면 계산할 수 있다."""
    if n["scope"] == "total":
        return [] if n.get("total_absent") is not None else ["지금까지 과정 전체 누적 결석 일수"]
    units = {u["no"]: u["days"] for u in schedule()["units"]}
    miss = []
    if n.get("unit") not in units:
        miss.append("몇 번째 단위기간인지(1~6)")
    if n.get("attended") is None and n.get("absent") is None:
        miss.append("그 단위기간의 출석 일수 또는 결석 일수")
    elif n.get("unit") in units and (n.get("attended") or 0) + (n.get("recognized") or 0) > units[n["unit"]]:
        miss.append(f"출석 일수 다시 확인(그 단위기간 훈련일은 {units[n['unit']]}일)")
    return miss


def attendance_calc(n: dict) -> dict:
    """출석 계산 도구. 결석 = 결석일 + 지각·조퇴·외출 3번당 1일. 제적은 기준 일수 '이상'이면 해당."""
    sch = schedule()
    r = sch["rules"]

    def dropout(remaining: int) -> str:
        if remaining <= 0:
            return "reached"
        return "risk" if remaining <= r["dropout_risk_remaining_days"] else "safe"

    if n["scope"] == "total":
        threshold = int(half_up(sch["course"]["total_days"] * r["total_dropout_absence_ratio"]))
        absences = n["total_absent"]
        remaining = threshold - absences
        return {"scope": "total", "absences": absences, "total_threshold": threshold, "remaining": remaining,
                "safe_more": max(remaining - 1, 0), "dropout": dropout(remaining)}

    days = {u["no"]: u["days"] for u in sch["units"]}[n["unit"]]
    late = n.get("late") or 0
    late_as_absence = late // r["late_early_out_per_absence"]
    if n.get("attended") is not None:
        recognized = n.get("recognized") or 0
        credited = n["attended"] + recognized - late_as_absence
        absences = days - credited
    else:
        absences = n["absent"] + late_as_absence
        credited = days - absences
    rate = half_up(credited / days * 100, 1)
    paid_days = min(credited, r["max_paid_days_per_unit"]) if rate >= r["attendance_rate_min_for_allowance"] else 0
    threshold = int(half_up(days * r["unit_dropout_absence_ratio"]))
    remaining = threshold - absences
    return {"scope": "unit", "unit": n["unit"], "days": days, "late": late, "late_as_absence": late_as_absence,
            "absences": absences, "credited": credited, "rate": rate, "paid_days": paid_days,
            "allowance": paid_days * (r["allowance_per_day"] + r["special_allowance_per_day"]),
            "unit_threshold": threshold, "remaining": remaining,
            "safe_more": max(remaining - 1, 0), "dropout": dropout(remaining)}


def calc_lines(res: dict, n: dict) -> list:
    """계산 결과를 문장으로. 숫자가 바뀌지 않도록 LLM 없이 틀에 채운다."""
    if res["scope"] == "total":
        lines = [f"과정 전체 누적 결석 {res['absences']}일로 계산했습니다.",
                 f"제적 기준은 전체 훈련일의 20% 이상인 결석 {res['total_threshold']}일입니다."]
    else:
        lines = [f"{res['unit']}단위기간(훈련일 {res['days']}일) 기준으로 계산했습니다."]
        if res["late"]:
            lines.append(f"지각·조퇴·외출 {res['late']}번은 결석 {res['late_as_absence']}일로 쳐서, "
                         f"결석 {res['absences']}일로 계산했습니다(3번 = 결석 1일).")
        else:
            lines.append(f"결석 {res['absences']}일로 계산했습니다.")
        assumed = [name for key, name in (("late", "지각·조퇴·외출"), ("recognized", "공가 등 출석인정"))
                   if n.get(key) is None and (key == "late" or n.get("attended") is not None)]
        if assumed:
            lines.append(f"({'·'.join(assumed)}은 말씀하지 않으셔서 없다고 보고 계산했습니다.)")
        lines.append(f"출석 인정 {res['credited']}일, 출석률 {res['rate']:.1f}%입니다.")
        if res["allowance"]:
            lines.append(f"예상 장려금은 {res['allowance'] // 10000}만원({res['paid_days']}일분 × 하루 2만원)입니다.")
        else:
            lines.append("출석률이 80% 미만이라 이 단위기간 장려금은 없습니다.")
        lines.append(f"이 단위기간 제적 기준은 결석 {res['unit_threshold']}일입니다.")
    threshold = res.get("unit_threshold", res.get("total_threshold"))
    if res["dropout"] == "reached":
        lines.append("지금 결석 일수가 이미 제적 기준에 해당합니다.")
    elif res["dropout"] == "risk":
        lines.append(f"{res['remaining']}일 더 결석하면 결석 {threshold}일이 되어 제적됩니다.")
    else:
        lines.append(f"앞으로 {res['safe_more']}일까지는 더 결석해도 제적되지 않습니다.")
    return lines


def calc_extract(state: AgentState) -> dict:
    r = client().responses.parse(
        model=MODEL,
        input=[{"role": "system", "content": CALC_EXTRACT_GUIDE}, {"role": "user", "content": state["question"]}],
        text_format=CalcNumbers,
    )
    calls = state.get("calls", []) + ["extract_llm"]
    n = r.output_parsed.model_dump() if r.output_parsed else {"scope": "unknown", "other_question": False}
    if n["scope"] == "total" and n.get("total_absent") is None and n.get("unit") is None and n.get("absent") is not None:
        n["total_absent"] = n["absent"]  # 전체 기준 질문인데 '결석' 칸에 적은 경우
    return {"calc_input": n, "missing": missing_items(n), "calls": calls}


def calc_tool(state: AgentState) -> dict:
    n = state["calc_input"]
    res = attendance_calc(n)
    lines = calc_lines(res, n)
    if res["scope"] == "unit" and res["allowance"]:
        lines.append("실제 금액은 기관이 보내는 개별 문자로 확인해 주세요.")
    if n.get("other_question"):
        lines.append("함께 물어보신 다른 질문은 따로 한 번 더 물어봐 주세요.")
    out = {"calc_result": res, "answer": "\n".join(lines)}
    if res["dropout"] in ("risk", "reached"):  # 제적 위험은 계산을 먼저 돌린 뒤 판단해 넘긴다
        out["escalate_reason"] = "DROPOUT_RISK"
    return out


# ───────────────────────── 4-3. 끝내는 노드: 답변 / 되묻기 / 넘기기 / 안내 ─────────────────────────

def finish_answer(state: AgentState) -> dict:
    return {"final_action": "ANSWER", "message": state["answer"]}


def finish_ask(state: AgentState) -> dict:
    n = state["calc_input"]
    items = list(state["missing"])
    if n.get("scope") != "total" and n.get("late") is None:
        items.append("지각·조퇴·외출 횟수(없으면 0)")
    if n.get("scope") == "unknown":
        items.append("과정 전체 기준이 궁금하시면 지금까지의 누적 결석 일수")
    can = "제적 기준까지 남은 결석 일수를" if n.get("scope") == "total" else "출석률, 예상 장려금, 제적 기준까지 남은 결석 일수를"
    msg = "계산하려면 다음을 알려 주세요.\n" + "\n".join(f"- {i}" for i in items) + f"\n알려 주시면 {can} 계산해 드릴게요."
    return {"final_action": "ASK", "message": msg}


ESCALATE_PREFIX = {
    "LOW_CONFIDENCE": "어떤 내용을 물으시는지 정확히 알기 어려워요.",
    "PERSONAL": "개인 사정이 걸린 일은 사람이 직접 듣고 안내하는 것이 좋겠어요.",
    "NO_EVIDENCE": "운영 규정에서 확인되지 않는 내용이라 답을 지어내지 않을게요.",
    "DROPOUT_RISK": "제적 기준에 가까워 운영 매니저가 직접 확인해야 해요.",
    "DROPOUT_REACHED": "제적 기준에 해당해 운영 매니저가 직접 확인해야 해요.",
}


def finish_escalate(state: AgentState) -> dict:
    """사람에게 넘기는 유일한 경로. 실제 서비스라면 여기서 매니저에게 알림을 보낸다."""
    reason = state.get("escalate_reason") or "LOW_CONFIDENCE"
    head = state["answer"] + "\n" if reason == "DROPOUT_RISK" else ""  # 계산 결과는 같이 보여 준다
    reached = reason == "DROPOUT_RISK" and (state.get("calc_result") or {}).get("dropout") == "reached"
    handoff = {"reason": reason, "question": state["question"], "route": state.get("route"),
               "confidence": state.get("confidence"), "router_reason": state.get("reason"),
               "draft_answer": state.get("answer"), "calc_result": state.get("calc_result")}
    return {"final_action": "ESCALATE", "escalate_reason": reason,
            "message": f"{head}{ESCALATE_PREFIX['DROPOUT_REACHED' if reached else reason]} {ESCALATE_MESSAGE}",
            "handoff": handoff}


def finish_guide(state: AgentState) -> dict:
    return {"final_action": "GUIDE", "message": GUIDE_MESSAGE}


def after_gate(state: AgentState) -> str:
    if state["action"] == "ESCALATE":
        return "escalate"
    if state["action"] == "GUIDE":
        return "guide"
    return "calc_extract" if state["route"] == "CALC" else "doc_answer"


def build(router: str = DEFAULT_ROUTER, threshold: Optional[float] = None, process: bool = True):
    """classify만 바꿔 끼울 수 있는 그래프. process=False면 3단계(라우터+gate)까지만 만든다(라우터 채점용)."""
    g = StateGraph(AgentState)
    g.add_node("classify", ROUTERS[router])
    g.add_node("gate", make_gate(THRESHOLDS[router] if threshold is None else threshold))
    g.add_edge(START, "classify")
    g.add_edge("classify", "gate")
    if not process:
        g.add_edge("gate", END)
        return g.compile()

    for name, fn in [("doc_answer", doc_answer), ("calc_extract", calc_extract), ("calc_tool", calc_tool),
                     ("answer", finish_answer), ("ask", finish_ask), ("escalate", finish_escalate), ("guide", finish_guide)]:
        g.add_node(name, fn)
    g.add_conditional_edges("gate", after_gate, ["escalate", "guide", "doc_answer", "calc_extract"])
    g.add_conditional_edges("doc_answer", lambda s: "answer" if s["has_evidence"] else "escalate", ["answer", "escalate"])
    g.add_conditional_edges("calc_extract", lambda s: "ask" if s["missing"] else "calc_tool", ["ask", "calc_tool"])
    g.add_conditional_edges("calc_tool", lambda s: "escalate" if s.get("escalate_reason") == "DROPOUT_RISK" else "answer",
                            ["escalate", "answer"])
    for name in ("answer", "ask", "escalate", "guide"):
        g.add_edge(name, END)
    return g.compile()
