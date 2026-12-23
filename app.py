"""6단계 데모 화면. 질문을 넣으면 agent.py의 전체 그래프(분류 → 넘기기 판단 → 범주별 처리)를 한 번 돌리고,
답과 함께 고른 범주, 확신도, 넘기기 여부, 처리에 쓴 근거를 보여 준다.

실행:  python -m streamlit run app.py --server.address localhost
주소에 ?q=질문 을 붙이면 그 질문으로 바로 실행한다(캡처용).
API 키는 프로젝트 폴더의 .env(OPENAI_API_KEY=...)나, 웹에 올렸을 때는 Streamlit Secrets에서 읽는다.
화면과 코드에 키를 적지 않는다.

잠금: 웹 데모는 운영자의 API 키를 쓰므로 비밀번호(DEMO_PASSWORD)를 넣어야 질문을 보낼 수 있다.
- 비밀번호가 설정돼 있으면 어디서 접속하든 묻는다. 한 번 접속에 보낼 수 있는 질문은 DEMO_MAX_QUESTIONS개(기본 20)다.
- 비밀번호가 없으면 내 컴퓨터(localhost)에서만 열린다. 다른 주소로 접속하면 막는다(설정을 빠뜨려도 열리지 않게).
"""
import hmac
import os
import re
import time

import pandas as pd
import streamlit as st

import agent

ROUTER = agent.DEFAULT_ROUTER
THRESHOLD = agent.THRESHOLDS[ROUTER]


def secret(name: str) -> str:
    """환경 변수(.env 포함)를 먼저 보고, 없으면 Streamlit Secrets(웹에 올린 경우)를 본다."""
    value = os.environ.get(name, "")
    if value:
        return value
    try:
        return str(st.secrets.get(name, "") or "")
    except Exception:  # 내 컴퓨터에는 secrets.toml이 없다
        return ""


def from_localhost() -> bool:
    """브라우저가 이 컴퓨터 주소(localhost)로 접속했는지."""
    host = (st.context.headers.get("host") or "").strip().lower()
    host = host[1:host.find("]")] if host.startswith("[") else host.split(":")[0]  # 포트를 뗀다. [::1]:8501 → ::1
    return host in ("localhost", "127.0.0.1", "::1")


if not os.environ.get("OPENAI_API_KEY") and secret("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = secret("OPENAI_API_KEY")  # agent.client()가 처음 쓸 때 읽는다
PASSWORD = secret("DEMO_PASSWORD")
try:
    MAX_QUESTIONS = max(1, int(secret("DEMO_MAX_QUESTIONS") or 20))
except ValueError:
    MAX_QUESTIONS = 20
LIMITED = bool(PASSWORD)  # 비밀번호를 건 데모만 질문 수를 센다

# 평가셋에 없는 질문으로 새로 썼다(평가 결과와 섞이지 않게).
EXAMPLES = {
    "출결·일정": "자리를 잠깐 비웠다가 30분 뒤에 돌아오면 문제가 되나요?",
    "공가·휴가": "입사 면접 보러 가는 날도 공가 되나요? 어떤 서류를 내야 해요?",
    "장려금": "장려금 신청하고 나서 실제로 통장에 들어오기까지 얼마나 걸려요?",
    "내 출석 계산": "3단위기간에 결석 2일이랑 조퇴 4번 했어요. 장려금 얼마 나와요?",
    "계산 · 숫자 빠짐": "결석 3일 했는데 장려금 나와요?",
    "계산 · 제적 위험": "2단위기간에 결석 8일, 지각 3번이에요. 저 제적되나요?",
    "넘김 · 개인 사정": "가족 일로 다음 주부터 2주 정도 못 나올 것 같아요. 어떻게 해야 하나요?",
    "넘김 · 애매함": "그때 낸 거 처리됐어요?",
    "넘김 · 규정에 없음": "가산 강의장 근처에 주차할 곳 있어요?",
    "범위 밖": "LangGraph에서 조건 분기 노드는 어떻게 만들어요?",
}

ACTION = {  # 최종 동작 → (화면 이름, 배너 종류, 설명)
    "ANSWER": ("답변", "success", "규정이나 계산으로 답했습니다. 사람에게 넘기지 않았습니다."),
    "ASK": ("되묻기", "info", "계산에 필요한 숫자가 빠져 되물었습니다. 사람에게 넘기지 않았습니다."),
    "ESCALATE": ("사람에게 넘김", "error", "운영 매니저가 이어받습니다. '매니저에게 보내는 정보'(handoff)가 함께 갑니다."),
    "GUIDE": ("범위 밖 안내", "warning", "운영 질문이 아니라 정해진 안내 문구로 답했습니다."),
}
SHORT_ACTION = {"ANSWER": "답변", "ASK": "되묻기", "ESCALATE": "넘김", "GUIDE": "안내"}
REASON = {
    "LOW_CONFIDENCE": "확신도 낮음 (무엇을 묻는지 알기 어려움)",
    "PERSONAL": "개인 사정이 걸림",
    "NO_EVIDENCE": "규정 문서에 근거 없음",
    "DROPOUT_RISK": "제적 기준에 가까움",
}
NODE = {"classify": "분류", "gate": "넘기기 판단", "doc_answer": "규정 읽고 답변", "calc_extract": "숫자 뽑기",
        "calc_tool": "출석 계산 함수", "answer": "답변", "ask": "되묻기", "escalate": "사람에게 넘김", "guide": "범위 밖 안내"}
CALL = {"llm": f"분류 LLM ({agent.MODEL})", "decisions": f"Decisions API ({agent.DECISION_MODEL})",
        "answer_llm": f"답변 LLM ({agent.ANSWER_MODEL})", "extract_llm": f"숫자 뽑기 LLM ({agent.MODEL})"}
CALC_IN = {"scope": "범위(unit 단위기간 / total 전체)", "unit": "단위기간", "attended": "출석 일수", "recognized": "공가 등 출석인정 일수",
           "absent": "결석 일수", "late": "지각·조퇴·외출 횟수", "total_absent": "전체 누적 결석", "other_question": "다른 질문도 있음"}
CALC_OUT = {"unit": "단위기간", "days": "그 단위기간 훈련일수", "late": "지각·조퇴·외출", "late_as_absence": "결석으로 친 일수",
            "absences": "결석 합계", "credited": "출석 인정 일수", "rate": "출석률(%)", "paid_days": "장려금 일수",
            "allowance": "예상 장려금(원)", "unit_threshold": "단위기간 제적 기준(결석 일수)",
            "total_threshold": "전체 제적 기준(결석 일수)", "remaining": "제적 기준까지 남은 결석", "safe_more": "더 빠져도 되는 일수",
            "dropout": "제적 상태(safe 안전 / risk 위험 / reached 해당)"}


@st.cache_resource
def graph():
    return agent.build(ROUTER)


def run(question: str):
    """그래프를 한 번 돌리면서 지나간 노드 순서를 모은다."""
    state, path = {"question": question}, []
    started = time.time()
    for update in graph().stream({"question": question}, stream_mode="updates"):
        for node, delta in update.items():
            path.append(node)
            state.update(delta or {})
    return state, path, time.time() - started


def md(text: str) -> str:
    """'14:30~17:49'의 물결표가 취소선으로, '$'가 수식으로 바뀌지 않게 하고 줄바꿈을 살린다."""
    return text.replace("~", r"\~").replace("$", r"\$").replace("\n", "  \n")


def chapter_title(no: str) -> str:
    """'## 4. 공가(출석인정)' → '4장 · 공가(출석인정)' (마크다운 번호 목록으로 바뀌지 않게)."""
    first = agent.manual_parts()[no].splitlines()[0]
    return f"{no}장 · " + re.sub(r"^#+\s*\d+\.\s*", "", first).strip()


def section_label(section: str) -> str:
    """답변 모델이 적은 인용 위치. 앞의 '#'을 떼고 '4.'가 번호 목록으로 바뀌지 않게 한다."""
    return md(re.sub(r"^(\d+)\.", r"\1장", section.lstrip("# ").strip()))


def quote_text(quote: str) -> str:
    """표 한 줄('| 사유 | 일수 | 서류 |')을 '사유 · 일수 · 서류'로 바꿔 읽기 쉽게 한다."""
    lines = []
    for line in quote.splitlines():
        if line.strip().startswith("|"):
            line = " · ".join(c.strip() for c in line.strip().strip("|").split("|") if c.strip())
        lines.append(line.strip())
    return md("\n".join(lines))


def table(rows: dict, labels: dict):
    """항목 이름을 행 머리로 쓰는 표. 값이 없으면 '(없음)'."""
    st.table(pd.DataFrame({"값": [("(없음)" if v is None else str(v)) for v in rows.values()]},
                          index=[labels.get(k, k) for k in rows]))


def gate_why(s: dict) -> str:
    """넘기기 판단(gate)이 왜 그쪽으로 보냈는지. 순서: 확신도 → 개인 사정 → 범위 밖 → 처리."""
    if s["confidence"] < THRESHOLD:
        return f"확신도 {s['confidence']:.2f}가 기준 {THRESHOLD}보다 낮아 사람에게 보냈습니다."
    if s.get("personal"):
        return "개인 사정이 걸린 질문이라 사람에게 보냈습니다."
    if s["route"] == "OUT_OF_SCOPE":
        return "범위 밖이라 정해진 안내 문구로 보냈습니다."
    return f"'{agent.CATEGORY_KO[s['route']]}' 처리 단계로 보냈습니다."


def show_banner(s: dict):
    name, kind, desc = ACTION[s["final_action"]]
    title = name
    if s["final_action"] == "ESCALATE":
        title += f" · 사유: {REASON.get(s.get('escalate_reason'), s.get('escalate_reason'))}"
    getattr(st, kind)(f"**{title}**  \n{desc}")


def show_summary(s: dict):
    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True):
        st.caption("고른 범주")
        st.markdown(f"### {agent.CATEGORY_KO[s['route']]}")
    with c2, st.container(border=True):
        st.caption(f"확신도 (넘기는 기준 {THRESHOLD} 미만)")
        st.markdown(f"### {s['confidence']:.2f}")
        st.progress(min(max(float(s["confidence"]), 0.0), 1.0))
    with c3, st.container(border=True):
        st.caption("사람에게 넘기기")
        escalated = s["final_action"] == "ESCALATE"
        st.markdown(f"### {'예' if escalated else '아니오'}")
        if escalated:
            st.caption(REASON.get(s.get("escalate_reason"), ""))
    with c4, st.container(border=True):
        st.caption("최종 동작")
        st.markdown(f"### {SHORT_ACTION[s['final_action']]}")


def show_trace(s: dict, path: list, seconds: float):
    st.markdown("**지나간 노드**  \n" + " → ".join(f"`{NODE.get(n, n)}`" for n in path))
    st.markdown(f"**라우터가 고른 이유**  \n{md(s.get('reason') or '-')}")
    st.markdown(f"**개인 사정**: {'예' if s.get('personal') else '아니오'} "
                f"<span style='color:gray'>(분류 LLM과 Decisions API 중 하나라도 '예'면 예)</span>", unsafe_allow_html=True)
    st.markdown(f"**넘기기 판단**: {gate_why(s)}")
    if s.get("escalate_reason") == "NO_EVIDENCE":
        st.markdown("**처리 단계**: 답변 모델이 규정 발췌에 근거가 없다고 표시해 사람에게 보냈습니다.")
    if s.get("escalate_reason") == "DROPOUT_RISK":
        st.markdown(f"**처리 단계**: 계산 결과 제적 기준까지 남은 결석이 {s['calc_result']['remaining']}일이라 사람에게 보냈습니다.")
    calls = ", ".join(CALL.get(c, c) for c in s.get("calls", []))
    st.caption(f"부른 모델: {calls} · {seconds:.1f}초 · 라우터: ③ LLM 범주 + Decisions 개인 사정 ({ROUTER})")


def show_evidence(s: dict, path: list):
    if "doc_answer" in path:
        chapters = s.get("chapters", [])
        st.markdown("**읽은 규정 장** (이 장만 프롬프트에 넣었습니다)")
        st.markdown("  \n".join(chapter_title(c) for c in chapters))
        others = [c for c in agent.manual_parts() if c not in chapters and c != "preface"]
        st.caption("넣지 않은 장: " + ", ".join(f"{c}장" for c in others))
        st.markdown(f"**근거 있음**: {'예' if s.get('has_evidence') else '아니오'}")
        for c in s.get("citations", []):
            mark = "✔ 발췌에 있음" if c["found"] else "✘ 발췌에서 그대로 찾지 못함"
            with st.container(border=True):
                st.caption(f"{section_label(c['section'])} · {mark}")
                st.markdown("> " + quote_text(c["quote"]).replace("  \n", "  \n> "))
    elif "calc_extract" in path:
        st.markdown("**쓴 도구**: 출석 계산 함수 `attendance_calc` + 3기 일정 `data/schedule.json` (규정 문서는 넣지 않음)")
        n = s.get("calc_input", {})
        st.markdown("**질문에서 뽑은 숫자** (LLM은 숫자만 뽑고 계산하지 않습니다)")
        table({k: n.get(k) for k in CALC_IN}, CALC_IN)
        if s.get("missing"):
            st.markdown("**빠진 항목**: " + ", ".join(s["missing"]))
        if s.get("calc_result"):
            st.markdown("**계산 함수 결과** (답변 문장은 이 값을 틀에 채워 만듭니다)")
            table({k: v for k, v in s["calc_result"].items() if k != "scope"}, CALC_OUT)
    elif "guide" in path:
        st.markdown("범위 밖 질문은 처리 단계에서 모델을 부르지 않고 정해진 안내 문구를 보냅니다(분류에만 모델을 씀).")
    else:
        st.markdown("처리 단계 전에 넘겼습니다. 규정 문서와 도구를 쓰지 않았습니다.")
    if s.get("handoff"):
        h = s["handoff"]
        parts = ["질문", "라우터 이유"] + (["초안 답"] if h.get("draft_answer") else []) + (["계산 결과"] if h.get("calc_result") else [])
        st.markdown(f"**매니저에게 보내는 정보** (`handoff`): 사유 {REASON.get(h['reason'], h['reason'])}, "
                    f"범주 {agent.CATEGORY_KO.get(h['route'], h['route'])}, 확신도 {h['confidence']:.2f}, {'·'.join(parts)}")
        with st.expander("handoff 전체 보기"):
            st.json(h)


def lock_screen() -> None:
    """비밀번호를 맞히기 전에는 여기서 멈춘다. 통과하면 아무것도 그리지 않고 돌아간다."""
    if not PASSWORD:
        if from_localhost():
            return  # 내 컴퓨터에서 비밀번호 없이 쓰는 경우
        st.error("이 주소에서는 비밀번호 설정(DEMO_PASSWORD)이 있어야 데모를 쓸 수 있습니다.")
        st.stop()
    if st.session_state.get("unlocked"):
        return
    st.info("이 데모는 운영자의 API 키로 모델을 부릅니다. 비밀번호를 받은 분만 쓸 수 있어요.")
    with st.form("unlock"):
        typed = st.text_input("비밀번호", type="password")
        entered = st.form_submit_button("들어가기", type="primary")
    if entered:
        if hmac.compare_digest(typed.encode(), PASSWORD.encode()):
            st.session_state["unlocked"] = True
            st.rerun()
        time.sleep(1)  # 마구 넣어 보기를 늦춘다
        st.error("비밀번호가 맞지 않습니다.")
    st.stop()


# ───────────────────────── 화면 ─────────────────────────
st.set_page_config(page_title="KDT 3기 운영 질문 도우미 · 데모", layout="wide")
st.title("KDT 3기 운영 질문 도우미")
st.caption("출결·일정 / 내 출석 계산 / 공가·휴가 / 장려금·카드·고용형태로 나눠 범주마다 다른 규정 장이나 도구로 답합니다. "
           "애매하거나 개인 사정이 걸리거나 규정에 근거가 없으면 운영 매니저에게 넘깁니다. "
           "학습용 데모이며, 규정 문서는 운영 공지와 고시를 다시 정리한 요약본입니다.")
lock_screen()

with st.sidebar:
    st.subheader("예시 질문")
    st.caption("평가셋에 없는 질문입니다. 누르면 바로 실행합니다.")
    for label, q in EXAMPLES.items():
        if st.button(label, use_container_width=True, help=q):
            st.session_state["question"] = q
            st.session_state["go"] = True
    st.divider()
    st.caption(f"라우터: ③ LLM 범주 + Decisions 개인 사정 · 확신도 기준 {THRESHOLD}")
    st.caption(f"분류 {agent.MODEL} · Decisions {agent.DECISION_MODEL} · 답변 {agent.ANSWER_MODEL}")
    remaining_box = st.empty()  # 남은 질문 수는 실행이 끝난 뒤 채운다

if "q" in st.query_params and "from_query" not in st.session_state:
    st.session_state["question"] = st.query_params["q"]
    st.session_state["from_query"] = True
    st.session_state["go"] = True

with st.form("ask"):
    st.text_area("질문", key="question", height=80, placeholder="예: 2단위기간에 결석 1일, 지각 2번이면 장려금 얼마예요?")
    sent = st.form_submit_button("보내기", type="primary")

if sent or st.session_state.pop("go", False):
    question = st.session_state.get("question", "").strip()
    used = st.session_state.get("used", 0)
    if not os.environ.get("OPENAI_API_KEY"):
        st.error("API 키가 없습니다. 프로젝트 폴더의 .env(웹에서는 Streamlit Secrets)에 OPENAI_API_KEY를 넣고 다시 실행해 주세요.")
    elif not question:
        st.warning("질문을 입력해 주세요.")
    elif LIMITED and used >= MAX_QUESTIONS:
        st.warning(f"이번 접속에서 보낼 수 있는 질문 {MAX_QUESTIONS}개를 모두 썼습니다. 운영자의 API 비용을 아끼려는 제한입니다.")
    else:
        if LIMITED:
            st.session_state["used"] = used + 1  # 모델을 부르기 전에 센다(오류가 나도 호출은 일어났을 수 있다)
        try:
            with st.spinner("분류하고 처리하는 중..."):
                st.session_state["result"] = (question, *run(question))
        except Exception as e:  # 화면에서 원인을 바로 볼 수 있게 한다
            st.session_state.pop("result", None)
            st.error(f"실행 중 오류가 났습니다: {type(e).__name__}: {e}")

if LIMITED:
    remaining_box.caption(f"이번 접속에서 남은 질문: {MAX_QUESTIONS - st.session_state.get('used', 0)} / {MAX_QUESTIONS}")

if "result" in st.session_state:
    question, s, path, seconds = st.session_state["result"]
    st.markdown(f"#### 질문: {md(question)}")
    show_banner(s)
    show_summary(s)
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("수강생에게 보낼 답")
        with st.container(border=True):
            st.markdown(md(s["message"]))
        st.subheader("판단 과정")
        show_trace(s, path, seconds)
    with right:
        st.subheader("처리에 쓴 근거")
        show_evidence(s, path)
