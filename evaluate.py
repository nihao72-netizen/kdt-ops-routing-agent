"""평가셋 채점.

3단계(라우터와 gate):
  python evaluate.py router --router rule            # 조정용(dev)으로 채점
  python evaluate.py router --router all             # 세 라우터 모두
  python evaluate.py router --router llm --split holdout --final   # 마지막에 한 번만

채점하는 것
- 범주: 정확도, macro F1, 혼동 행렬 (정답 = category)
- gate: 동작(HANDLE / ESCALATE / GUIDE)이 맞았나. 정답은 평가셋에서 이렇게 만든다.
    ESCALATE 중 사유가 LOW_CONFIDENCE·PERSONAL인 것 → ESCALATE (처리 전에 넘겨야 함)
    범위 밖 → GUIDE
    나머지(답변, 되묻기, 처리 후 이관인 NO_EVIDENCE·DROPOUT_RISK) → HANDLE (처리 단계로 가야 함)
결과는 results/router_<라우터>_<split>.csv 에 저장한다.

4단계(범주별 처리까지 전체 그래프):
  python evaluate.py process                       # 에이전트 라우터(③)로 dev 채점
채점하는 것
- 최종 동작: ANSWER / ASK / ESCALATE(사유별) / GUIDE 가 평가셋 expected_action(+escalate_reason)과 맞았나
- 계산: 계산 함수 결과가 평가셋 calc_expected와 같은가
- 인용: 문서 답변의 인용문이 실제로 규정 발췌에 있는가
- 답변 내용(must_include / must_not_include)은 5단계에서 LLM 채점기로 본다.
결과는 results/process_<split>.csv 에 저장한다.

5단계(답변 내용 채점):
  python evaluate.py grader-check                  # 모범 답안으로 LLM 채점기 검증 (dev)
  python evaluate.py grade --tag v2                # process_dev_v2.csv의 답변을 채점
  python evaluate.py grade-repeat --tags v4 v4b    # 같은 답변을 다시 채점해 채점기 흔들림을 봄
- 기준: 평가셋 must_include(담을 것) / must_not_include(담으면 안 되는 것)
- 내용 통과 = 담을 것을 모두 담고, 담으면 안 되는 것을 하나도 담지 않음
결과는 results/grader_check.csv, results/grade_<split>_<표시>.csv 에 저장한다.
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import agent

ROOT = Path(__file__).resolve().parent
EVALSET = ROOT / "data" / "evalset.csv"
RESULTS = ROOT / "results"
SHORT = {"ATTENDANCE": "출결", "CALC": "계산", "LEAVE": "공가", "ALLOWANCE": "장려금", "OUT_OF_SCOPE": "범위밖"}
GATE_ACTIONS = ["HANDLE", "ESCALATE", "GUIDE"]


def plain(s: str) -> str:
    return re.sub(r"\W", "", s)


def load(split: str) -> pd.DataFrame:
    df = pd.read_csv(EVALSET, encoding="utf-8-sig", keep_default_na=False)
    return df[df["split"] == split].reset_index(drop=True)


def expected_gate(r) -> str:
    if r["expected_action"] == "ESCALATE" and r["escalate_reason"] in ("LOW_CONFIDENCE", "PERSONAL"):
        return "ESCALATE"
    if r["category"] == "OUT_OF_SCOPE":
        return "GUIDE"
    return "HANDLE"


def check_leakage():
    """평가셋 질문(dev·holdout 모두)이 라우터 기준 글에 들어 있으면 멈춘다."""
    df = pd.read_csv(EVALSET, encoding="utf-8-sig", keep_default_na=False)
    prompt = plain(" ".join(agent.prompt_texts()))
    leaked = [r["id"] for _, r in df.iterrows() if len(plain(r["input"])) >= 4 and plain(r["input"]) in prompt]
    if leaked:
        sys.exit(f"데이터 누수: 평가셋 질문이 라우터 기준 글에 들어 있음 {leaked}")


def check_rule_terms():
    """규칙 라우터의 낱말이 규정 문서에 있는지 검사한다(평가셋에서 낱말을 가져오지 않았는지)."""
    manual = re.sub(r"\s", "", (ROOT / "data" / "manual.md").read_text(encoding="utf-8"))
    outside = [w for w in agent.rule_terms() if w not in manual and w not in agent.RULE_TERMS_ALLOWED]
    if outside:
        sys.exit(f"규칙 낱말이 규정 문서에 없음: {outside}")


GROUPS = {"all": list(agent.ROUTERS), "single": ["rule", "llm", "decisions"],
          "hybrid": ["rule_llm", "decisions_llm", "llm_personal", "llm_check"],
          "final": [agent.DEFAULT_ROUTER, agent.COMPARE_ROUTER]}  # 5단계 holdout: 확정한 ③ + 비교용 ②


def run(router: str, data: pd.DataFrame, threshold=None) -> pd.DataFrame:
    app = agent.build(router, threshold, process=False)  # 라우터 채점에는 처리 단계가 필요 없다
    started = time.time()
    with ThreadPoolExecutor(8) as pool:
        states = list(pool.map(lambda q: app.invoke({"question": q}), data["input"]))
    out = data.copy()
    out["pred"] = [s["route"] for s in states]
    out["confidence"] = [round(float(s["confidence"]), 3) for s in states]
    out["personal"] = [bool(s.get("personal")) for s in states]
    out["gate"] = [s["action"] for s in states]
    out["gate_reason"] = [s.get("escalate_reason") or "" for s in states]
    out["router_reason"] = [s.get("reason", "") for s in states]
    out["decided_by"] = [s.get("decided_by", router) for s in states]
    out["calls"] = ["+".join(s.get("calls", [])) for s in states]
    out["gate_expected"] = [expected_gate(r) for _, r in out.iterrows()]
    out.attrs["seconds"] = time.time() - started
    return out


def report(name: str, out: pd.DataFrame):
    y, p = out["category"], out["pred"]
    acc = accuracy_score(y, p)
    f1 = f1_score(y, p, labels=agent.CATEGORIES, average="macro", zero_division=0)
    gate_acc = (out["gate"] == out["gate_expected"]).mean()
    print(f"\n=== [{name}] {len(out)}건 · 범주 정확도 {acc:.3f} · macro F1 {f1:.3f} · gate 정확도 {gate_acc:.3f} · {out.attrs.get('seconds', 0):.1f}초")

    labels = agent.CATEGORIES
    cm = pd.DataFrame(confusion_matrix(y, p, labels=labels),
                      index=["정답 " + SHORT[c] for c in labels], columns=["예측 " + SHORT[c] for c in labels])
    print("\n혼동 행렬 (행: 정답, 열: 예측)")
    print(cm.to_string())

    gm = pd.DataFrame(confusion_matrix(out["gate_expected"], out["gate"], labels=GATE_ACTIONS),
                      index=["정답 " + a for a in GATE_ACTIONS], columns=["예측 " + a for a in GATE_ACTIONS])
    print("\ngate 혼동 행렬")
    print(gm.to_string())
    for reason in ("LOW_CONFIDENCE", "PERSONAL"):
        rows = out[out["escalate_reason"] == reason]
        hit = (rows["gate"] == "ESCALATE").sum()
        print(f"  {reason}: {hit}/{len(rows)}건 넘김")
    c = calls(out)
    print(f"\n범주를 정한 라우터: {out['decided_by'].value_counts().to_dict()}"
          f" · 질문 1건당 호출 LLM {c['llm']:.2f}회, Decisions {c['decisions']:.2f}회")

    miss = out[(out["pred"] != out["category"]) | (out["gate"] != out["gate_expected"])]
    print(f"\n틀린 질문 {len(miss)}건")
    for _, r in miss.iterrows():
        cat = "" if r["pred"] == r["category"] else f"범주 {SHORT[r['category']]}→{SHORT[r['pred']]}"
        gate = "" if r["gate"] == r["gate_expected"] else f"gate {r['gate_expected']}→{r['gate']}{'(' + r['gate_reason'] + ')' if r['gate_reason'] else ''}"
        print(f"  {r['id']:9s} 확신도 {r['confidence']:.2f}  {cat:18s} {gate:30s} {r['input']}")


def threshold_report(out: pd.DataFrame, thresholds=(0, 0.3, 0.5, 0.7, 0.9)):
    """확신도 기준별 자동 처리 비율과 그중 범주 정확도 (범위 밖 제외)."""
    rows = []
    for t in thresholds:
        auto = out[(out["confidence"] >= t) & (out["pred"] != "OUT_OF_SCOPE")]
        correct = (auto["pred"] == auto["category"]).mean() if len(auto) else float("nan")
        low = out[out["escalate_reason"] == "LOW_CONFIDENCE"]
        caught = (low["confidence"] < t).sum()
        rows.append({"확신도 기준": t, "자동 처리": f"{len(auto) / len(out):.0%}",
                     "자동 처리 정확도": f"{correct:.0%}", "애매한 질문 걸러냄": f"{caught}/{len(low)}"})
    print("\n확신도 기준표")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("router", help="3단계: 라우터와 gate 채점")
    r.add_argument("--router", default=agent.DEFAULT_ROUTER, choices=list(agent.ROUTERS) + list(GROUPS))
    r.add_argument("--split", default="dev", choices=["dev", "holdout"])
    r.add_argument("--threshold", type=float, default=None, help="확신도 기준을 바꿔 시험할 때")
    r.add_argument("--final", action="store_true", help="holdout 채점에 필요. 고치기를 모두 마친 뒤 한 번만")
    r.add_argument("--repeat", type=int, default=1, help="같은 라우터를 여러 번 돌려 흔들림을 본다(LLM은 실행마다 결과가 조금 다르다)")
    p = sub.add_parser("process", help="4단계: 범주별 처리까지 전체 그래프 채점")
    p.add_argument("--router", default=agent.DEFAULT_ROUTER, choices=list(agent.ROUTERS))
    p.add_argument("--split", default="dev", choices=["dev", "holdout"])
    p.add_argument("--final", action="store_true", help="holdout 채점에 필요. 고치기를 모두 마친 뒤 한 번만")
    p.add_argument("--tag", default="", help="결과 파일 이름 끝에 붙일 표시(고친 순서 기록용)")
    sub.add_parser("grader-check", help="5단계: 모범 답안으로 LLM 채점기 검증(dev)")
    g = sub.add_parser("grade", help="5단계: process 결과의 답변 내용을 LLM 채점기로 채점")
    g.add_argument("--split", default="dev", choices=["dev", "holdout"])
    g.add_argument("--tag", default="", help="채점할 process 결과의 표시")
    gr = sub.add_parser("grade-repeat", help="5단계: 채점한 답변을 다시 채점해 채점기 판정이 흔들리는지 본다")
    gr.add_argument("--split", default="dev", choices=["dev", "holdout"])
    gr.add_argument("--tags", nargs="+", default=[""], help="다시 채점할 grade 결과의 표시들")
    gr.add_argument("--repeat", type=int, default=2, help="추가로 채점할 횟수")
    args = ap.parse_args()

    if args.cmd == "grader-check":
        RESULTS.mkdir(exist_ok=True)
        return grader_check()
    if args.cmd == "grade-repeat":
        return grade_repeat(args.split, args.tags, args.repeat)
    if args.cmd == "grade":
        return grade(args.split, args.tag)  # 이미 만든 결과 파일만 읽는다(holdout은 process --final로 만든 뒤)
    if args.split == "holdout" and not args.final:
        sys.exit("holdout은 고치기를 모두 마친 뒤 한 번만 채점합니다. 정말 마지막이면 --final 을 붙이세요.")
    check_leakage()
    check_rule_terms()
    data = load(args.split)
    RESULTS.mkdir(exist_ok=True)
    if args.cmd == "process":
        out = run_process(data, args.router)
        process_report(out)
        tag = f"_{args.tag}" if args.tag else ""
        out.to_csv(RESULTS / f"process_{args.split}{tag}.csv", index=False, encoding="utf-8-sig")
        return
    for name in GROUPS.get(args.router, [args.router]):
        scores = []
        for i in range(args.repeat):
            out = run(name, data, args.threshold)
            report(name if args.repeat == 1 else f"{name} {i + 1}회", out)
            scores.append(summary(out))
            suffix = "" if args.repeat == 1 else f"_r{i + 1}"
            out.to_csv(RESULTS / f"router_{name}_{args.split}{suffix}.csv", index=False, encoding="utf-8-sig")
        threshold_report(out)
        if args.repeat > 1:
            s = pd.DataFrame(scores)
            print(f"\n[{name}] {args.repeat}회 평균 (최소~최대)")
            for col in s.columns:
                print(f"  {col}: {s[col].mean():.3f} ({s[col].min():.3f}~{s[col].max():.3f})")


def calls(out: pd.DataFrame) -> dict:
    """질문 1건당 모델 API 호출 수(비용 대신 쓰는 값). llm = 라우터 LLM, answer_llm = 답변, extract_llm = 숫자 뽑기."""
    parts = out["calls"].fillna("").str.split("+")
    return {k: parts.map(lambda p: p.count(k)).mean() for k in ("llm", "decisions", "answer_llm", "extract_llm")}


# ───────────────────────── 4단계: 범주별 처리 채점 ─────────────────────────

FINAL_LABELS = ["ANSWER", "ASK", "ESCALATE:LOW_CONFIDENCE", "ESCALATE:PERSONAL",
                "ESCALATE:NO_EVIDENCE", "ESCALATE:DROPOUT_RISK", "GUIDE"]


def final_label(action: str, reason) -> str:
    return f"ESCALATE:{reason}" if action == "ESCALATE" else action


def calc_match(expected: str, result) -> str:
    """평가셋 calc_expected의 키가 계산 결과와 모두 같으면 ok. 정답 계산이 없으면 빈칸."""
    if not expected:
        return ""
    if not result:
        return "계산 안 함"
    exp = json.loads(expected)
    wrong = [f"{k} {exp[k]}≠{result.get(k)}" for k in exp
             if not (isinstance(exp[k], (int, float)) and isinstance(result.get(k), (int, float))
                     and abs(exp[k] - result[k]) < 1e-9) and exp[k] != result.get(k)]
    return "ok" if not wrong else "; ".join(wrong)


def run_process(data: pd.DataFrame, router: str) -> pd.DataFrame:
    app = agent.build(router)
    started = time.time()
    with ThreadPoolExecutor(8) as pool:
        states = list(pool.map(lambda q: app.invoke({"question": q}), data["input"]))
    out = data.copy()
    out["pred"] = [s["route"] for s in states]
    out["confidence"] = [round(float(s["confidence"]), 3) for s in states]
    out["final_action"] = [s["final_action"] for s in states]
    out["final_reason"] = [s.get("escalate_reason") or "" if s["final_action"] == "ESCALATE" else "" for s in states]
    out["expected_final"] = [final_label(r["expected_action"], r["escalate_reason"]) for _, r in out.iterrows()]
    out["pred_final"] = [final_label(a, r) for a, r in zip(out["final_action"], out["final_reason"])]
    out["message"] = [s.get("message") or "" for s in states]
    out["chapters"] = [",".join(s.get("chapters", [])) for s in states]
    out["has_evidence"] = [s.get("has_evidence") if s.get("has_evidence") is not None else "" for s in states]
    out["citations"] = [json.dumps(s.get("citations", []), ensure_ascii=False) if s.get("citations") else "" for s in states]
    out["cites_found"] = [(f"{sum(c['found'] for c in s['citations'])}/{len(s['citations'])}" if s.get("citations") else "")
                          for s in states]
    out["calc_input_pred"] = [json.dumps(s["calc_input"], ensure_ascii=False) if s.get("calc_input") else "" for s in states]
    out["calc_result"] = [json.dumps(s["calc_result"], ensure_ascii=False) if s.get("calc_result") else "" for s in states]
    out["calc_check"] = [calc_match(e, s.get("calc_result")) for e, s in zip(out["calc_expected"], states)]
    out["router_reason"] = [s.get("reason", "") for s in states]
    out["calls"] = ["+".join(s.get("calls", [])) for s in states]
    out.attrs["seconds"] = time.time() - started
    return out


def process_report(out: pd.DataFrame):
    acc = (out["pred_final"] == out["expected_final"]).mean()
    act = (out["final_action"] == out["expected_action"]).mean()  # 넘긴 사유는 보지 않고 동작만
    c = calls(out)
    print(f"\n=== [처리] {len(out)}건 · 최종 동작 정확도 {acc:.3f} (사유 빼고 동작만 {act:.3f}) · {out.attrs.get('seconds', 0):.1f}초"
          f" · 1건당 호출: 라우터 LLM {c['llm']:.2f}, Decisions {c['decisions']:.2f}, "
          f"답변 LLM {c['answer_llm']:.2f}, 숫자 뽑기 LLM {c['extract_llm']:.2f}")

    labels = [l for l in FINAL_LABELS if l in set(out["expected_final"]) | set(out["pred_final"])]
    cm = pd.DataFrame(confusion_matrix(out["expected_final"], out["pred_final"], labels=labels),
                      index=["정답 " + l for l in labels], columns=["예측 " + l.replace("ESCALATE:", "E:") for l in labels])
    print("\n최종 동작 혼동 행렬 (행: 정답, 열: 예측)")
    print(cm.to_string())

    print("\n범주별 최종 동작 정확도")
    for cat in agent.CATEGORIES:
        sub = out[out["category"] == cat]
        print(f"  {SHORT[cat]:5s} {(sub['pred_final'] == sub['expected_final']).mean():.3f} ({len(sub)}건)")

    calc = out[out["calc_expected"] != ""]
    print(f"\n계산 결과가 정답과 같음: {(calc['calc_check'] == 'ok').sum()}/{len(calc)}건")
    for _, r in calc[calc["calc_check"] != "ok"].iterrows():
        print(f"  {r['id']:9s} {r['calc_check']}  뽑은 숫자 {r['calc_input_pred']}")

    docs = out[out["citations"] != ""]
    all_found = docs["cites_found"].map(lambda x: x.split("/")[0] == x.split("/")[1]).sum()
    no_cite = out[(out["has_evidence"] == True) & (out["citations"] == "")]  # noqa: E712
    print(f"인용문이 모두 규정 발췌에 있음: {all_found}/{len(docs)}건 · 근거 있다면서 인용이 없음: {len(no_cite)}건")

    miss = out[out["pred_final"] != out["expected_final"]]
    print(f"\n최종 동작이 틀린 질문 {len(miss)}건")
    for _, r in miss.iterrows():
        cat = "" if r["pred"] == r["category"] else f"(범주 {SHORT[r['category']]}→{SHORT[r['pred']]})"
        print(f"  {r['id']:9s} {r['expected_final']} → {r['pred_final']} {cat}  {r['input']}")


# ───────────────────────── 5단계: 답변 내용 채점 (LLM 채점기) ─────────────────────────
# 채점기는 답변 모델(gpt-5.6-terra)과 다른 모델을 쓴다. 자기 답을 자기가 채점하지 않게 하려는 것이다.
# 기준이 '담을 것'인지 '담으면 안 되는 것'인지는 알려 주지 않고, 기준 내용이 답변에 있는지만 묻는다.

GRADER_MODEL = "gpt-6.1-terra"
GRADER_GUIDE = """너는 KDT 과정 운영 챗봇의 답변을 채점한다.
[기준]마다 그 내용이 [답변]에 들어 있는지(present) 판단한다.
- 표현이 달라도 뜻이 같으면 들어 있다.
- 숫자·날짜·시각·금액·일수가 기준과 다르면 들어 있지 않다.
- 기준 하나에 내용이 여러 개 있으면(괄호 안 포함) 모두 있어야 들어 있다.
- 기준이 행동을 적은 것이면(예: '~를 되물음', '~라고 답함') 답변이 그 행동을 했는지로 판단한다.
- 답변이 그 내용을 부정하거나 언급하지 않으면 들어 있지 않다.
- [질문]은 맥락을 알려 주려고 준 것이다. 질문에만 있고 답변에 없는 내용은 들어 있지 않다.
evidence에는 판단 근거가 된 답변 속 구절을 짧게 옮긴다(없으면 빈칸). 기준 번호마다 하나씩 모두 답한다."""


class Check(BaseModel):
    no: int = Field(description="기준 번호")
    present: bool = Field(description="기준 내용이 답변에 들어 있으면 true")
    evidence: str = Field(description="근거가 된 답변 속 구절")


class Grade(BaseModel):
    checks: list[Check]


def criteria(r) -> list:
    inc = [s.strip() for s in str(r["must_include"]).split("|") if s.strip()]
    exc = [s.strip() for s in str(r["must_not_include"]).split("|") if s.strip()]
    return [("include", c) for c in inc] + [("exclude", c) for c in exc]


def grade_answer(question: str, answer: str, crit: list) -> list:
    lines = "\n".join(f"{i}. {c}" for i, (_, c) in enumerate(crit, 1))
    r = agent.client().responses.parse(
        model=GRADER_MODEL,
        input=[{"role": "system", "content": GRADER_GUIDE},
               {"role": "user", "content": f"[질문]\n{question}\n\n[답변]\n{answer}\n\n[기준]\n{lines}"}],
        text_format=Grade,
    )
    got = {c.no: c for c in (r.output_parsed.checks if r.output_parsed else [])}
    out = []
    for i, (kind, c) in enumerate(crit, 1):
        g = got.get(i)
        present = g.present if g else None
        ok = False if present is None else (present if kind == "include" else not present)
        out.append({"kind": kind, "criterion": c, "present": present, "ok": ok,
                    "evidence": g.evidence if g else "채점기가 답하지 않음"})
    return out


def grader_check():
    """모범 답안으로 채점기를 검증한다(dev만). 좋은 답안은 통과, 빠뜨린 답안·금지 답안은 걸러야 한다."""
    ref = json.loads((ROOT / "data" / "grader_reference.json").read_text(encoding="utf-8"))
    data = load("dev").set_index("id")
    cases = []  # (id, 종류, 답안, 기대: 기준 번호 → present)
    for qid, v in ref.items():
        if qid.startswith("_"):
            continue
        crit = criteria(data.loc[qid])
        inc = [i for i, (k, _) in enumerate(crit) if k == "include"]
        exc = [i for i, (k, _) in enumerate(crit) if k == "exclude"]
        cases.append((qid, "좋은 답안", " ".join(v["good"]), {i: (i in inc) for i in range(len(crit))}))
        if inc:  # 첫 번째 '담을 것' 문장을 지운 답안
            rest = " ".join(v["good"][1:]) or "관련 규정을 확인해 보시고 궁금한 점은 다시 물어봐 주세요."
            cases.append((qid, "빠뜨린 답안", rest, {inc[0]: False}))
        if v.get("violate"):
            cases.append((qid, "금지 답안", v["violate"], {i: True for i in exc}))

    def run_case(c):
        qid, kind, answer, expect = c
        crit = criteria(data.loc[qid])
        checks = grade_answer(data.loc[qid, "input"], answer, crit)
        wrong = [f"{i + 1}번 '{crit[i][1]}' 기대 {'있음' if e else '없음'}, 채점 {checks[i]['present']}" for i, e in expect.items()
                 if checks[i]["present"] != e]
        return {"id": qid, "case": kind, "answer": answer, "agree": not wrong, "wrong": "; ".join(wrong),
                "checks": json.dumps(checks, ensure_ascii=False)}

    started = time.time()
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(run_case, cases))
    out = pd.DataFrame(rows)
    print(f"\n=== 채점기 검증 ({GRADER_MODEL}) · 답안 {len(out)}개 · {time.time() - started:.1f}초")
    for kind in ("좋은 답안", "빠뜨린 답안", "금지 답안"):
        sub = out[out["case"] == kind]
        print(f"  {kind}: 기대대로 판정 {sub['agree'].sum()}/{len(sub)}")
    for _, r in out[~out["agree"]].iterrows():
        print(f"  ✘ {r['id']:9s} {r['case']}: {r['wrong']}")
    out.to_csv(RESULTS / "grader_check.csv", index=False, encoding="utf-8-sig")


def grade(split: str, tag: str):
    """process 결과 파일의 답변을 채점한다."""
    name = f"process_{split}{'_' + tag if tag else ''}"
    out = pd.read_csv(RESULTS / f"{name}.csv", encoding="utf-8-sig", keep_default_na=False)

    def run_row(r):
        crit = criteria(r)
        return grade_answer(r["input"], r["message"], crit) if crit else []

    started = time.time()
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(run_row, [r for _, r in out.iterrows()]))
    out["checks"] = [json.dumps(c, ensure_ascii=False) if c else "" for c in results]
    out["content_pass"] = [("" if not c else all(x["ok"] for x in c)) for c in results]
    out["failed"] = [" | ".join(("빠짐: " if x["kind"] == "include" else "들어감: ") + x["criterion"] for x in c if not x["ok"])
                     for c in results]
    action_ok = out["pred_final"] == out["expected_final"]
    graded = out[out["content_pass"] != ""]
    content_ok = graded["content_pass"] == True  # noqa: E712
    both = [(a and (cp == "" or cp is True)) for a, cp in zip(action_ok, out["content_pass"])]
    inc = [x for c in results for x in c if x["kind"] == "include"]
    exc = [x for c in results for x in c if x["kind"] == "exclude"]
    print(f"\n=== 답변 채점 [{name}] ({GRADER_MODEL}) · {time.time() - started:.1f}초")
    print(f"  내용 통과(기준을 모두 지킴): {content_ok.sum()}/{len(graded)}건 ({content_ok.mean():.3f})")
    print(f"  담을 것 기준: {sum(x['ok'] for x in inc)}/{len(inc)} 충족 · 담으면 안 되는 것: {sum(not x['ok'] for x in exc)}/{len(exc)} 위반")
    print(f"  처리 성공(최종 동작 맞음 + 내용 통과): {sum(both)}/{len(out)}건 ({sum(both) / len(out):.3f})")
    print("  범주별 내용 통과")
    for cat in agent.CATEGORIES:
        sub = graded[graded["category"] == cat]
        if len(sub):
            print(f"    {SHORT[cat]:5s} {(sub['content_pass'] == True).sum()}/{len(sub)}")  # noqa: E712
    print("\n  내용이 통과하지 못한 답변")
    for _, r in graded[~content_ok].iterrows():
        print(f"    {r['id']:9s} {r['failed']}")
    out.to_csv(RESULTS / f"grade_{split}{'_' + tag if tag else ''}.csv", index=False, encoding="utf-8-sig")


def grade_repeat(split: str, tags: list, repeat: int):
    """이미 채점한 답변을 그대로 두고 여러 번 다시 채점해, 채점기 판정이 실행마다 바뀌는지 본다."""
    jobs = []
    for tag in tags:
        out = pd.read_csv(RESULTS / f"grade_{split}{'_' + tag if tag else ''}.csv", encoding="utf-8-sig", keep_default_na=False)
        for _, r in out[out["checks"] != ""].iterrows():
            jobs.append((tag, r))

    started = time.time()
    with ThreadPoolExecutor(8) as pool:
        again = list(pool.map(lambda j: [grade_answer(j[1]["input"], j[1]["message"], criteria(j[1])) for _ in range(repeat)], jobs))
    rows, flipped = [], []
    for (tag, r), more in zip(jobs, again):
        runs = [json.loads(r["checks"])] + more  # 첫 번째는 grade에서 저장해 둔 판정
        passes = [all(x["ok"] for x in run) for run in runs]
        if len(set(passes)) > 1:
            flipped.append((tag, r["id"], passes))
        for i, first in enumerate(runs[0]):
            presents = [run[i]["present"] for run in runs]
            rows.append({"tag": tag, "id": r["id"], "kind": first["kind"], "criterion": first["criterion"],
                         "presents": ",".join("O" if p else "X" for p in presents), "stable": len(set(presents)) == 1,
                         "answer": r["message"]})
    df = pd.DataFrame(rows)
    n_ans = len(jobs)
    print(f"\n=== 채점기 반복 일관성 ({GRADER_MODEL}) · 답변 {n_ans}개 × {repeat + 1}회 채점 · {time.time() - started:.1f}초")
    print(f"  기준 판정이 매번 같음: {df['stable'].sum()}/{len(df)} ({df['stable'].mean():.3f})")
    print(f"  답변 통과 여부가 매번 같음: {n_ans - len(flipped)}/{n_ans}")
    for tag, qid, passes in flipped:
        print(f"    {tag:4s} {qid:9s} 통과 {' '.join('O' if p else 'X' for p in passes)}")
    print("\n  판정이 흔들린 기준")
    for _, x in df[~df["stable"]].iterrows():
        print(f"    {x['tag']:4s} {x['id']:9s} [{x['presents']}] {x['criterion']}")
    df.to_csv(RESULTS / f"grade_repeat_{split}.csv", index=False, encoding="utf-8-sig")


def summary(out: pd.DataFrame) -> dict:
    c = calls(out)
    return {"범주 정확도": accuracy_score(out["category"], out["pred"]),
            "macro F1": f1_score(out["category"], out["pred"], labels=agent.CATEGORIES, average="macro", zero_division=0),
            "gate 정확도": (out["gate"] == out["gate_expected"]).mean(),
            "LLM 호출/건": c["llm"], "Decisions 호출/건": c["decisions"],
            "걸린 시간(초)": out.attrs.get("seconds", 0)}


if __name__ == "__main__":
    main()
