"""평가셋 검증과 조정용/holdout 나누기.

하는 일
1. data/evalset.csv의 칸과 값이 규칙에 맞는지 검사한다.
2. 내 출석 계산(CALC) 질문의 정답 숫자를 data/schedule.json 규칙으로 다시 계산해 맞는지 대조한다.
3. 범주 × 기대 동작 비율을 맞춰 조정용(dev)과 holdout을 반씩 나누고 split 칸에 적는다(random_state=42).
4. 두 묶음에 겹치는 질문이 없는지 검사한다(띄어쓰기·문장부호 제외).

pandas 없이 표준 라이브러리만 쓴다. 실행: python scripts/split_evalset.py
"""
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVALSET = ROOT / "data" / "evalset.csv"
SCHEDULE = ROOT / "data" / "schedule.json"
SEED = 42

CATEGORIES = ["ATTENDANCE", "CALC", "LEAVE", "ALLOWANCE", "OUT_OF_SCOPE"]
ACTIONS = ["ANSWER", "ASK", "ESCALATE", "GUIDE"]
ESCALATE_REASONS = ["LOW_CONFIDENCE", "PERSONAL", "NO_EVIDENCE", "DROPOUT_RISK"]
HARD_TYPES = ["", "경계모호", "극단단답", "다중의도", "문맥의존", "분류체계밖", "텍스트손상"]


def half_up(x, digits=0):
    """사사오입. 파이썬 round()는 0.5를 짝수 쪽으로 보내므로 쓰지 않는다."""
    q = Decimal(1).scaleb(-digits)
    return float(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def expected_calc(inp, sch):
    """평가셋 정답 확인용 계산. 출석 계산 도구와 따로 만든 검산기다."""
    r = sch["rules"]
    per_day = r["allowance_per_day"] + r["special_allowance_per_day"]
    margin = r["dropout_risk_remaining_days"]

    def dropout_state(remaining):
        if remaining <= 0:
            return "reached"
        return "risk" if remaining <= margin else "safe"

    if "total_absent" in inp:  # 전체 기간 기준
        absences = inp["total_absent"]
        threshold = int(half_up(sch["course"]["total_days"] * r["total_dropout_absence_ratio"]))
        remaining = threshold - absences
        return {"absences": absences, "total_threshold": threshold, "remaining": remaining,
                "safe_more": max(remaining - 1, 0), "dropout": dropout_state(remaining)}

    days = next(u["days"] for u in sch["units"] if u["no"] == inp["unit"])
    late_abs = inp.get("late", 0) // r["late_early_out_per_absence"]
    if "attended" in inp:
        recognized = inp.get("recognized", 0)
        absences = days - inp["attended"] - recognized + late_abs
        credited = inp["attended"] + recognized - late_abs
    else:
        absences = inp.get("absent", 0) + late_abs
        credited = days - absences
    rate = half_up(credited / days * 100, 1)
    paid_days = min(credited, r["max_paid_days_per_unit"]) if rate >= r["attendance_rate_min_for_allowance"] else 0
    threshold = int(half_up(days * r["unit_dropout_absence_ratio"]))
    remaining = threshold - absences
    return {"absences": absences, "credited": credited, "rate": rate, "allowance": paid_days * per_day,
            "unit_threshold": threshold, "remaining": remaining,
            "safe_more": max(remaining - 1, 0), "dropout": dropout_state(remaining)}


def validate(rows, sch):
    errors = []
    ids = Counter(r["id"] for r in rows)
    errors += [f"id 중복: {i}" for i, n in ids.items() if n > 1]
    for r in rows:
        rid, cat, act = r["id"], r["category"], r["expected_action"]
        if not r["input"].strip():
            errors.append(f"{rid}: input이 비어 있음")
        if cat not in CATEGORIES:
            errors.append(f"{rid}: 알 수 없는 category {cat}")
        if act not in ACTIONS:
            errors.append(f"{rid}: 알 수 없는 expected_action {act}")
        if (cat == "OUT_OF_SCOPE") != (act == "GUIDE"):
            errors.append(f"{rid}: 범위 밖과 GUIDE는 함께 쓴다")
        if act == "ASK" and cat != "CALC":
            errors.append(f"{rid}: 되묻기(ASK)는 내 출석 계산에만 있다")
        if (act == "ESCALATE") != bool(r["escalate_reason"]):
            errors.append(f"{rid}: ESCALATE면 escalate_reason이 있어야 하고, 아니면 비어 있어야 한다")
        if r["escalate_reason"] and r["escalate_reason"] not in ESCALATE_REASONS:
            errors.append(f"{rid}: 알 수 없는 escalate_reason {r['escalate_reason']}")
        if r["escalate_reason"] == "DROPOUT_RISK" and cat != "CALC":
            errors.append(f"{rid}: 제적 위험 이관은 계산 결과로만 정한다")
        if r["hard_type"] not in HARD_TYPES:
            errors.append(f"{rid}: 알 수 없는 hard_type {r['hard_type']}")
        if act in ("ANSWER", "ASK", "GUIDE") and not r["must_include"]:
            errors.append(f"{rid}: must_include가 비어 있음")

        needs_calc = cat == "CALC" and act in ("ANSWER", "ESCALATE")
        if needs_calc != bool(r["calc_input"]):
            errors.append(f"{rid}: 계산 결과로 답하는 CALC 질문에만 calc_input이 있어야 한다")
        if r["calc_input"]:
            inp, exp = json.loads(r["calc_input"]), json.loads(r["calc_expected"])
            got = expected_calc(inp, sch)
            for k, v in exp.items():
                if got.get(k) != v:
                    errors.append(f"{rid}: calc_expected[{k}]={v} 인데 다시 계산하면 {got.get(k)}")
            if act == "ESCALATE" and got["dropout"] == "safe":
                errors.append(f"{rid}: 제적 위험이 아닌데 ESCALATE")
            if act == "ANSWER" and got["dropout"] != "safe":
                errors.append(f"{rid}: 제적 위험인데 ANSWER")
    return errors


def strata(r):
    """비율을 맞출 기준 네 가지: 범주, 기대 동작, 어려운 입력 유형, 이관 사유."""
    return [("category", r["category"]), ("action", r["expected_action"]),
            ("hard", r["hard_type"] or "-"), ("escalate", r["escalate_reason"] or "-")]


def stratified_split(rows):
    """네 기준이 dev와 holdout에 고르게 가도록 한 건씩 배정한다.

    sklearn의 stratify는 기준 하나(범주)만 맞춘다. 평가셋이 작으면 다중의도나 이관 사유처럼
    드문 질문이 한쪽에 몰릴 수 있어서, 드문 질문부터 차례로 덜 찬 쪽에 넣는다.
    동점이면 seed로 정하므로 다시 실행해도 같게 나뉜다.
    """
    rng = random.Random(SEED)
    freq = Counter(s for r in rows for s in strata(r))
    order = sorted(rows, key=lambda r: r["id"])
    rng.shuffle(order)
    order.sort(key=lambda r: min(freq[s] for s in strata(r)))  # 드문 질문 먼저(같은 희소도 안에서는 섞인 순서 유지)

    counts = {"dev": Counter(), "holdout": Counter()}
    for r in order:
        def load(split):
            # 기준마다 한쪽에 더 들어간 건수를 그 기준의 전체 건수로 나눠 더한다(드문 기준일수록 무겁게)
            other = "holdout" if split == "dev" else "dev"
            gap = sum((counts[split][s] - counts[other][s]) / freq[s] for s in strata(r))
            size = sum(counts[split][("category", c)] - counts[other][("category", c)] for c in CATEGORIES)
            return gap + size / len(rows)
        d, h = load("dev"), load("holdout")
        split = "dev" if d < h else "holdout" if h < d else rng.choice(["dev", "holdout"])
        r["split"] = split
        counts[split].update(strata(r))


def plain(s):
    return re.sub(r"\W", "", s)


def main():
    sch = json.loads(SCHEDULE.read_text(encoding="utf-8"))
    with EVALSET.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        rows = list(reader)

    errors = validate(rows, sch)
    if errors:
        print("검사 실패:")
        print("\n".join("  - " + e for e in errors))
        sys.exit(1)

    stratified_split(rows)
    dev = [r for r in rows if r["split"] == "dev"]
    hold = [r for r in rows if r["split"] == "holdout"]
    overlap = {plain(r["input"]) for r in dev} & {plain(r["input"]) for r in hold}
    if overlap:
        print("dev와 holdout에 겹치는 질문:", overlap)
        sys.exit(1)

    with EVALSET.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print(f"전체 {len(rows)}건 = dev {len(dev)} + holdout {len(hold)}, 겹침 0건, 계산 정답 검산 통과\n")
    print(f"{'범주':<14}{'dev':>5}{'holdout':>9}")
    for cat in CATEGORIES:
        d = sum(r["category"] == cat for r in dev)
        h = sum(r["category"] == cat for r in hold)
        print(f"{cat:<14}{d:>5}{h:>9}")
    print(f"\n{'기대 동작':<14}{'dev':>5}{'holdout':>9}")
    for act in ACTIONS:
        d = sum(r["expected_action"] == act for r in dev)
        h = sum(r["expected_action"] == act for r in hold)
        print(f"{act:<14}{d:>5}{h:>9}")
    hard_d = sum(bool(r["hard_type"]) for r in dev)
    hard_h = sum(bool(r["hard_type"]) for r in hold)
    print(f"\n{'어려운 입력':<14}{hard_d:>5}{hard_h:>9}")


if __name__ == "__main__":
    main()
