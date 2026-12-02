"""Question answering for the assistant panel.

A question is read into a small query (filters, measure, ranking, grouping) which is run on the dataset with pandas,
so every number is computed, never generated. There is no language model and nothing leaves this machine.
Anything it cannot read gets a plain "I didn't understand", not a guess.
"""
from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app import common
from src.model import ENGINES, engine_threshold, explain_employee_risk

RISK = "Calibrated_Probability"
# (pattern, column, label, unit). Order matters: specific phrases come before general ones.
MEASURES: List[Tuple[str, str, str, str]] = [
    (r"salary hike|pay rise|last raise|hike", "PercentSalaryHike", "last salary rise", "%"),
    (r"salar(?:y|ies)|incomes?|pay|paid|earn\w*|wages?", "MonthlyIncome", "monthly salary", "$"),
    (r"work[- ]?life(?: balance)?|balance", "WorkLifeBalance", "work-life balance", "4"),
    (r"environment(?: satisfaction)?", "EnvironmentSatisfaction", "environment satisfaction", "4"),
    (r"relationship(?: satisfaction)?", "RelationshipSatisfaction", "relationship satisfaction", "4"),
    (r"(?:job )?(?:dis|un)?satisf\w+|(?:un)?happ(?:y|iest|ier|iness)", "JobSatisfaction", "job satisfaction", "4"),
    (r"involve\w*|engage\w*", "JobInvolvement", "job involvement", "4"),
    (r"performance ratings?|performers?|performing", "PerformanceRating", "performance rating", "4"),
    (r"(?:years? )?since (?:the |their )?(?:last )?promot\w+|promot\w+", "YearsSinceLastPromotion", "years since last promotion", "y"),
    (r"(?:years? )?(?:with|under) (?:the |their )?(?:current |same )?manager", "YearsWithCurrManager", "years with current manager", "y"),
    (r"(?:years? )?in (?:the |their )?(?:current|same) role", "YearsInCurrentRole", "years in current role", "y"),
    (r"(?:total )?(?:career |work(?:ing)? )?experienced?|working years", "TotalWorkingYears", "career experience", "y"),
    (r"tenure|years? (?:at|in|with) (?:the |this )?company|been here|long(?:est|er)?[- ]serving|newest|new hires?|seniority", "YearsAtCompany", "tenure", "y"),
    (r"commut\w*|distance|miles?|from home|(?:live|living) far(?: away)?|far away", "DistanceFromHome", "commute", "mi"),
    (r"training\w*", "TrainingTimesLastYear", "trainings last year", ""),
    (r"(?:previous |prior |past )?companies(?: worked)?", "NumCompaniesWorked", "previous companies", ""),
    (r"job levels?", "JobLevel", "job level", ""),
    (r"stock(?: options?)?(?: levels?)?", "StockOptionLevel", "stock option level", ""),
    (r"replacement costs?", "Replacement_Cost_At_Risk", "replacement cost (1.5 times annual salary)", "$"),
    (r"risk\w*|scores?|likely to (?:leave|quit|resign|stay)|(?:may|might|will|could|going to) (?:leave|quit|resign|stay)|safest|flight", RISK, "risk score", "p"),
]
DEPARTMENTS = {"Sales": r"sales", "Research & Development": r"research (?:&|and) development|r ?(?:&|and) ?d|research|development",
               "Human Resources": r"human resources?|hr"}
ROLES = {"Sales Executive": r"sales exec(?:utive)?s?", "Sales Representative": r"sales rep(?:resentative)?s?",
         "Research Scientist": r"(?:research )?scientists?", "Research Director": r"research directors?",
         "Laboratory Technician": r"lab(?:oratory)? tech(?:nician)?s?|technicians?|laboratory|lab",
         "Manufacturing Director": r"manufacturing(?: directors?)?",
         "Healthcare Representative": r"healthcare(?: rep(?:resentative)?s?)?", "Manager": r"managers?"}
FIELDS = {"Life Sciences": r"life sciences?", "Medical": r"medical", "Marketing": r"marketing", "Technical Degree": r"technical degrees?"}
HIGH = r"highest|most|top|max(?:imum)?|longest|best|biggest|largest|greatest|happiest|riskiest|more likely|worst"
LOW = r"lowest|least|bottom|min(?:imum)?|shortest|smallest|safest|fewest|poorest|newest|unlikely|less likely|unhappiest|lower"
OVER = r"more than|greater than|higher than|longer than|over|above|at least|minimum of|>=?"
UNDER = r"less than|lower than|fewer than|shorter than|under|below|at most|up to|<=?"
GROUPS = {"Department": r"departments?|teams?", "JobRole": r"(?:job )?roles?|jobs?|positions?|job titles?"}
NUMBERS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
VOCABULARY = """employee employees department departments salary salaries overtime highest lowest average median risk satisfaction
 satisfied promotion promoted tenure commute distance attrition turnover technician technicians scientist scientists executive
 executives representative representatives manager managers manufacturing healthcare laboratory research development resources
 experience training accuracy accurate precision recall threshold fairness dataset forest logistic regression performance
 recommend between compare people which where there their about would should leave leaving stay left company years model models
 high higher lower least most likely unlikely stopped working works employed travel frequently""".split()
PEOPLE = r"employees?|people|persons?|staff|workers?|who|whom|someone|anyone|everyone|members?"
HELP = ("I didn't understand that. I can only answer from this project's data and model. Try:\n"
        "• Who has the lowest risk in Sales?\n• How many people work overtime and earn under 3000?\n"
        "• Which department has the highest attrition?\n• Compare Sales and HR\n• Why is EMP-2021 at risk?\n"
        "• What if EMP-2021 stops overtime?\n• How accurate is the model?")


def has(q: str, pattern: str) -> bool:
    return re.search(rf"(?<!\w)(?:{pattern})(?!\w)", q) is not None


def clean(question: str) -> str:
    q = question.lower().replace("’", "'").replace("–", "-")
    q = re.sub(r"(?<=\d),(?=\d{3})", "", q)
    q = re.sub(r"(\d+(?:\.\d+)?) ?k\b", lambda m: str(int(float(m[1]) * 1000)), q)
    q = re.sub(r"\b(" + "|".join(NUMBERS) + r")\b(?= (?:emp|peop|year|mile|staff|high|low))", lambda m: NUMBERS[m[1]], q)
    known = set(VOCABULARY)

    def fix(m: re.Match) -> str:   # small spelling slips: "salery", "departmant"
        w = m[0]
        if w in known or len(w) < 5:
            return w
        near = difflib.get_close_matches(w, VOCABULARY, n=1, cutoff=0.82)
        return near[0] if near and near[0][0] == w[0] and abs(len(near[0]) - len(w)) <= 1 and not near[0].startswith(w) and not w.startswith(near[0]) else w
    return re.sub(r"(?<![-\w])[a-z]+(?![-\w])", fix, q)


def show(value: float, unit: str, average: bool = False) -> str:
    if unit == "p":
        return f"{value:.1%}"
    if unit == "$":
        return f"${value:,.0f}"
    number = f"{value:.1f}" if average else f"{value:g}"
    return number + {"%": "%", "4": " of 4", "y": " year" if number == "1" else " years", "mi": " mile" if number == "1" else " miles"}.get(unit, "")


# ---------------------------------------------------------------- reading the question
def find_measures(q: str) -> List[Tuple[int, int, Tuple[str, str, str]]]:
    """Every measure named, with its place in the text. Claimed text is not matched twice."""
    found, text = [], q
    for pattern, col, label, unit in MEASURES:
        for m in re.finditer(rf"(?<!\w)(?:{pattern})(?!\w)", text):
            found.append((m.start(), m.end(), (col, label, unit)))
            text = text[:m.start()] + "#" * (m.end() - m.start()) + text[m.end():]
    return sorted(found)


def parse(q: str) -> Dict[str, Any]:
    """The parts of a query that the question states. Missing keys mean "not mentioned"."""
    spec: Dict[str, Any] = {}
    text = q
    # roles and departments
    text = re.sub(r"(?:with|under) (?:the |their |his |her )?(?:current |same )?managers?", lambda m: "#" * len(m[0]), text)
    roles, depts = [], []
    for table, out in ((ROLES, roles), (DEPARTMENTS, depts)):
        for name, pattern in table.items():
            if has(text, pattern):
                out.append((re.search(rf"(?<!\w)(?:{pattern})(?!\w)", text).start(), name))
                text = re.sub(rf"(?<!\w)(?:{pattern})(?!\w)", lambda m: "#" * len(m[0]), text)
    if roles:
        spec["JobRole"] = [n for _, n in sorted(roles)]
    if depts:
        spec["Department"] = [n for _, n in sorted(depts)]
    fields = [n for n, p in FIELDS.items() if has(text, p)]
    if fields:
        spec["EducationField"] = fields

    # overtime, travel, status, risk level
    if has(q, r"overtime|over time|extra hours"):
        spec["OverTime"] = ["No"] if re.search(r"(?:without|not?|never|don't|doesn't|isn't|aren't)(?: \w+){0,2} (?:overtime|over time|extra hours)", q) else ["Yes"]
    if has(q, r"travel\w*"):
        spec["BusinessTravel"] = (["Non-Travel"] if re.search(r"(?:without|not?|never|don't|doesn't)(?: \w+)? travel", q) else
                                  ["Travel_Frequently"] if has(q, r"frequent\w*|often|a lot") else
                                  ["Travel_Rarely"] if has(q, r"rarely|sometimes") else ["Travel_Rarely", "Travel_Frequently"])
    if has(q, r"left|leavers?|quit|resigned|former|already gone") and not has(q, r"(?:will|may|might|could|likely to|going to) (?:have )?(?:left|quit)"):
        spec["status"] = "left"
    level = re.search(r"\b(high|medium|moderate|low)(?:er)?[- ](?:flight[- ])?risk", q) or re.search(r"\brisk (?:level )?(?:is |of )?(high|medium|low)\b", q) \
        or re.search(r"\brisk[- ]level (high|medium|low)\b", q)
    if level:
        spec["Risk_Level"] = [{"moderate": "Medium"}.get(level[1], level[1].capitalize())]

    # numeric conditions: "earn more than 5000", "between 2 and 5 years"
    measures, conditions, used = find_measures(q), [], []
    marks = [(m.start(), m.end(), [(">=", float(m[1])), ("<=", float(m[2]))], m[3])
             for m in re.finditer(r"between \$?(\d+(?:\.\d+)?)%? (?:and|to) \$?(\d+(?:\.\d+)?)(%| ?years?| ?miles?)?", q)]
    strict = {"over": ">", "under": "<"}
    for kind, pattern in (("over", OVER), ("under", UNDER)):
        for m in re.finditer(rf"({pattern}) (?:of )?\$?(\d+(?:\.\d+)?)(%| ?years?| ?miles?| of 4)?", re.sub(r"([<>]=?)\s*", r"\1 ", q)):
            op = strict[kind] + ("=" if m[1] in ("at least", "minimum of", "at most", "up to", ">=", "<=") else "")
            marks.append((m.start(), m.end(), [(op, float(m[2]))], m[3]))
    for m in re.finditer(r"(?<![\w-])(\d+(?:\.\d+)?) (?:(?:or|and) )(more|over|above|less|under|below)", q):
        marks.append((m.start(), m.end(), [(">=" if m[2] in ("more", "over", "above") else "<=", float(m[1]))], None))
    count = re.search(rf"(?:top|bottom|first|show|list|give me|name|the)\s+(\d{{1,2}})\b(?!%)|(?<![\w$-])(?<!level )(?<!levels )(?<!rating )(?<!satisfaction )(?<!balance )(\d{{1,2}}) (?:{PEOPLE}|most|least|lowest|highest|riskiest|safest)", q)
    for m in re.finditer(r"(?<![\w.$-])\$?(\d+(?:\.\d+)?)(%| ?years?| ?miles?| of 4)?(?![\w.])", q):
        taken = any(a <= m.start() < b for a, b, _, _ in marks) or (count and count.start() <= m.start() < count.end())
        if not taken:
            waiting = re.search(r"(?:not|n't|never|without)\b.*promot", q) is not None
            marks.append((m.start(), m.end(), [(">=" if waiting else "==", float(m[1]))], m[2]))
    for start, end, ops, unit in marks:
        unit = (unit or "").strip()
        near = sorted(measures, key=lambda f: min(abs(f[0] - end), abs(start - f[1])) + (0 if f[1] <= start else 4))
        near = [f for f in near if not (unit == "%" and f[2][2] not in "p%") and not (unit.startswith("year") and f[2][2] != "y")
                and not (unit.startswith("mile") and f[2][2] != "mi")]
        if near:
            target = near[0][2]
            used.append(near[0])
        elif unit.startswith("year"):
            target = ("YearsAtCompany", "tenure", "y")
        elif unit == "%":
            target = (RISK, "risk score", "p")
        elif ops[0][1] >= 500:
            target = ("MonthlyIncome", "monthly salary", "$")
        else:
            spec["unclear"] = True
            continue
        if target[0] == RISK and ops[0][0] == "==":   # "risk 50%" means that or higher; scores are never round numbers
            ops = [(">=", ops[0][1])]
        conditions += [(*target, op, v / 100 if target[2] == "p" and v > 1 else v) for op, v in ops]
    if conditions:
        spec["conditions"] = conditions
        spec["condition_text"] = [q[s:e] for s, e, _, _ in marks]

    # what is being measured and how it is ranked
    rest = re.sub("|".join(re.escape(q[s:e]) for s, e, _, _ in marks), " ", q) if marks else q
    free = [f for f in measures if f not in used]
    low, high = has(rest, LOW), has(rest, HIGH)
    if low or high:
        spec["order"] = "low" if low else "high"
        place = re.search(rf"(?<!\w)(?:{LOW if low else HIGH})(?!\w)", q).start()
        ahead = [f for f in free if f[1] > place]
        if free:
            spec["measure"] = (ahead or free)[0][2]
            if spec["measure"][2] == "4" and has(q, r"unhapp\w+|dissatisf\w+|unsatisf\w+") and spec["order"] == "high":
                spec["order"] = "low"
            if has(q, r"likely to stay|safest") and has(q, r"most|more|safest"):
                spec["order"] = "low"
            if has(q, r"likely to stay") and has(q, r"least|less|unlikely"):
                spec["order"] = "high"
            if has(rest, r"worst|best"):   # for pay and ratings high is good; for risk, commute and waiting for promotion it is bad
                high_is_bad = spec["measure"][0] in (RISK, "DistanceFromHome", "YearsSinceLastPromotion")
                spec["order"] = "high" if has(rest, r"worst") == high_is_bad else "low"
            if has(q, r"newest"):
                spec["order"] = "low"
        elif has(q, r"worst|safest|riskiest"):
            spec["measure"] = (RISK, "risk score", "p")
    elif free:
        non_risk = [f for f in free if f[2][0] != RISK]
        spec["measure"] = (non_risk or free)[0][2]
    if has(q, r"attrition|turnover|churn|leave rate|quit rate") or (spec.get("status") == "left" and has(q, r"rate|percent\w*|share|proportion")):
        spec["measure"] = ("Attrition", "attrition rate", "p")
        spec.pop("status", None)
    if count:
        spec["n"] = max(1, min(20, int(count[1] or count[2])))

    # grouping: "which department…", "by role", but not "which employee … out of all departments"
    person = has(q, rf"which (?:\w+ )?(?:employees?|person|people|staff)|who|whose|(?:the )?(?:employee|person) (?:with|who)")
    for col, names in GROUPS.items():
        each = has(q, rf"(?:by|per|each|every|for each|in each|in every) (?:job )?(?:{names})")
        if each or (not person and has(q, rf"(?:which|what|compare|across|all|between|rank|list|show|of)(?: \w+)? (?:{names})")) \
                or (not person and (low or high) and has(q, names) and not has(q, rf"(?:{PEOPLE})")):
            spec["group"], spec["each_person"] = col, bool(each and (person or low or high) and has(q, PEOPLE) and not has(q, r"average|mean|median|how many"))
            break
    if has(q, r"how many|number of|count|total (?:employees|staff|people|headcount)|headcount|how big"):
        spec["op"] = "count"
    elif has(q, r"average|avg|mean|median|typical\w*|on average"):
        spec["op"] = "median" if has(q, r"median") else "average"
    elif has(q, r"total|sum"):
        spec["op"] = "total"
    elif has(q, r"percent\w*|proportion|share|what %"):
        spec["op"] = "share"
    elif person or has(q, rf"(?:{PEOPLE})|list|show"):
        spec["op"] = "list"
    return summarise_extremes(spec, [f[2] for f in free])


def summarise_extremes(spec: Dict[str, Any], named: List[Tuple[str, str, str]]) -> Dict[str, Any]:
    """ "How many have the lowest risk?", "average salary of the highest-risk people": a count or average needs a group,
    not a ranking, so "lowest risk" becomes the low-risk level and "least satisfied" becomes the lowest rating."""
    op, order, m = spec.get("op"), spec.get("order"), spec.get("measure")
    if op not in ("count", "average", "median", "share", "total") or not order or not m or m[0] == "Attrition":
        return spec
    if spec.get("group") and op != "count":
        return spec      # "which role has the lowest average salary" really is a ranking
    others = [x for x in named if x[0] != m[0]]
    if spec.get("n") or (op in ("average", "median", "total") and not others):
        spec["cannot"] = True
        return spec
    if m[0] == RISK:
        if not spec.get("Risk_Level"):
            spec["Risk_Level"] = ["Low" if order == "low" else "High"]
            spec["note"] = "I counted low risk as a score under 16%." if order == "low" else "I counted high risk as a score of 25% or more."
    else:
        spec["extreme"] = (m, order)
    for k in ("order", "measure"):
        spec.pop(k)
    if others:
        spec["measure"] = others[0]
    return spec


# ---------------------------------------------------------------- running the query
def narrow(df: pd.DataFrame, spec: Dict[str, Any], skip: str = "") -> Tuple[pd.DataFrame, List[str]]:
    said: List[str] = []
    for col in ("Department", "JobRole", "EducationField", "OverTime", "BusinessTravel", "Risk_Level"):
        if spec.get(col) and col != skip:
            df = df[df[col].isin(spec[col])]
            said.append({"OverTime": "working overtime" if spec[col] == ["Yes"] else "not working overtime",
                         "BusinessTravel": {"Travel_Frequently": "travelling often", "Travel_Rarely": "travelling rarely", "Non-Travel": "not travelling"}
                         .get(spec[col][0], "") if len(spec[col]) == 1 else "travelling for work",
                         "Risk_Level": f"at {spec[col][0].lower()} risk"}.get(col, " or ".join(spec[col])))
    for col, label, unit, op, v in spec.get("conditions", []):
        s = df[col]
        df = df[{">": s > v, "<": s < v, ">=": s >= v, "<=": s <= v, "==": s == v}[op]]
        said.append(f"{label} {dict(zip(('>', '<', '>=', '<=', '=='), ('over', 'under', 'at least', 'at most', 'exactly')))[op]} {show(v, unit)}")
    return df, said


def person_line(r: Any, measure: Tuple[str, str, str]) -> str:
    extra = "" if measure[0] == RISK else f", {measure[1]} {show(float(r[measure[0]]), measure[2])}"
    risk = "already left" if r["Attrition"] == "Yes" else f"{r[RISK]:.1%} risk"
    return f"{r['Employee_Display_ID']} ({r['JobRole']}): {risk}{extra}"


def value_of(df: pd.DataFrame, everyone: pd.DataFrame, measure: Tuple[str, str, str], median: bool = False) -> float:
    if measure[0] == "Attrition":
        return float((everyone["Attrition"] == "Yes").mean())
    return float(df[measure[0]].median() if median else df[measure[0]].mean())


def run(spec: Dict[str, Any], df: pd.DataFrame) -> str:
    risk = (RISK, "risk score", "p")
    measure, op, order = spec.get("measure"), spec.get("op"), spec.get("order")
    rows, said = narrow(df, spec)
    gone = spec.get("status") == "left"
    pool = rows[rows["Attrition"] == ("Yes" if gone else "No")]
    if spec.get("cannot"):
        return ("I can't combine that ranking with a count or average. Try “average salary of high risk employees”, "
                "“which role has the lowest average salary” or “top 10 highest risk employees”.")
    if spec.get("extreme") and not pool.empty:
        (c, label, unit), way = spec["extreme"]
        edge = pool[c].min() if way == "low" else pool[c].max()
        pool, rows = pool[pool[c] == edge], rows[rows[c] == edge]
        said.append(f"{'lowest' if way == 'low' else 'highest'} {label}, {show(float(edge), unit)}")
    subject = ("Past leavers" if gone else "Current employees") + (f" ({'; '.join(said)})" if said else "")
    if spec.get("unclear") and not spec.get("conditions"):
        return "I can see a number but not what it refers to. Try “tenure under 2 years”, “commute over 20 miles” or “salary above 5000”."

    # several departments or roles named, or "by department": one line per group
    col = spec.get("group") or next((c for c in ("JobRole", "Department") if len(spec.get(c, [])) > 1), None)
    if col and not (op == "list" and order and not spec.get("group")):
        traits = [k for k in ("OverTime", "BusinessTravel", "Risk_Level", "conditions", "EducationField") if spec.get(k)]
        if spec.get("Risk_Level") and measure == risk:
            measure = None
        if order and traits and not measure and not spec.get("each_person") and not gone:
            base = narrow(df, {k: v for k, v in spec.items() if k in ("Department", "JobRole")})[0]
            sizes = base[base["Attrition"] == "No"][col].value_counts()
            part = pool[col].value_counts().reindex(sizes.index, fill_value=0)
            share = (part / sizes).sort_values(ascending=order == "low")
            return (f"{share.index[0]} has the {'lowest' if order == 'low' else 'highest'} share. Current employees ({'; '.join(said)}):\n"
                    + "\n".join(f"• {k}: {v:.0%} ({part[k]:,} of {sizes[k]:,})" for k, v in share.items()))
        if spec.get("each_person"):
            m = measure or risk
            if m[0] == "Attrition":
                m = risk
            best = pool.sort_values(m[0], ascending=order == "low").groupby(col, sort=True).head(1).sort_values(col)
            return f"{'Lowest' if order == 'low' else 'Highest'} {m[1]} in each {'department' if col == 'Department' else 'role'}:\n" + \
                "\n".join(f"• {r[col]}: {person_line(r, m)}" for _, r in best.iterrows())
        lines = []
        for name, every in rows.groupby(col):
            part = every[every["Attrition"] == ("Yes" if gone else "No")]
            if part.empty:
                continue
            if op in ("count", "list") and not measure or op == "count" or gone:
                lines.append((len(part), f"{name}: {len(part):,}"))
            elif measure:
                v = value_of(part, every, measure, op == "median")
                tail = f" ({int((part['Risk_Level'] == 'High').sum())} of {len(part):,} at high risk)" if measure[0] == RISK else ""
                lines.append((v, f"{name}: {show(v, measure[2], True)}{tail}"))
            else:
                high = (part["Risk_Level"] == "High").mean()
                lines.append((high, f"{name}: {len(part):,} current employees, {high:.0%} at high risk, average score {part[RISK].mean():.1%}, "
                                    f"past attrition {(every['Attrition'] == 'Yes').mean():.0%}, average salary ${part['MonthlyIncome'].mean():,.0f}"))
        if not lines:
            return f"No one matches: {subject}."
        lines.sort(key=lambda x: x[0], reverse=order != "low")
        counting = op == "count" or gone or (op == "list" and not measure)
        title = "Number of " + subject[0].lower() + subject[1:] if counting else \
            f"{'Median' if op == 'median' else 'Average'} {measure[1]}" if measure and measure[0] != "Attrition" else \
            "Past attrition rate" if measure else "Comparison"
        if measure and not counting and said and not any(len(spec.get(c, [])) > 1 for c in ("JobRole", "Department")):
            title += f" ({'; '.join(said)})"
        first = f"{lines[0][1].split(':')[0]} is {'lowest' if order == 'low' else 'highest'}. " if order and len(lines) > 1 else ""
        return f"{first}{title}:\n" + "\n".join(f"• {t}" for _, t in lines)

    if measure and measure[0] == "Attrition":
        if rows.empty:
            return "No employees match that."
        left = int((rows["Attrition"] == "Yes").sum())
        return f"Past attrition{f' ({chr(59).join(said)})' if said else ''}: {left:,} of {len(rows):,} employees on record left ({left / len(rows):.1%})."
    if op == "share":
        base_spec = {k: v for k, v in spec.items() if k in ("Department", "JobRole")}
        traits = [k for k in ("OverTime", "Risk_Level", "BusinessTravel", "conditions", "EducationField", "extreme") if spec.get(k)]
        base = narrow(df, base_spec)[0] if traits else df
        base = base[base["Attrition"] == ("Yes" if gone else "No")]
        if not said:
            return HELP
        return f"{subject}: {len(pool):,} of {len(base):,} ({len(pool) / max(len(base), 1):.1%})."
    if pool.empty:
        return f"No one matches: {subject}."
    if order and not measure:
        return "Ranked by what? I can use risk, salary, tenure, commute, satisfaction, work-life balance, experience or time since promotion."
    if op == "count":
        more = f" Another {int((rows['Attrition'] == 'Yes').sum()):,} on record have already left." if not said and not gone else ""
        return f"{subject}: {len(pool):,}.{more}"
    if op == "total" and measure and measure[2] == "$":
        return f"{subject}: total {measure[1]} is {show(float(pool[measure[0]].sum()), '$')}, across {len(pool):,} people."
    if op in ("average", "median"):
        m = measure or risk
        return f"{subject}: {op} {m[1]} is {show(value_of(pool, rows, m, op == 'median'), m[2], True)}, across {len(pool):,} people."
    if order or op == "list" or spec.get("Risk_Level") or spec.get("conditions"):
        if not (said or order or gone or measure):
            return HELP
        m = measure or risk
        if gone and m[0] == RISK:   # no risk ranking for people who have already left
            return f"{subject}: {len(pool):,}. Risk scores only matter for current staff. You can ask for their average salary or tenure, or the attrition rate."
        low = order == "low" or (order is None and spec.get("Risk_Level") == ["Low"])
        n = spec.get("n", 3 if order else 5)
        top = pool.sort_values([m[0], RISK], ascending=[low, False]).head(n)
        ties = int((pool[m[0]] == top.iloc[0][m[0]]).sum())
        text = f"{subject}: {len(pool):,} in all. {'Lowest' if low else 'Highest'} {m[1]}:\n" + "\n".join(f"• {person_line(r, m)}" for _, r in top.iterrows())
        if ties > n:
            text += f"\n{ties:,} people share the {'lowest' if low else 'highest'} value; these have the highest risk among them."
        if low and m[0] == RISK:
            text += "\nA low score doesn't mean someone is settled: the model misses some leavers."
        return text
    if measure and measure[0] != RISK:
        a = value_of(pool, rows, measure)
        stayed, left = df[df["Attrition"] == "No"][measure[0]].mean(), df[df["Attrition"] == "Yes"][measure[0]].mean()
        return (f"{subject}: average {measure[1]} is {show(a, measure[2], True)} (from {show(float(pool[measure[0]].min()), measure[2])} "
                f"to {show(float(pool[measure[0]].max()), measure[2])}). Company-wide, people who left averaged {show(left, measure[2], True)} "
                f"and people who stayed {show(stayed, measure[2], True)}.")
    if said or measure:
        high = int((pool["Risk_Level"] == "High").sum())
        return (f"{subject}: {len(pool):,} people, {high:,} at high risk ({high / len(pool):.0%}), average score {pool[RISK].mean():.1%}. "
                f"Past attrition for this group was {(rows['Attrition'] == 'Yes').mean():.0%}.")
    return HELP


# ---------------------------------------------------------------- people
def about_person(q: str, r: pd.Series, df: pd.DataFrame) -> str:
    eng, eid = common.engine(), r["Employee_Display_ID"]
    asked = list(dict.fromkeys(f[2] for f in find_measures(q) if f[2][0] not in (RISK, "Replacement_Cost_At_Risk")))
    change = re.search(r"what if|\bif\b|suppose|stops?\b|stopped|gets?\b|gave|give", q)
    if change and r["Attrition"] == "No":
        new, notes = r.to_dict(), []
        if has(q, r"overtime"):
            on = has(q, r"starts?|started|begins?|works|worked|does") and not has(q, r"stop\w*|no|not|without|doesn't|didn't|less|reduce\w*")
            new["OverTime"] = "Yes" if on else "No"
            notes.append("working overtime" if on else "no overtime")
        pct = re.search(r"(\d{1,3}) ?(?:%|percent)", q)
        if pct and has(q, r"raise|rise|increase|salary|pay|hike|more"):
            p = min(int(pct[1]), 100)
            new["MonthlyIncome"], new["PercentSalaryHike"] = int(r["MonthlyIncome"] * (1 + p / 100)), min(30, int(r["PercentSalaryHike"]) + p)
            notes.append(f"a {p}% raise")
        if has(q, r"promot\w+"):
            new["YearsSinceLastPromotion"], new["JobLevel"] = 0, min(5, int(r["JobLevel"]) + 1)
            notes.append("a promotion")
        if notes:
            before = float(r[RISK])
            after = min(max(before + common.predict(eng, new) - common.predict(eng, r.to_dict()), 0), 1)
            return (f"{eid} with {' and '.join(notes)}: {before:.1%} → {after:.1%} ({(after - before) * 100:+.1f} points). "
                    "This is the model's estimate, not a guaranteed effect.")
        return "I can test three changes: overtime, a raise in percent, or a promotion. For example: “What if EMP-2021 gets a 10% raise?” The What if tab has more."
    facts = [f"{label} {show(float(r[col]), unit)}" for col, label, unit in asked]
    if has(q, r"overtime"):
        facts.append(f"overtime: {r['OverTime'].lower()}")
    if has(q, r"role|job title|department|work as") and not facts:
        facts.append(f"{r['JobRole']} in {r['Department']}")
    if facts:
        return f"{eid}: {'; '.join(facts)}."
    if r["Attrition"] == "Yes":
        return f"{eid} ({r['JobRole']}) has already left, so there is no current risk to act on."
    if has(q, r"what (?:should|can|could|to)|how (?:can|do|to)|recommend\w*|actions?|help|retain|keep|reduce|steps?|suggest\w*"):
        return f"Suggested next steps for {eid}:\n" + "\n".join(f"• {a}" for a in explain_employee_risk(r, df)["recommended_actions"])
    ranked = sorted(common.explanation(eid, eng)["all_attributions"], key=lambda a: -a["impact_pct_points"])
    part = lambda items: ", ".join(f"{a['feature']} ({a['impact_pct_points']:+.1f})" for a in items)
    up, down = [a for a in ranked[:3] if a["impact_pct_points"] > 0], [a for a in ranked[::-1][:2] if a["impact_pct_points"] < 0]
    return (f"{eid} ({r['JobRole']}, {r['Department']}) scores {r[RISK]:.1%}, {r['Risk_Level'].lower()} risk."
            + (f"\nRaising it: {part(up)}." if up else "") + (f"\nLowering it: {part(down)}." if down else "")
            + "\nFigures are SHAP points for the final model.")


# ---------------------------------------------------------------- the model and the project
GLOSSARY = {
    "recall": "Recall is the share of people who really left that the model flagged. Higher means fewer missed leavers.",
    "precision": "Precision is the share of the model's alerts that were right. Higher means fewer false alarms.",
    "f1(?: score)?": "F1 combines recall and precision into one number from 0 to 1. It is only high when both are.",
    "roc(?:[- ]auc)?|auc": "ROC-AUC is the chance that the model scores a random leaver above a random stayer. 0.5 is guessing, 1 is perfect.",
    "pr[- ]auc": "PR-AUC summarises precision across all recall levels. Guessing would score about the share of leavers, 0.16 here.",
    "attrition(?: rate)?": "Attrition is when employees leave. The attrition rate is the share of people on record who left: 16.1% in this dataset.",
}


def about_project(q: str, df: pd.DataFrame) -> Optional[str]:
    eng = common.engine()
    if has(q, r"gender|women|woman|men|man|males?|females?|age|aged|ages|old|older|young\w*|marital|married|single|divorced|fair\w*|bias\w*|discriminat\w*"):
        g = common.evaluation(eng)["subgroups"]
        return ("Age, gender and marital status are not model inputs, and I don't list or rank people by them. They are only used to check fairness. "
                "Share of leavers caught in testing:\n" + "\n".join(f"• {k}: {v['recall']:.0%} of {v['n_pos']}" for k, v in g.items())
                + "\nGroups are small, so treat these as rough.")
    for term, meaning in GLOSSARY.items():
        if re.search(rf"(?:what(?:'s| is| does| are)|explain|define|meaning of)(?: the| a| an)? (?:{term})(?: means?)?\W*$", q):
            return meaning
    if has(q, r"shap"):
        return ("SHAP splits a score into the push from each factor. Red bars raise the risk, blue bars lower it, and together with the "
                "average risk they add up to the model's estimate. It shows association, not cause.")
    if has(q, r"random forest|logistic(?: regression)?|rf|lr|which model|(?:both|two|compare(?: the)?) models?|better model|best model"):
        lines = []
        for e in ENGINES:
            ev = common.evaluation(e)
            o = ev["at_operating_threshold"]
            lines.append(f"• {ENGINES[e]['short']}: recall {o['recall']:.0%}, precision {o['precision']:.0%}, F1 {o['f1']:.2f}, ROC-AUC {ev['roc_auc']:.3f}, PR-AUC {ev['pr_auc']:.3f}")
        return (f"Tested on {ev['n_holdout']} employees the models never saw:\n" + "\n".join(lines)
                + f"\nIn use now: {ENGINES[eng]['short']}. The test group is small, so small gaps may be chance.")
    if has(q, r"threshold|cut-?off|risk levels?|what (?:is|does|counts as|makes)(?: \w+){0,2} (?:high|medium|low)[- ]risk(?: mean)?"):
        return f"High risk is 25% or more, medium is 16–25%, low is under 16%. The {ENGINES[eng]['short']} alert threshold is {engine_threshold(eng):.0%}, chosen on training data only."
    if has(q, r"accura\w*|recall|precision|f1|roc|auc|reliab\w*|trust\w*|model|how (?:good|well)|predictions?"):
        ev = common.evaluation(eng)
        o = ev["at_operating_threshold"]
        acc = (ev["n_holdout"] - o["fp"] - o["fn"]) / ev["n_holdout"]
        return (f"{ENGINES[eng]['short']} caught {o['tp']} of {ev['n_leavers']} leavers in the test group ({o['recall']:.0%} recall), and "
                f"{o['precision']:.0%} of its alerts were right. F1 is {o['f1']:.2f}, ROC-AUC {ev['roc_auc']:.3f}. Plain accuracy is {acc:.0%}, but "
                f"always answering “stays” would score {1 - ev['n_leavers'] / ev['n_holdout']:.0%}, so recall and F1 matter more.")
    if has(q, r"data ?sets?|data|records?|rows|kaggle|ibm"):
        return (f"The main data is the IBM HR Analytics dataset: {len(df):,} employee records, {int((df['Attrition'] == 'Yes').sum())} of whom left. It is fictional "
                "data made by IBM and has no dates. A second dataset, Job Change of Data Scientists, is on the Model page.")
    if has(q, r"driv\w*|factors?|causes?|reasons?|why|affects?|influences?|important features?|features?"):
        top = common.global_drivers(eng).head(5)
        return ("What moves scores most (average SHAP points):\n" + "\n".join(f"• {r.display_feature}: {r.mean_abs_prob_impact * 100:.1f}" for r in top.itertuples())
                + "\nThese are associations, not proven causes.")
    if has(q, r"how (?:can|do|to|should|could)(?: \w+){0,3} (?:reduce|lower|retain|keep|prevent|stop|improve)|recommend\w*|retain|what (?:should|can|could) (?:we|i|managers?|hr) do|suggest\w*|advice|prevent"):
        return ("What managers can do:\n• Overtime: cap long stretches and rebalance work early.\n• First two years: pair new hires with a mentor and check in at 90 days.\n"
                "• Pay: compare high-risk roles with market rates.\n• Growth: hold a career talk after four years without a promotion.\nFor one person, ask “What should we do for EMP-2021?”")
    return None


STOP = r"""a|an|the|is|are|was|were|be|been|being|am|do|does|did|done|has|have|had|having|of|in|on|at|to|for|from|by|with|without|and|or|but|not|no|than
 |as|if|that|this|these|those|there|their|they|them|it|its|i|me|my|we|our|us|you|your|can|could|would|should|will|may|might|please|tell|show|give|list|name
 |find|get|see|know|want|need|ask|asked|mean|meant|said|about|out|all|any|some|each|every|per|which|what|what's|who|who's|whose|whom|how|many|much|when|where|why
 |number|count|total|sum|average|avg|mean|median|typical|typically|percent|percentage|proportion|share|rate|rates|current|currently|now|still|company|companywide
 |organisation|organization|overall|whole|entire|work|works|worked|working|job|jobs|hours|extra|overtime|over|time|travel|travels|travelling|traveling|travelled
 |frequently|often|rarely|sometimes|lot|left|leave|leaves|leaving|leavers?|quit|resigned|former|stay|stays|stayed|already|gone|because|due|attrition|turnover|churn
 |high|medium|moderate|low|level|levels|more|less|very|really|just|only|also|same|compare|compared|comparison|versus|vs|between|across|rank|ranking|order|sorted
 |value|group|groups|status|field|background|education|studied|years?|old|miles?|percent|hasn't|haven't|hadn't|don't|doesn't|didn't|isn't|aren't|never|ones?
 |first|top|headcount|big|doing|going|likely|details?|info|information|data|anyone|someone|get|gets|getting|make|makes|money|last|their|so|far|here|i'm|okay|hey|hi|self|own|too
 |match|matching|right|today|long|people's|employee's|risk|possible|case|cost|costs|using|based|yes|risky"""


def not_understood(q: str, spec: Dict[str, Any]) -> List[str]:
    """Words that played no part in the query, so the answer can say so instead of quietly ignoring them."""
    text = re.sub("|".join(re.escape(t) for t in spec.get("condition_text", [])) or r"(?!)", " ", q)
    known = [p for p, *_ in MEASURES] + [*DEPARTMENTS.values(), *ROLES.values(), *FIELDS.values(), *GROUPS.values(), HIGH, LOW, OVER, UNDER, PEOPLE]
    for pattern in known + [re.sub(r"\s+", "", STOP)]:
        text = re.sub(rf"(?<!\w)(?:{pattern})(?!\w)", " ", text)
    return [w for w in re.findall(r"[a-z][a-z'-]{2,}", text)]


def relationship(q: str, df: pd.DataFrame) -> Optional[str]:
    """ "Does salary affect attrition?": the recorded attrition rate at different levels of that measure."""
    if not has(q, r"affects?|impacts?|influences?|matters?|relat\w+|correlat\w+|linked?|(?:leave|quit)s? (?:more|less)(?: often)?|(?:more|less) likely to (?:leave|quit)|effect"):
        return None
    found = [f[2] for f in find_measures(q) if f[2][0] not in (RISK, "Replacement_Cost_At_Risk")]
    left = df["Attrition"] == "Yes"
    if not found:
        return overtime_insight(df) if has(q, r"overtime") else None
    col, label, unit = found[0]
    bands = df[col] if df[col].nunique() <= 6 else pd.qcut(df[col], 4, duplicates="drop")
    lines = []
    for _, part in df.groupby(bands, observed=True):
        low, high = float(part[col].min()), float(part[col].max())
        where = show(low, unit) if low == high else f"{show(low, unit)} to {show(high, unit)}"
        lines.append(f"• {where}: {left[part.index].mean():.0%} left ({len(part)} people)")
    return f"Recorded attrition by {label}:\n" + "\n".join(lines) + "\nThis is a pattern in the data, not proof of cause."


def overtime_insight(df: pd.DataFrame) -> str:
    left = (df["Attrition"] == "Yes").groupby(df["OverTime"]).mean()
    yes, no = float(left.get("Yes", 0)), float(left.get("No", 0))
    return (f"{yes:.0%} of employees working overtime left, compared with {no:.0%} of those who did not. "
            + ("Workload is a good first conversation." if yes > no else "Overtime does not stand out here."))


# ---------------------------------------------------------------- entry point
def respond(question: str, context: Optional[Dict[str, Any]] = None) -> Tuple[str, Dict[str, Any]]:
    """Answer a question. `context` is what the previous call returned, so follow-ups like "and in HR?" work."""
    context = context or {}
    q = clean(question)
    df = common.scored_employees(common.engine())

    ids = [f"EMP-{int(n):04d}" for n in re.findall(r"\b(?:emp(?:loyee)?|id)[-\s#:]*(?:id |number |no\.? )?(\d{1,4})\b", q)]
    words = len(q.split())
    if context.get("spec") and re.fullmatch(r"\W*(?:and |so |ok )?(?:who are (?:they|those|these)(?: people| employees)?|(?:list|show|name)(?: me)? (?:them|those|these)(?: all)?|which ones?|who)\W*", q):
        spec = {**{k: v for k, v in context["spec"].items() if k not in ("note", "group", "each_person")}, "op": "list"}
        text = run(spec, df)
        first = re.search(r"EMP-\d{4}", text)
        return text, {"spec": spec, **({"id": first[0]} if first else {})}
    if not ids and context.get("id") and (has(q, r"he|she|him|her|his|hers|this (?:person|employee|one)|that (?:person|employee|one)|same (?:person|employee)")
                                          or (has(q, r"they|them|their|why|what if") and words <= 9 and not has(q, r"people|employees|model|department"))):
        ids = [context["id"]]
    if ids:
        found = {i: df[df["Employee_Display_ID"] == i] for i in dict.fromkeys(ids)}
        q_rest = re.sub(r"\b(?:emp(?:loyee)?|id)[-\s#:]*\d{1,4}\b", "", q)
        text = "\n\n".join(f"I can't find {i} in the data." if r.empty else about_person(q_rest, r.iloc[0], df) for i, r in list(found.items())[:3])
        return text, {"id": ids[0]}
    if re.fullmatch(r"\W*(?:hi+|hello|hey+|good (?:morning|afternoon|evening))(?: there)?\W*", q):
        return "Hello! Ask me about people, departments, pay, overtime or the model.", context
    if re.fullmatch(r"\W*(?:ok(?:ay)?|thanks?(?: you)?|thank u|great|nice|cool)(?: .{0,12})?\W*", q):
        return "You're welcome.", context
    if re.fullmatch(r"\W*(?:help|what can (?:you|i) (?:do|ask).*|who are you.*)\W*", q):
        return HELP.replace("I didn't understand that. ", ""), context

    if has(q, r"fire|sack|dismiss|terminate|lay ?offs?|lay off|punish|demote|pay cuts?|discipline|hire|hiring|recruit\w*"):
        return ("I can't help with that. These scores are for supportive conversations only, never for hiring, discipline, pay cuts or dismissal. "
                "I can suggest ways to support someone instead."), context
    if re.search(r"\b(?:in|since|during|before|after) (?:19|20)\d\d\b|\b(?:last|this|next|past) (?:month|quarter|week|year)\b|yesterday|tomorrow|\bwhen (?:did|will)\b", q) and not has(q, r"training\w*"):
        return "The dataset has no dates, so I can't answer anything about a point in time. I can compare people by tenure instead.", context
    link = relationship(q, df)
    if link:
        return link, context
    if has(q, r"overtime") and has(q, r"attrition|turnover|left|leavers") and has(q, r"by|vs|versus|with and without|compare"):
        return overtime_insight(df), context

    spec = parse(q)
    follow = re.match(r"\W*(?:and|what about|how about|no|but|i (?:ask(?:ed)?|mean|meant|said|want(?:ed)?)|only|just|same)\b", q) \
        or (words <= 5 and re.match(r"\W*(?:in|for|with|from|by)\b|.*\b(?:only|instead)\W*$", q))
    if follow and spec and context.get("spec"):
        old = {k: v for k, v in context["spec"].items() if k not in ("condition_text", "note", "cannot", "extreme")}
        if has(q, r"top \d+") and old.get("order") and not has(re.sub(r"\btop\b", "", q), f"{HIGH}|{LOW}"):
            spec["order"] = old["order"]   # "and top 2" changes how many, not the direction
        if "Risk_Level" in spec and "order" not in spec:
            old.pop("order", None)
        if "order" in spec:
            old.pop("Risk_Level", None)
        if "Department" in spec and "JobRole" not in spec:
            old.pop("JobRole", None)
        if "JobRole" in spec and "Department" not in spec:
            old.pop("Department", None)
        if spec.get("measure", ("",))[0] == RISK and "Risk_Level" in spec:
            spec.pop("measure")
        if ("Department" in spec or "JobRole" in spec) and "group" not in spec:
            old.pop("group", None)
        spec = {**old, **spec}
    else:
        # a question about the model or project, unless it clearly asks about people or groups
        about_people = any(k in spec for k in ("order", "group", "conditions", "JobRole", "Department", "Risk_Level", "OverTime", "status")) \
            or spec.get("op") in ("count", "average", "median", "share")
        define = any(re.search(rf"(?:what(?:'s| is| does| are)|explain|define|meaning of)(?: the| a| an)? (?:{t})(?: means?)?\W*$", q) for t in GLOSSARY)
        sensitive = define or has(q, r"gender|women|woman|men|man|males?|females?|age|aged|older|young\w*|marital|married|divorced|fair\w*|bias\w*")
        general = has(q, r"shap|random forest|logistic(?: regression)?|rf|lr|recall|precision|f1|auc|accura\w*|models?|thresholds?|data ?sets?|drivers?|factors?|features?|records|"
                         r"what (?:is|does|counts as|makes)(?: \w+){0,2} (?:high|medium|low)[- ]risk(?: mean)?|"
                         r"why (?:do|are|did)|causes?|reasons?|how (?:can|do|should|could) (?:we|i|managers?)|recommend\w*|what (?:should|can|could) (?:we|i|managers?|hr) do|prevent|retain")
        if sensitive or general or not about_people:
            text = about_project(q, df)
            if text and (sensitive or general or not spec):
                return text, context
    if not spec:
        return HELP, context
    if set(spec) <= {"OverTime"}:
        return overtime_insight(df), {"spec": spec}
    unknown = not_understood(q, spec)
    if unknown and not set(spec) - {"op", "order", "n"}:
        return HELP, context
    text = run(spec, df)
    if text == HELP:
        return HELP, context
    if spec.get("note"):
        text += "\n" + spec["note"]
    if has(q, r"should") and has(q, r"promot\w+"):
        text = "I can't decide who to promote; that needs people who know the work. These are the longest waits since a promotion.\n" + text
    if has(q, r"because|due to"):
        text += "\nThe data doesn't record why people left, so this is an association, not a cause."
    if unknown:
        text += f"\nI didn't understand “{' '.join(unknown[:5])}”, so it isn't part of this answer."
    first = re.search(r"EMP-\d{4}", text)
    return text, {"spec": spec, **({"id": first[0]} if first else {})}


def answer(question: str) -> str:
    return respond(question)[0]
