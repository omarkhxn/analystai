"""Step 4: turn a question into an analysis plan (a small dict).

Two planners produce the same plan format:
  * rule_based_plan(): keywords and column names. Always available.
  * claude_plan(): asks Claude for the plan as JSON. Needs a key.
Either way, validate_plan() checks the plan against the real columns before
anything runs. A plan that fails validation is rejected and the rule-based
planner is used instead.

Plan formats:
  {"method": "compare_groups", "outcome": col, "group": col, "levels": [a, b], "test": "auto"}
  {"method": "trend", "outcome": col, "time": col}
  {"method": "correlation", "x": col, "y": col}
  {"method": "unsupported", "reason": text}
"""
import json
import re

from . import llm
from .profile import guess_key_columns

METHODS = {"compare_groups", "trend", "correlation"}
TESTS = {"auto", "welch", "mannwhitney"}

TREND_WORDS = ["trend", "over time", "growth", "grow", "increas", "decreas", "monthly",
               "month by month", "chang", "rising", "falling", "declin"]
CORRELATION_WORDS = ["relat", "correlat", "associat", "depend", "affect", "linked",
                     "connected", "drive", "impact", "go with"]
IGNORE_NAME_PARTS = {"id", "date", "number", "no"}


def stem(word):
    """Crude plural/tense trimming so 'orders' matches 'order'."""
    if word.endswith("ing") and len(word) > 5:
        word = word[:-3]
    elif word.endswith("ed") and len(word) > 4:
        word = word[:-2]
    elif word.endswith("s") and len(word) > 3:
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2]:
        word = word[:-1]
    return word


def words(text):
    return [stem(w) for w in re.findall(r"[a-z]+", text.lower())]


def mentioned(question, names):
    """Names whose words appear in the question, in order of first mention."""
    q = words(question)
    found = []
    for name in names:
        parts = [stem(p) for p in re.findall(r"[a-z]+", str(name).lower())
                 if p not in IGNORE_NAME_PARTS]
        positions = [q.index(p) for p in parts if p in q]
        if positions:
            found.append((min(positions), name))
    return [name for _, name in sorted(found, key=lambda t: t[0])]


def pick_method(question):
    q = question.lower()
    if any(w in q for w in TREND_WORDS):
        return "trend"
    if any(w in q for w in CORRELATION_WORDS):
        return "correlation"
    return "compare_groups"


def _levels_for(df, group, question):
    """Choose the two groups to compare. Returns (levels, note)."""
    counts = df[group].value_counts()
    q = question.lower()
    named = [v for v in counts.index if re.search(rf"\b{re.escape(str(v).lower())}s?\b", q)]
    if len(named) >= 2:
        return named[:2], ""
    if len(counts) == 2:
        return list(counts.index), ""
    top_two = list(counts.index[:2])
    return top_two, (f"'{group}' has {len(counts)} groups. Only the two largest "
                     f"({top_two[0]}, {top_two[1]}) are compared. No other pairs are tested.")


def rule_based_plan(question, df, prof):
    kinds = {c["name"]: c["kind"] for c in prof["columns"]}
    keys = set(guess_key_columns(df))
    numeric = [c for c in df.columns if kinds[c] == "numeric" and c not in keys]
    categories = [c for c in df.columns if kinds[c] == "category"]
    dates = [c for c in df.columns if kinds[c] == "date"]
    method = pick_method(question)
    numeric_named = mentioned(question, numeric)

    def fail(reason):
        return {"method": "unsupported", "reason": reason, "source": "rules"}

    if method == "trend":
        if not dates:
            return fail("The question is about a trend but no date column was found.")
        if not numeric_named:
            return fail("Name the number to track over time, e.g. one of: " + ", ".join(numeric))
        return {"method": "trend", "outcome": numeric_named[0], "time": dates[0], "source": "rules",
                "rationale": "Trend words in the question. Monthly averages plus a straight-line fit."}

    if method == "correlation":
        if len(numeric_named) < 2:
            return fail("Name two number columns to relate, e.g. two of: " + ", ".join(numeric))
        return {"method": "correlation", "x": numeric_named[0], "y": numeric_named[1],
                "source": "rules",
                "rationale": "Relationship words in the question. Correlation with a caveat."}

    # compare groups: find the number, then the grouping column
    if not numeric_named:
        return fail("Name the number to compare, e.g. one of: " + ", ".join(numeric))
    group = None
    by_name = mentioned(question, categories)
    if by_name:
        group = by_name[0]
    else:  # the question may name group VALUES ("online orders vs store orders")
        q = question.lower()
        best = 0
        for c in categories:
            hits = sum(bool(re.search(rf"\b{re.escape(str(v).lower())}s?\b", q))
                       for v in df[c].dropna().unique())
            if hits > best:
                group, best = c, hits
    if group is None:
        return fail("Could not tell which groups to compare. Name a category column or two of its values.")
    levels, note = _levels_for(df, group, question)
    return {"method": "compare_groups", "outcome": numeric_named[0], "group": group,
            "levels": [str(v) for v in levels], "test": "auto", "source": "rules",
            "rationale": "Comparison words or group values in the question. The test is chosen "
                         "from the data (Welch t-test if roughly normal, otherwise Mann-Whitney)."
                         + (" " + note if note else "")}


def validate_plan(plan, df, prof):
    """Return a list of problems. Empty list = the plan can run."""
    kinds = {c["name"]: c["kind"] for c in prof["columns"]}
    problems = []

    def need(col, kind):
        if col not in kinds:
            problems.append(f"column '{col}' does not exist")
        elif kinds[col] != kind:
            problems.append(f"column '{col}' is {kinds[col]}, needs {kind}")

    method = plan.get("method")
    if method not in METHODS:
        return [f"method '{method}' is not one of {sorted(METHODS)}"]
    if method == "compare_groups":
        need(plan.get("outcome"), "numeric")
        need(plan.get("group"), "category")
        if plan.get("test", "auto") not in TESTS:
            problems.append(f"test '{plan.get('test')}' is not one of {sorted(TESTS)}")
        levels = plan.get("levels", [])
        if plan.get("group") in kinds and kinds[plan["group"]] == "category":
            present = {str(v) for v in df[plan["group"]].dropna().unique()}
            if len(levels) != 2 or len(set(levels)) != 2 or not set(map(str, levels)) <= present:
                problems.append("levels must be two different values that exist in the group column")
    elif method == "trend":
        need(plan.get("outcome"), "numeric")
        need(plan.get("time"), "date")
    elif method == "correlation":
        need(plan.get("x"), "numeric")
        need(plan.get("y"), "numeric")
        if plan.get("x") == plan.get("y"):
            problems.append("x and y must be different columns")
    return problems


PLAN_SYSTEM = """You are a careful data analyst. Propose ONE analysis for the question.
Reply with JSON only, no other text. Use only column names from the summary.
Allowed formats:
{"method": "compare_groups", "outcome": <numeric column>, "group": <category column>,
 "levels": [<value>, <value>], "test": "auto" | "welch" | "mannwhitney", "rationale": <short text>}
{"method": "trend", "outcome": <numeric column>, "time": <date column>, "rationale": <short text>}
{"method": "correlation", "x": <numeric column>, "y": <numeric column>, "rationale": <short text>}
If the question cannot be answered with these, reply {"method": "unsupported", "reason": <text>}."""


def parse_json(text):
    """Pull the first JSON object out of a reply (models sometimes add fences)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start:end + 1])


def claude_plan(question, prof, client=None):
    """Ask Claude. Returns (plan, ai_record). Raises if the reply is not JSON."""
    user = json.dumps(llm.plan_payload(question, prof))
    reply = llm.call_claude(PLAN_SYSTEM, user, client)
    ai_record = {"model": llm.MODEL, "system": PLAN_SYSTEM, "prompt": user, "response": reply}
    plan = parse_json(reply)
    plan["source"] = "claude"
    return plan, ai_record


def make_plan(question, df, prof, use_ai, client=None):
    """Plan with Claude if allowed, check it, else fall back to rules.

    Returns {"plan", "planner", "notes", "ai"}.
    """
    notes, ai_record = [], None
    if use_ai and (client is not None or llm.have_key()):
        try:
            plan, ai_record = claude_plan(question, prof, client)
            problems = [plan.get("reason", "unsupported")] if plan.get("method") == "unsupported" \
                else validate_plan(plan, df, prof)
            if not problems:
                return {"plan": plan, "planner": "claude", "notes": notes, "ai": ai_record}
            notes.append("Claude's plan was rejected: " + "; ".join(problems) + ". Using the rule-based planner.")
        except Exception as error:  # network, bad JSON, anything: never stop the run
            notes.append(f"Claude planning failed ({type(error).__name__}). Using the rule-based planner.")
    elif use_ai:
        notes.append("No ANTHROPIC_API_KEY set. Using the rule-based planner.")
    plan = rule_based_plan(question, df, prof)
    if plan["method"] != "unsupported":
        problems = validate_plan(plan, df, prof)
        if problems:
            plan = {"method": "unsupported", "reason": "; ".join(problems), "source": "rules"}
    return {"plan": plan, "planner": "rules", "notes": notes, "ai": ai_record}
