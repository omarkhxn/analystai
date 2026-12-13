"""`analystai.py ask <run_folder> "question"`: answer from the log only.

With a key: Claude gets the log and the question, and must cite entries.
Without a key: keyword search over the log.
Either way the question and answer are appended to the log.
"""
import re
from pathlib import Path

from . import llm
from .planner import stem
from .runlog import RunLog, read_log

STOP = set("a an the is are was were be been do did does why how what which who when where "
           "you your i me my we it its of to in on at for and or but this that these those "
           "with from as by about not no can could should would will have has had".split())

# a question word -> other stems that mean the same thing in this log
SYNONYMS = {
    "drop": ["remov", "duplic", "delet", "copie"],
    "remov": ["drop", "duplic", "delet"],
    "delet": ["drop", "remov", "duplic"],
    "row": ["duplic", "drop"],
    "clean": ["fix", "relabel", "chang"],
    "chang": ["clean", "relabel", "fix"],
    "wrong": ["math", "mismatch", "fail"],
    "sure": ["interval", "confiden", "uncertain"],
    "uncertain": ["interval", "confiden"],
    "test": ["welch", "mann", "whitney", "assum"],
    "method": ["welch", "mann", "whitney", "plan", "planner"],
    "check": ["verif", "assum"],
    "ai": ["claude", "planner", "model"],
    "claude": ["ai", "planner", "model"],
    "missing": ["null", "blank"],
    "outlier": ["iqr", "fence"],
    "skew": ["lopsid", "mann"],
}


def keywords(question):
    base = [stem(w) for w in re.findall(r"[a-z]+", question.lower()) if w not in STOP and len(w) >= 3]
    extra = [s for w in base for s in SYNONYMS.get(w, [])]
    return base + extra


def search_log(entries, question, top=3):
    """Score each entry by how many DIFFERENT keywords it contains.

    Counting distinct keywords (not repeats) stops long entries winning just
    because they are long. A keyword found in the human-written 'why' counts
    double, because that is where the reason for a step is written.
    """
    words = set(keywords(question))
    scored = []
    for e in entries:
        if e["step"] == "ask":
            continue
        why = e["why"].lower()
        text = (e["step"] + " " + why + " " + str(e["outputs"]) + " " + str(e["inputs"])).lower()
        score = sum(w in text for w in words) + sum(w in why for w in words)
        if score:
            scored.append((score, e))
    scored.sort(key=lambda t: (-t[0], t[1]["id"]))
    return [e for _, e in scored[:top]]


ASK_SYSTEM = """You answer questions about one data analysis, using ONLY the log below.
The log is JSON lines. Each has an id, a step, a why, inputs and outputs.
Cite every claim like [#4]. If the log does not contain the answer, say so plainly.
Do not guess, and do not use outside knowledge about the data."""


def answer(run_folder, question, use_ai=True, client=None):
    folder = Path(run_folder)
    entries = read_log(folder / "log.jsonl")
    if not entries:
        raise FileNotFoundError(f"No log.jsonl found in {folder}")
    log_entries = [e for e in entries if e["step"] != "ask"]
    ai_record, mode = None, "keyword search (no AI)"

    if use_ai and (client is not None or llm.have_key()):
        user = f"LOG:\n{llm.ask_payload(log_entries)}\n\nQUESTION: {question}"
        try:
            text = llm.call_claude(ASK_SYSTEM, user, client)
            ai_record = {"model": llm.MODEL, "system": ASK_SYSTEM, "prompt": user, "response": text}
            mode = "Claude, using only the log"
            cited = sorted({int(i) for i in re.findall(r"\[#(\d+)\]", text)})
        except Exception as error:
            text, cited = None, []
            mode = f"keyword search (Claude failed: {type(error).__name__})"
    else:
        text = None

    if text is None:
        hits = search_log(log_entries, question)
        cited = [e["id"] for e in hits]
        if hits:
            lines = [f"[#{e['id']}] {e['step']}: {e['why']}" for e in hits]
            text = "The log says:\n" + "\n".join(lines)
        else:
            text = "I could not find anything about that in the log."

    RunLog(folder).add("ask", "Answered a question about this run from the log.",
                       inputs={"question": question},
                       outputs={"answer": text, "mode": mode, "cited_log_ids": cited}, ai=ai_record)
    return {"answer": text, "mode": mode, "cited": cited}
