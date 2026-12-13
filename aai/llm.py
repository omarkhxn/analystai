"""The only file that talks to Anthropic. Everything is optional.

PRIVACY RULE, enforced by how these functions are written:
  * plan_payload() takes the question and the PROFILE (counts and stats).
    It never receives the DataFrame, so it cannot send raw rows.
  * ask_payload() takes log entries. The log holds counts, row numbers
    and label spellings, never row contents.
The key itself is read by the anthropic SDK from ANTHROPIC_API_KEY.
This code never prints it, logs it or stores it.
"""
import json
import os

MODEL = "claude-sonnet-5-5"
MAX_ENTRY_CHARS = 6000  # cap one log entry in the ask payload


def have_key():
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())


# Only these keys of a column profile may leave the machine.
SAFE_COLUMN_KEYS = ["name", "kind", "dtype", "missing_pct", "unique", "min", "max", "mean",
                    "median", "std", "skew", "outliers_iqr", "top_values", "min_date", "max_date"]


def plan_payload(question, prof):
    """What is sent to Claude to plan an analysis: question, schema, stats."""
    columns = []
    for c in prof["columns"]:
        columns.append({k: c[k] for k in SAFE_COLUMN_KEYS if k in c})
    return {"question": question, "rows": prof["rows"], "columns": columns}


def ask_payload(entries):
    """Log entries as compact text, for answering an employer's question."""
    lines = []
    for e in entries:
        text = json.dumps(e)
        if len(text) > MAX_ENTRY_CHARS:
            text = text[:MAX_ENTRY_CHARS] + " ...[cut]"
        lines.append(text)
    return "\n".join(lines)


def call_claude(system, user, client=None):
    """Send one request and return the text. `client` lets tests pass a fake."""
    if client is None:
        import anthropic  # imported here so the tool works without the package
        client = anthropic.Anthropic()
    message = client.messages.create(
        model=MODEL,
        max_tokens=1500,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(block.text for block in message.content if block.type == "text")
