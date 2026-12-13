import json
from types import SimpleNamespace

from aai import llm, planner
from aai.profile import profile
from conftest import make_bad, make_good


class FakeClient:
    """Stands in for the Anthropic client. Records what would have been sent."""
    def __init__(self, reply):
        self.reply, self.sent = reply, []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.sent.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.reply)])


def plan_for(question, df):
    return planner.make_plan(question, df, profile(df), use_ai=False)["plan"]


def test_rules_pick_compare_trend_correlation():
    df = make_good()
    df["order_date"] = "2025-01-15"
    assert plan_for("Do online orders have a different total than store orders?", df)["method"] == "compare_groups"
    assert plan_for("Is wait_days related to total?", df)["method"] == "correlation"
    assert plan_for("How did total change over time?", df)["method"] == "trend"


def test_compare_finds_group_from_values_in_question():
    plan = plan_for("Is total higher for online than store?", make_good())
    assert plan["group"] == "channel" and set(plan["levels"]) == {"online", "store"}


def test_unanswerable_question_is_refused_not_guessed():
    assert plan_for("Why is the sky blue?", make_good())["method"] == "unsupported"


def test_ai_plan_with_invented_column_is_rejected():
    df = make_good()
    bad_reply = json.dumps({"method": "compare_groups", "outcome": "profit", "group": "channel",
                            "levels": ["online", "store"]})
    made = planner.make_plan("Do online orders differ from store in total?", df, profile(df),
                             use_ai=True, client=FakeClient(bad_reply))
    assert made["planner"] == "rules"
    assert any("rejected" in n for n in made["notes"])
    assert made["ai"]["response"] == bad_reply  # the rejected reply is still logged


def test_valid_ai_plan_is_used_and_logged():
    df = make_good()
    reply = '```json\n' + json.dumps({"method": "compare_groups", "outcome": "total", "group": "channel",
                                      "levels": ["online", "store"], "test": "auto"}) + '\n```'
    made = planner.make_plan("anything", df, profile(df), use_ai=True, client=FakeClient(reply))
    assert made["planner"] == "claude"
    assert made["plan"]["outcome"] == "total"
    assert made["ai"]["model"] == "claude-sonnet-5-5"


def test_broken_ai_reply_falls_back_to_rules():
    df = make_good()
    made = planner.make_plan("Do online orders differ from store orders in total?", df, profile(df),
                             use_ai=True, client=FakeClient("sorry, I cannot do that"))
    assert made["planner"] == "rules"


def test_no_raw_rows_are_sent_to_the_ai():
    """PRIVACY: nothing from the data rows may appear in the request.
    We plant an unmistakable value in a free-text column and a unique id."""
    df = make_bad()
    df["customer_name"] = [f"Fake Person {i}" for i in range(len(df))]  # 200+ unique = text
    reply = json.dumps({"method": "unsupported", "reason": "test"})
    client = FakeClient(reply)
    planner.make_plan("Do online orders differ?", df, profile(df), use_ai=True, client=client)
    sent = json.dumps(client.sent)
    assert "Fake Person" not in sent
    assert "customer_name" in sent                    # the column NAME (schema) is allowed
    assert client.sent[0]["model"] == "claude-sonnet-5-5"


def test_payload_only_contains_whitelisted_profile_keys():
    prof = profile(make_bad())
    payload = llm.plan_payload("q", prof)
    allowed = set(llm.SAFE_COLUMN_KEYS)
    assert all(set(col) <= allowed for col in payload["columns"])
    assert set(payload) == {"question", "rows", "columns"}


def test_blank_key_counts_as_no_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    assert llm.have_key() is False
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert llm.have_key() is False
