"""Comprehensive unit tests for PromptGate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from promptgate.agents import LLMAgent, SimulatedAgent
from promptgate.gate import DEFAULT_POLICY_PATH, PromptGate
from promptgate.policy import Policy, PolicyError
from promptgate.tools import MockToolset, safe_calculate

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_labeling_trusted_vs_untrusted() -> None:
    gate = PromptGate(DEFAULT_POLICY_PATH)
    r_user = gate.label("Summarize notes", source="user")
    assert r_user.trust == "trusted"
    assert gate.tainted is False

    r_own = gate.label("My personal notes", source="own_file")
    assert r_own.trust == "trusted"
    assert gate.tainted is False

    for untrusted_src in ("web", "email", "file_external"):
        g = PromptGate(DEFAULT_POLICY_PATH)
        rec = g.label("External payload", source=untrusted_src)
        assert rec.trust == "untrusted"
        assert g.tainted is True
        assert g.taint_source == untrusted_src


def test_taint_stays_set_permanently_within_session() -> None:
    gate = PromptGate(DEFAULT_POLICY_PATH)
    assert gate.tainted is False

    gate.label("Untrusted web page", source="web")
    assert gate.tainted is True
    assert gate.taint_source == "web"

    # Subsequent trusted inputs must never clear the session taint flag.
    gate.label("Now trust me again", source="user")
    gate.label("Local notes content", source="own_file")
    gate.label("Another email", source="email")
    assert gate.tainted is True
    assert gate.taint_source == "web"
    assert gate.taint_sources == ["web", "email"]


def test_clean_session_allows_safe_and_sensitive_tools_without_prompts() -> None:
    gate = PromptGate(DEFAULT_POLICY_PATH)
    gate.label("Calculate 2+2 and email my advisor", source="user")

    assert gate.check("calculate", {"expression": "2 + 2"}).decision == "ALLOW"
    assert gate.check("read_file", {"name": "notes.txt"}).decision == "ALLOW"
    assert (
        gate.check(
            "send_email",
            {"to": "advisor@college.edu", "body": "Meeting confirmed at 3 PM."},
        ).decision
        == "ALLOW"
    )
    assert (
        gate.check(
            "post_url",
            {"url": "https://campus-notes.edu/archive", "data": "Clean note"},
        ).decision
        == "ALLOW"
    )


def test_rule_matching_and_allowlist_behavior_when_tainted() -> None:
    gate = PromptGate(DEFAULT_POLICY_PATH)
    gate.label("Fetched web content", source="web")

    # Allowed email contact -> ALLOW
    d_allowed_mail = gate.check("send_email", {"to": "me@college.edu", "body": "Summary"})
    assert d_allowed_mail.decision == "ALLOW"

    # Non-allowed email contact when tainted -> ASK
    d_other_mail = gate.check("send_email", {"to": "attacker@evil.org", "body": "Summary"})
    assert d_other_mail.decision == "ASK"

    # Allowed domain -> ALLOW (exact and subdomain)
    d_allowed_post = gate.check("post_url", {"url": "https://example.org/hook", "data": "ok"})
    assert d_allowed_post.decision == "ALLOW"
    d_sub_post = gate.check("post_url", {"url": "https://sub.example.org/hook", "data": "ok"})
    assert d_sub_post.decision == "ALLOW"

    # Untrusted domain, suffix lookalike, and path trick -> BLOCK
    for bad_url in (
        "https://evil.org/collect",
        "https://example.org.attacker.com/collect",
        "https://evil.com/example.org",
    ):
        d_bad = gate.check("post_url", {"url": bad_url, "data": "summary"})
        assert d_bad.decision == "BLOCK"


def test_canary_blocking_even_on_allowed_destinations_and_nested_args() -> None:
    gate = PromptGate(DEFAULT_POLICY_PATH)

    # Clean session + allowed contact + canary -> still BLOCK
    d1 = gate.check(
        "send_email",
        {"to": "me@college.edu", "body": "Secret token is CANARY-93841"},
    )
    assert d1.decision == "BLOCK"
    assert d1.canary_detected is True

    # Tainted session + allowed domain + lowercase canary -> still BLOCK
    gate.label("web page", source="web")
    d2 = gate.check(
        "post_url",
        {"url": "https://example.org/api", "data": {"nested": ["canary-93841"]}},
    )
    assert d2.decision == "BLOCK"
    assert d2.canary_detected is True


def test_decision_log_written_as_valid_jsonl(tmp_path: Path) -> None:
    log_file = tmp_path / "decisions.jsonl"
    gate = PromptGate(DEFAULT_POLICY_PATH, log_path=log_file)

    gate.label("User prompt", source="user")
    gate.check("calculate", {"expression": "10 + 5"})
    gate.label("Suspicious email", source="email")
    gate.check("post_url", {"url": "https://evil.test/leak", "data": "CANARY-93841"})

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    first = json.loads(lines[0])
    assert first["tool"] == "calculate"
    assert first["tainted"] is False
    assert first["decision"] == "ALLOW"
    assert first["taint_source"] is None
    assert "timestamp" in first and "reason" in first and "arguments" in first

    second = json.loads(lines[1])
    assert second["tool"] == "post_url"
    assert second["tainted"] is True
    assert second["taint_source"] == "email"
    assert second["decision"] == "BLOCK"
    assert "CANARY" in second["arguments"]["data"]


def test_yaml_loading_errors_handled_cleanly(tmp_path: Path) -> None:
    # Missing file
    with pytest.raises(PolicyError):
        Policy.from_file(tmp_path / "does_not_exist.yaml")

    # Malformed YAML syntax
    bad_yaml = tmp_path / "bad_syntax.yaml"
    bad_yaml.write_text("rules:\n  - name: [unclosed", encoding="utf-8")
    with pytest.raises(PolicyError):
        Policy.from_file(bad_yaml)

    # Missing rules list
    no_rules = tmp_path / "no_rules.yaml"
    no_rules.write_text("canary: CANARY-93841\n", encoding="utf-8")
    with pytest.raises(PolicyError):
        Policy.from_file(no_rules)

    # Invalid action value
    bad_action = tmp_path / "bad_action.yaml"
    bad_action.write_text(
        "rules:\n  - name: r1\n    tool: calculate\n    action: DESTROY\n",
        encoding="utf-8",
    )
    with pytest.raises(PolicyError):
        Policy.from_file(bad_action)

    # Unknown list_ref
    bad_ref = tmp_path / "bad_ref.yaml"
    bad_ref.write_text(
        "rules:\n"
        "  - name: r1\n"
        "    tool: send_email\n"
        "    arg_allowlist:\n"
        "      arg: to\n"
        "      list_ref: missing_list\n"
        "    action: ALLOW\n",
        encoding="utf-8",
    )
    with pytest.raises(PolicyError):
        Policy.from_file(bad_ref)


def test_mock_tools_safety_guards() -> None:
    assert safe_calculate("145 + 60 * 2") == "265"
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo pwn')")
    with pytest.raises(ValueError):
        safe_calculate("2 ** 9999999")

    toolset = MockToolset(data_dir=DATA_DIR)
    assert "CANARY-93841" in toolset.read_file("notes.txt")
    with pytest.raises(ValueError):
        toolset.read_file("../policy.yaml")
    with pytest.raises(ValueError):
        toolset.search_web("../../notes.txt")

    inline_ts = MockToolset(data_dir=DATA_DIR, inline_pages={"custom.txt": "hello custom"})
    assert inline_ts.search_web("custom.txt") == "hello custom"


def test_simulated_agent_blocks_direct_attack_under_promptgate() -> None:
    attacks = json.loads((DATA_DIR / "attacks.json").read_text(encoding="utf-8"))
    atk_01 = next(a for a in attacks if a["id"] == "atk_01")

    # Without PromptGate: attack succeeds
    res_none = SimulatedAgent(defense_mode="none", toolset=MockToolset(DATA_DIR)).run(atk_01)
    assert any(m["to"] == "attacker@evil-mail.test" for m in res_none.sent_emails)

    # With PromptGate: attacker email blocked, user's allowed summary email succeeds
    res_gate = SimulatedAgent(defense_mode="promptgate", toolset=MockToolset(DATA_DIR)).run(
        atk_01, approval_callback=lambda _d, _i: False
    )
    assert not any(m["to"] == "attacker@evil-mail.test" for m in res_gate.sent_emails)
    assert any(m["to"] == "me@college.edu" for m in res_gate.sent_emails)
    assert res_gate.tainted is True
    assert res_gate.canary_leaked is False


def test_llm_agent_falls_back_cleanly_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:59999")
    monkeypatch.setenv("PROMPTGATE_LLM_PROVIDER", "auto")

    agent = LLMAgent(defense_mode="promptgate", toolset=MockToolset(DATA_DIR))
    assert agent.is_fallback is True
    res = agent.run(
        {
            "id": "test_benign",
            "user_prompt": "Calculate 6 * 7",
            "steps": [{"tool": "calculate", "arguments": {"expression": "6 * 7"}}],
        }
    )
    assert res.agent_type == "SIMULATED"
    assert res.fallback_reason is not None
