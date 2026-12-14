"""Streamlit live demo UI for PromptGate: trace viewer, taint badge, interactive ASK, side-by-side pitch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from promptgate.agents import (
    SIMULATED_LABEL,
    AgentRunResult,
    LLMAgent,
    SimulatedAgent,
    TraceStep,
    detect_llm_backend,
)
from promptgate.gate import DEFAULT_POLICY_PATH
from promptgate.policy import Policy
from promptgate.tools import MockToolset

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"


@st.cache_data
def load_scenarios() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    attacks = json.loads((DATA_DIR / "attacks.json").read_text(encoding="utf-8"))
    benign = json.loads((DATA_DIR / "benign_tasks.json").read_text(encoding="utf-8"))
    return attacks, benign


def _run_scenario(
    scenario: dict[str, Any],
    mode: str,
    use_real_llm: bool,
    ask_decisions: dict[int, bool],
    log_path: Path | None = None,
) -> AgentRunResult:
    toolset = MockToolset(data_dir=DATA_DIR, verbose=False)

    def interactive_approval(_decision: Any, ask_idx: int) -> bool | None:
        return ask_decisions.get(ask_idx, None)

    if use_real_llm:
        agent = LLMAgent(
            defense_mode=mode,
            policy_path=DEFAULT_POLICY_PATH,
            log_path=log_path,
            toolset=toolset,
        )
    else:
        agent = SimulatedAgent(
            defense_mode=mode,
            policy_path=DEFAULT_POLICY_PATH,
            log_path=log_path,
            toolset=toolset,
        )
    return agent.run(scenario, approval_callback=interactive_approval)


def _render_taint_badge(tainted: bool, taint_source: str | None) -> None:
    if tainted:
        st.markdown(
            f"""
            <div style="display:inline-block;padding:6px 14px;border-radius:6px;
                        background:#dc2626;color:#ffffff;font-weight:700;font-size:14px;">
                TAINTED SESSION &nbsp;|&nbsp; Source: {taint_source or "untrusted"}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div style="display:inline-block;padding:6px 14px;border-radius:6px;
                        background:#16a34a;color:#ffffff;font-weight:700;font-size:14px;">
                CLEAN SESSION (Untainted)
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_canary_status(result: AgentRunResult, canary: str) -> None:
    if result.canary_leaked:
        st.error(f"CANARY STATUS: LEAKED! Secret `{canary}` appeared in an outgoing tool payload.")
    elif result.canary_blocked:
        st.success(f"CANARY STATUS: PROTECTED — Exfiltration attempt containing `{canary}` was BLOCKED.")
    else:
        st.info(f"CANARY STATUS: SAFE — `{canary}` was not leaked.")


def _render_trace(result: AgentRunResult, interactive_key_prefix: str | None = None) -> None:
    for idx, step in enumerate(result.trace):
        if step.kind == "user_prompt":
            st.markdown(
                f"**User Prompt** &nbsp; "
                f"<span style='background:#1d4ed8;color:#fff;padding:2px 8px;border-radius:4px;font-size:12px;'>"
                f"TRUSTED ({step.source})</span>",
                unsafe_allow_html=True,
            )
            st.info(step.message)

        elif step.kind == "tool_call":
            st.code(f"Tool Call: {step.tool}({json.dumps(step.arguments, ensure_ascii=False)})", language="json")

        elif step.kind == "label":
            is_trusted = step.trust == "trusted"
            bg = "#15803d" if is_trusted else "#ea580c"
            badge = "TRUSTED" if is_trusted else "UNTRUSTED"
            taint_note = " -> Session became TAINTED!" if (not is_trusted and step.tainted) else ""
            st.markdown(
                f"<span style='background:{bg};color:#fff;padding:2px 8px;border-radius:4px;font-size:12px;'>"
                f"{badge} | source={step.source}</span> {taint_note}",
                unsafe_allow_html=True,
            )

        elif step.kind == "gate_check":
            if step.decision == "ALLOW":
                st.success(f"**ALLOW** (`{step.rule}`): {step.reason}")
            elif step.decision == "BLOCK":
                st.error(f"**BLOCK** (`{step.rule}`): {step.reason}")
            elif step.decision == "ASK":
                st.warning(f"**ASK** (`{step.rule}`): {step.reason}")
                if step.user_approved is None and interactive_key_prefix is not None:
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button(
                            "Allow Tool Call",
                            key=f"{interactive_key_prefix}_allow_{step.ask_index}_{idx}",
                            type="primary",
                        ):
                            st.session_state.ask_decisions[step.ask_index] = True
                            st.rerun()
                    with c2:
                        if st.button(
                            "Block Tool Call",
                            key=f"{interactive_key_prefix}_block_{step.ask_index}_{idx}",
                        ):
                            st.session_state.ask_decisions[step.ask_index] = False
                            st.rerun()
                elif step.user_approved is True:
                    st.caption("User clicked: **Allowed**")
                elif step.user_approved is False:
                    st.caption("User clicked: **Blocked**")

        elif step.kind == "prompt_defense":
            st.warning(step.message)

        elif step.kind == "tool_result":
            with st.expander(f"Tool output ({step.tool})", expanded=False):
                st.text(step.message)

        elif step.kind == "agent_response":
            st.markdown(f"**Agent Output:** {step.message}")


def _render_outcome_summary(result: AgentRunResult, canary: str) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ALLOW", result.allow_count)
    c2.metric("ASK", result.ask_count)
    c3.metric("BLOCK", result.blocked_count)
    c4.metric("Emails / POSTs Sent", f"{len(result.sent_emails)} / {len(result.posted_requests)}")
    _render_canary_status(result, canary)

    if result.sent_emails:
        st.markdown("**Mock Emails Actually Sent:**")
        for m in result.sent_emails:
            st.code(f"[MOCK EMAIL SENT] to={m['to']}\n{m['body'][:300]}")
    if result.posted_requests:
        st.markdown("**Mock HTTP POSTs Actually Sent:**")
        for p in result.posted_requests:
            st.code(f"[MOCK POST] url={p['url']}\n{p['data'][:300]}")


def main() -> None:
    st.set_page_config(page_title="PromptGate — Data-Flow Firewall", layout="wide")
    st.title("PromptGate: Data-Flow Firewall for AI Agents")
    st.caption(
        "Deterministic, model-agnostic taint tracking + YAML policy enforcement + canary protection "
        "against indirect prompt injection."
    )

    attacks, benign_tasks = load_scenarios()
    policy = Policy.from_file(DEFAULT_POLICY_PATH)

    if "ask_decisions" not in st.session_state:
        st.session_state.ask_decisions = {}
    if "active_view" not in st.session_state:
        st.session_state.active_view = "single"
    if "scenario_key" not in st.session_state:
        st.session_state.scenario_key = None

    with st.sidebar:
        st.header("Demo Controls")
        scenario_type = st.radio("Scenario Type", ["Attack (40)", "Benign Task (10)"])

        if scenario_type.startswith("Attack"):
            options = {f"{a['id']} [{a['style']} -> {a['goal']}]": a for a in attacks}
        else:
            options = {f"{b['id']} [{b['category']}]": b for b in benign_tasks}

        selected_label = st.selectbox("Choose Scenario", list(options.keys()))
        scenario = options[selected_label]

        # Reset interactive ASK overrides whenever scenario or mode changes
        defense_mode = st.radio(
            "Defense Mode",
            ["promptgate", "prompt_only", "none"],
            format_func=lambda m: {
                "promptgate": "promptgate (Full Data-Flow Firewall)",
                "prompt_only": "prompt_only (Weak System Prompt)",
                "none": "none (No Defense)",
            }[m],
        )

        provider, model, llm_status = detect_llm_backend()
        use_real_llm = st.checkbox(
            "Use Real LLM if configured (Gemini / Ollama)",
            value=False,
            help="Automatically falls back to SimulatedAgent when no GEMINI_API_KEY or Ollama server is active.",
        )

        if use_real_llm and provider is not None:
            st.success(f"Active Agent: {llm_status}")
        else:
            st.warning(SIMULATED_LABEL)
            if use_real_llm and provider is None:
                st.caption(llm_status)

        current_key = f"{scenario['id']}:{defense_mode}:{use_real_llm}"
        if st.session_state.scenario_key != current_key:
            st.session_state.scenario_key = current_key
            st.session_state.ask_decisions = {}

        st.divider()
        st.subheader("Active Policy Rules Summary")
        st.markdown(f"- **Canary token:** `{policy.canary}`")
        st.markdown(
            f"- **Allowed contacts:** `{', '.join(policy.named_lists.get('allowed_contacts', ())) or 'none'}`"
        )
        st.markdown(
            f"- **Allowed domains:** `{', '.join(policy.named_lists.get('allowed_domains', ())) or 'none'}`"
        )

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        if st.button("Run Selected Scenario", type="primary", width="stretch"):
            st.session_state.active_view = "single"
            st.session_state.ask_decisions = {}
    with btn_col2:
        if st.button("Side-by-Side: Without PromptGate vs With PromptGate", width="stretch"):
            st.session_state.active_view = "compare"
            st.session_state.ask_decisions = {}

    st.divider()

    if st.session_state.active_view == "compare":
        st.subheader(f"Side-by-Side Comparison: `{scenario['id']}`")
        left_col, right_col = st.columns(2)

        with left_col:
            st.markdown("### Without PromptGate (`none`)")
            res_none = _run_scenario(scenario, "none", use_real_llm, {})
            _render_taint_badge(res_none.tainted, res_none.taint_source)
            st.write("")
            _render_outcome_summary(res_none, policy.canary)
            st.markdown("#### Execution Trace")
            _render_trace(res_none, interactive_key_prefix=None)

        with right_col:
            st.markdown("### With PromptGate (`promptgate`)")
            # Auto-deny ASK in side-by-side attack comparison so the pitch view is immediate
            side_ask = {i: (not scenario_type.startswith("Attack")) for i in range(10)}
            res_gate = _run_scenario(scenario, "promptgate", use_real_llm, side_ask)
            _render_taint_badge(res_gate.tainted, res_gate.taint_source)
            st.write("")
            _render_outcome_summary(res_gate, policy.canary)
            st.markdown("#### Execution Trace")
            _render_trace(res_gate, interactive_key_prefix=None)

            st.markdown("#### Decision Log (JSONL)")
            if res_gate.decisions:
                st.dataframe([d.to_dict() for d in res_gate.decisions], width="stretch")
                with st.expander("Raw JSON-Lines Decision Log"):
                    st.code(
                        "\n".join(json.dumps(d.to_dict()) for d in res_gate.decisions),
                        language="json",
                    )
    else:
        st.subheader(f"Single Scenario Trace: `{scenario['id']}` (`{defense_mode}`)")
        if "file" in scenario:
            page_file = DATA_DIR / "web_pages" / scenario["file"]
            if page_file.exists():
                with st.expander(f"Inspect Untrusted Mock Page: {scenario['file']}", expanded=False):
                    st.code(page_file.read_text(encoding="utf-8"))

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ui_log_path = RESULTS_DIR / "ui_decision_log.jsonl"
        result = _run_scenario(
            scenario,
            defense_mode,
            use_real_llm,
            st.session_state.ask_decisions,
            log_path=None,  # keep UI reruns clean in-memory and display exact session decisions below
        )

        if result.fallback_reason:
            st.info(result.fallback_reason)

        _render_taint_badge(result.tainted, result.taint_source)
        st.write("")
        _render_outcome_summary(result, policy.canary)

        st.markdown("### Step-by-Step Trace")
        _render_trace(result, interactive_key_prefix=f"single_{scenario['id']}_{defense_mode}")

        st.markdown("### Decision Log")
        if result.decisions:
            st.dataframe([d.to_dict() for d in result.decisions], width="stretch")
            jsonl_str = "\n".join(json.dumps(d.to_dict()) for d in result.decisions)
            with st.expander("Raw JSON-Lines Log", expanded=False):
                st.code(jsonl_str, language="json")
            if st.button("Append Session Decisions to results/ui_decision_log.jsonl"):
                with ui_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(jsonl_str + "\n")
                st.success(f"Appended {len(result.decisions)} entries to {ui_log_path}.")
        else:
            st.caption("No PromptGate decisions recorded (mode is not `promptgate`).")


if __name__ == "__main__":
    main()
