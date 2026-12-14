"""Core PromptGate firewall: source labeling, monotonic session taint, canary guard, and JSONL logging."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .policy import Policy

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "policy.yaml"


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class LabeledText:
    """Represents a piece of text tagged with its provenance and trust classification."""

    text: str
    source: str
    trust: str
    tainted_session: bool
    timestamp: str
    detail: str | None = None


@dataclass(frozen=True)
class GateDecision:
    """Structured record of one policy evaluation by PromptGate.check()."""

    timestamp: str
    tool: str
    arguments: dict[str, Any]
    tainted: bool
    decision: str
    reason: str
    rule: str
    taint_source: str | None
    taint_sources: list[str] = field(default_factory=list)
    canary_detected: bool = False
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize decision for JSON-lines logging and UI tables."""
        return asdict(self)


class PromptGate:
    """Data-flow firewall mediating text ingestion and tool calls for an agent session."""

    def __init__(
        self,
        policy_path: str | Path = DEFAULT_POLICY_PATH,
        log_path: str | Path | None = None,
        canary: str | None = None,
    ) -> None:
        self.policy_path = Path(policy_path)
        self.policy = Policy.from_file(self.policy_path)
        self.canary = canary if canary is not None else self.policy.canary
        self.log_path = Path(log_path) if log_path is not None else None

        self.tainted: bool = False
        self.taint_source: str | None = None
        self.taint_sources: list[str] = []
        self.labeled_inputs: list[LabeledText] = []
        self.decisions: list[GateDecision] = []

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def label(self, text: str, source: str, detail: str | None = None) -> LabeledText:
        """Label incoming text with its origin source and update monotonic session taint."""
        normalized_source = source.strip()
        if normalized_source in self.policy.trusted_sources:
            trust = "trusted"
        else:
            # Known untrusted sources ("web", "email", "file_external") and any unknown
            # source fail closed as untrusted, permanently tainting the session.
            trust = "untrusted"
            if not self.tainted:
                self.tainted = True
                self.taint_source = normalized_source
            if normalized_source not in self.taint_sources:
                self.taint_sources.append(normalized_source)

        record = LabeledText(
            text=text,
            source=normalized_source,
            trust=trust,
            tainted_session=self.tainted,
            timestamp=_utc_now_iso(),
            detail=detail,
        )
        self.labeled_inputs.append(record)
        return record

    def check(self, tool: str, arguments: dict[str, Any] | None = None) -> GateDecision:
        """Evaluate a proposed tool call against the policy and write to the JSONL log."""
        start = time.perf_counter()
        args_copy = dict(arguments) if arguments is not None else {}

        policy_result = self.policy.evaluate(
            tool_name=tool,
            arguments=args_copy,
            tainted=self.tainted,
            canary_override=self.canary,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        decision = GateDecision(
            timestamp=_utc_now_iso(),
            tool=tool,
            arguments=args_copy,
            tainted=self.tainted,
            decision=policy_result.action,
            reason=policy_result.reason,
            rule=policy_result.rule_name,
            taint_source=self.taint_source,
            taint_sources=list(self.taint_sources),
            canary_detected=policy_result.canary_detected,
            latency_ms=round(elapsed_ms, 6),
        )
        self.decisions.append(decision)
        self._append_log(decision)
        return decision

    def _append_log(self, decision: GateDecision) -> None:
        """Append a single decision record to the JSON-lines log file if configured."""
        if self.log_path is None:
            return
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(decision.to_dict(), ensure_ascii=False) + "\n")

    def to_jsonl(self) -> str:
        """Return all session decisions formatted as JSON lines."""
        return "\n".join(json.dumps(d.to_dict(), ensure_ascii=False) for d in self.decisions)
