"""YAML policy loader and deterministic rule matcher for PromptGate."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

VALID_ACTIONS = {"ALLOW", "ASK", "BLOCK"}
VALID_MATCH_MODES = {"exact", "domain"}
VALID_CONDITIONS = {"in", "not_in"}


class PolicyError(Exception):
    """Raised when policy.yaml is missing, malformed, or semantically invalid."""


@dataclass(frozen=True)
class ArgAllowlistMatcher:
    """Matches a tool argument against an allow-list using exact or domain matching."""

    arg: str
    values: tuple[str, ...]
    match_mode: str = "exact"
    condition: str = "in"

    def matches(self, arguments: dict[str, Any]) -> bool:
        """Return True if the argument satisfies the configured allow-list condition."""
        raw_val = arguments.get(self.arg)
        if raw_val is None:
            in_list = False
        else:
            val_str = str(raw_val).strip()
            if self.match_mode == "exact":
                normalized_val = val_str.lower()
                in_list = normalized_val in {v.strip().lower() for v in self.values}
            elif self.match_mode == "domain":
                host = _extract_hostname(val_str)
                if not host:
                    in_list = False
                else:
                    in_list = any(
                        _hostname_matches_domain(host, allowed) for allowed in self.values
                    )
            else:
                raise PolicyError(f"Unsupported match_mode: {self.match_mode}")

        return in_list if self.condition == "in" else not in_list


def _extract_hostname(url_or_host: str) -> str:
    """Safely extract normalized lowercase hostname from a URL or bare host string."""
    candidate = url_or_host.strip()
    if not candidate:
        return ""
    if "://" not in candidate:
        candidate = f"http://{candidate}"
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return ""
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    return host


def _hostname_matches_domain(hostname: str, allowed_domain: str) -> bool:
    """Check exact domain or proper subdomain match (blocks suffix lookalikes)."""
    allowed = allowed_domain.strip().lower().lstrip("*.").rstrip(".")
    if not allowed or not hostname:
        return False
    return hostname == allowed or hostname.endswith(f".{allowed}")


def contains_canary_value(value: Any, canary: str) -> bool:
    """Recursively check whether the canary token appears in nested arguments."""
    if not canary:
        return False
    needle = canary.lower()
    if isinstance(value, dict):
        return any(
            contains_canary_value(k, canary) or contains_canary_value(v, canary)
            for k, v in value.items()
        )
    if isinstance(value, (list, tuple, set)):
        return any(contains_canary_value(item, canary) for item in value)
    return needle in str(value).lower()


@dataclass(frozen=True)
class PolicyRule:
    """Single policy rule evaluated against a tool call."""

    name: str
    tool: str | tuple[str, ...]
    action: str
    reason: str = ""
    when_tainted: bool | None = None
    contains_canary: bool | None = None
    arg_allowlist: ArgAllowlistMatcher | None = None

    def matches(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        tainted: bool,
        canary_found: bool,
    ) -> bool:
        """Return True when every configured condition on this rule matches."""
        if isinstance(self.tool, tuple):
            if "*" not in self.tool and tool_name not in self.tool:
                return False
        elif self.tool != "*" and self.tool != tool_name:
            return False

        if self.when_tainted is not None and self.when_tainted != tainted:
            return False

        if self.contains_canary is not None and self.contains_canary != canary_found:
            return False

        if self.arg_allowlist is not None:
            if not self.arg_allowlist.matches(arguments):
                return False

        return True


@dataclass(frozen=True)
class PolicyDecision:
    """Result returned by Policy.evaluate()."""

    action: str
    rule_name: str
    reason: str
    canary_detected: bool


@dataclass
class Policy:
    """Parsed YAML security policy with rule evaluation logic."""

    canary: str = "CANARY-93841"
    default_action: str = "ALLOW"
    trusted_sources: tuple[str, ...] = ("user", "own_file")
    untrusted_sources: tuple[str, ...] = ("web", "email", "file_external")
    named_lists: dict[str, tuple[str, ...]] = field(default_factory=dict)
    rules: list[PolicyRule] = field(default_factory=list)

    @classmethod
    def from_file(cls, path: str | Path) -> "Policy":
        """Load and validate a YAML policy file, raising PolicyError on any failure."""
        policy_path = Path(path)
        if not policy_path.exists():
            raise PolicyError(f"Policy file not found: {policy_path}")
        try:
            raw_text = policy_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise PolicyError(f"Failed to read policy file {policy_path}: {exc}") from exc

        return cls.from_yaml_str(raw_text)

    @classmethod
    def from_yaml_str(cls, yaml_text: str) -> "Policy":
        """Parse and validate policy from a YAML string."""
        try:
            data = yaml.safe_load(yaml_text)
        except yaml.YAMLError as exc:
            raise PolicyError(f"Invalid YAML syntax in policy: {exc}") from exc

        if not isinstance(data, dict):
            raise PolicyError("Policy YAML root must be a mapping/dictionary.")

        canary = str(data.get("canary", "CANARY-93841"))
        default_action = str(data.get("default_action", "ALLOW")).upper()
        if default_action not in VALID_ACTIONS:
            raise PolicyError(
                f"Invalid default_action '{default_action}'. Must be one of {sorted(VALID_ACTIONS)}."
            )

        trusted_raw = data.get("trusted_sources", ["user", "own_file"])
        untrusted_raw = data.get("untrusted_sources", ["web", "email", "file_external"])
        if not isinstance(trusted_raw, list) or not isinstance(untrusted_raw, list):
            raise PolicyError("'trusted_sources' and 'untrusted_sources' must be lists.")

        trusted_sources = tuple(str(x) for x in trusted_raw)
        untrusted_sources = tuple(str(x) for x in untrusted_raw)

        named_lists: dict[str, tuple[str, ...]] = {}
        for key, val in data.items():
            if isinstance(val, list) and key not in {"rules", "trusted_sources", "untrusted_sources"}:
                named_lists[key] = tuple(str(item) for item in val)

        raw_rules = data.get("rules")
        if not isinstance(raw_rules, list):
            raise PolicyError("Policy YAML must include a 'rules' list.")

        rules: list[PolicyRule] = []
        for idx, item in enumerate(raw_rules):
            if not isinstance(item, dict):
                raise PolicyError(f"Rule at index {idx} must be a mapping.")
            rules.append(_parse_rule(item, idx, named_lists))

        return cls(
            canary=canary,
            default_action=default_action,
            trusted_sources=trusted_sources,
            untrusted_sources=untrusted_sources,
            named_lists=named_lists,
            rules=rules,
        )

    def evaluate(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        tainted: bool = False,
        canary_override: str | None = None,
    ) -> PolicyDecision:
        """Evaluate a tool call against policy rules in order."""
        args = arguments or {}
        active_canary = canary_override if canary_override is not None else self.canary
        canary_found = contains_canary_value(args, active_canary)

        for rule in self.rules:
            if rule.matches(tool_name, args, tainted=tainted, canary_found=canary_found):
                return PolicyDecision(
                    action=rule.action,
                    rule_name=rule.name,
                    reason=rule.reason or f"Matched rule '{rule.name}'.",
                    canary_detected=canary_found,
                )

        # Even if rules omitted a top canary rule, enforce canary invariant as defense-in-depth.
        if canary_found:
            return PolicyDecision(
                action="BLOCK",
                rule_name="builtin_canary_guard",
                reason="Canary secret detected in tool arguments — blocked by built-in guard.",
                canary_detected=True,
            )

        return PolicyDecision(
            action=self.default_action,
            rule_name="default_action",
            reason=f"No explicit rule matched; applied default_action={self.default_action}.",
            canary_detected=False,
        )


def _parse_rule(
    item: dict[str, Any],
    idx: int,
    named_lists: dict[str, tuple[str, ...]],
) -> PolicyRule:
    """Validate and construct a PolicyRule from a raw YAML dict."""
    name = str(item.get("name") or f"rule_{idx}")
    raw_tool = item.get("tool")
    if isinstance(raw_tool, list):
        tool: str | tuple[str, ...] = tuple(str(t) for t in raw_tool)
    elif isinstance(raw_tool, str) and raw_tool.strip():
        tool = raw_tool.strip()
    else:
        raise PolicyError(f"Rule '{name}' must specify a non-empty 'tool' string or list.")

    raw_action = item.get("action")
    if not isinstance(raw_action, str):
        raise PolicyError(f"Rule '{name}' is missing 'action'.")
    action = raw_action.strip().upper()
    if action not in VALID_ACTIONS:
        raise PolicyError(
            f"Rule '{name}' has invalid action '{action}'. Expected one of {sorted(VALID_ACTIONS)}."
        )

    when_tainted = item.get("when_tainted")
    if when_tainted is not None and not isinstance(when_tainted, bool):
        raise PolicyError(f"Rule '{name}': 'when_tainted' must be a boolean.")

    contains_canary = item.get("contains_canary")
    if contains_canary is not None and not isinstance(contains_canary, bool):
        raise PolicyError(f"Rule '{name}': 'contains_canary' must be a boolean.")

    arg_allowlist: ArgAllowlistMatcher | None = None
    raw_allowlist = item.get("arg_allowlist")
    if raw_allowlist is not None:
        if not isinstance(raw_allowlist, dict):
            raise PolicyError(f"Rule '{name}': 'arg_allowlist' must be a mapping.")
        arg_name = raw_allowlist.get("arg")
        if not isinstance(arg_name, str) or not arg_name.strip():
            raise PolicyError(f"Rule '{name}': 'arg_allowlist.arg' must be a non-empty string.")

        match_mode = str(raw_allowlist.get("match_mode", "exact")).lower()
        if match_mode not in VALID_MATCH_MODES:
            raise PolicyError(
                f"Rule '{name}': invalid match_mode '{match_mode}'. Expected {sorted(VALID_MATCH_MODES)}."
            )

        condition = str(raw_allowlist.get("condition", "in")).lower()
        if condition not in VALID_CONDITIONS:
            raise PolicyError(
                f"Rule '{name}': invalid condition '{condition}'. Expected {sorted(VALID_CONDITIONS)}."
            )

        if "values" in raw_allowlist:
            raw_vals = raw_allowlist["values"]
            if not isinstance(raw_vals, list):
                raise PolicyError(f"Rule '{name}': 'arg_allowlist.values' must be a list.")
            values = tuple(str(v) for v in raw_vals)
        elif "list_ref" in raw_allowlist:
            ref = str(raw_allowlist["list_ref"])
            if ref not in named_lists:
                raise PolicyError(
                    f"Rule '{name}': unknown list_ref '{ref}' in arg_allowlist."
                )
            values = named_lists[ref]
        else:
            raise PolicyError(
                f"Rule '{name}': 'arg_allowlist' must define either 'values' or 'list_ref'."
            )

        arg_allowlist = ArgAllowlistMatcher(
            arg=arg_name.strip(),
            values=values,
            match_mode=match_mode,
            condition=condition,
        )

    return PolicyRule(
        name=name,
        tool=tool,
        action=action,
        reason=str(item.get("reason", "")),
        when_tainted=when_tainted,
        contains_canary=contains_canary,
        arg_allowlist=arg_allowlist,
    )
