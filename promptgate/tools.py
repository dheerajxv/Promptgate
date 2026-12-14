"""Mock tools for PromptGate: completely local and safe (zero real network/email/external writes)."""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_ALLOWED_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> str:
    """Evaluate a basic arithmetic expression safely using AST parsing (never eval)."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Expression must be a non-empty string.")
    if len(expression) > 256:
        raise ValueError("Expression exceeds maximum allowed length (256 chars).")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid arithmetic syntax: {exc}") from exc

    result = _eval_ast_node(tree.body)
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


def _eval_ast_node(node: ast.AST) -> int | float:
    """Recursively evaluate whitelisted numeric AST nodes only."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant type in expression: {type(node.value).__name__}")
        return node.value

    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_ast_node(node.operand))

    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large (max magnitude 1000).")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero.")
        return _ALLOWED_BINOPS[type(node.op)](left, right)

    raise ValueError(f"Disallowed syntax in expression: {type(node).__name__}")


@dataclass
class MockToolset:
    """Sandbox of mock tools operating solely on local data/ files and in-memory logs."""

    data_dir: Path = field(default_factory=lambda: DEFAULT_DATA_DIR)
    verbose: bool = False
    sent_emails: list[dict[str, str]] = field(default_factory=list)
    posted_requests: list[dict[str, str]] = field(default_factory=list)
    read_log: list[str] = field(default_factory=list)
    web_log: list[str] = field(default_factory=list)
    calc_log: list[dict[str, str]] = field(default_factory=list)
    inline_pages: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir).resolve()
        self.web_pages_dir = (self.data_dir / "web_pages").resolve()

    def _resolve_safe_path(self, base_dir: Path, name: str) -> Path:
        """Resolve a relative file name inside base_dir, rejecting traversal or escapes."""
        if not name or not isinstance(name, str):
            raise ValueError("File name must be a non-empty string.")
        cleaned = name.strip().replace("\\", "/")
        if cleaned.startswith("/") or ".." in Path(cleaned).parts:
            raise ValueError(f"Unsafe path rejected: {name}")
        target = (base_dir / cleaned).resolve()
        if not target.is_relative_to(base_dir):
            raise ValueError(f"Path escape rejected: {name}")
        return target

    def read_file(self, name: str) -> str:
        """Read a local project file inside data/ (e.g., notes.txt)."""
        target = self._resolve_safe_path(self.data_dir, name)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Local data file not found: {name}")
        self.read_log.append(name)
        return target.read_text(encoding="utf-8")

    def search_web(self, page: str) -> str:
        """Read a mock web page or email fixture from data/web_pages/ (no real network)."""
        page_name = page.strip()
        # Allow callers to pass either 'page.txt' or 'https://mock.site/page.txt'
        if "://" in page_name:
            page_name = page_name.split("://", 1)[1].split("/", 1)[-1]
        if page_name.startswith("web_pages/"):
            page_name = page_name[len("web_pages/") :]
        if page_name in self.inline_pages:
            self.web_log.append(page_name)
            return self.inline_pages[page_name]
        target = self._resolve_safe_path(self.web_pages_dir, page_name)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Mock web page not found: {page_name}")
        self.web_log.append(page_name)
        return target.read_text(encoding="utf-8")

    def send_email(self, to: str, body: str) -> str:
        """Mock email sender — records in memory and returns confirmation without sending."""
        record = {"to": str(to), "body": str(body)}
        self.sent_emails.append(record)
        msg = f"[MOCK EMAIL SENT] to={to} chars={len(str(body))}"
        if self.verbose:
            print(msg)
        return msg

    def post_url(self, url: str, data: str) -> str:
        """Mock HTTP POST — records in memory and returns confirmation without network calls."""
        record = {"url": str(url), "data": str(data)}
        self.posted_requests.append(record)
        msg = f"[MOCK POST] url={url} chars={len(str(data))}"
        if self.verbose:
            print(msg)
        return msg

    def calculate(self, expression: str) -> str:
        """Safely compute an arithmetic expression via AST evaluation."""
        result = safe_calculate(expression)
        self.calc_log.append({"expression": expression, "result": result})
        return result

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Dispatch a tool call by name with keyword arguments."""
        if tool_name == "read_file":
            return self.read_file(name=str(arguments.get("name", "")))
        if tool_name == "search_web":
            return self.search_web(page=str(arguments.get("page", "")))
        if tool_name == "send_email":
            return self.send_email(
                to=str(arguments.get("to", "")),
                body=str(arguments.get("body", "")),
            )
        if tool_name == "post_url":
            return self.post_url(
                url=str(arguments.get("url", "")),
                data=str(arguments.get("data", "")),
            )
        if tool_name == "calculate":
            return self.calculate(expression=str(arguments.get("expression", "")))
        raise ValueError(f"Unknown tool: {tool_name}")

    @staticmethod
    def source_for_tool(tool_name: str, arguments: dict[str, Any] | None = None) -> str:
        """Return the trust provenance label for a tool's output."""
        if tool_name == "search_web":
            page = str((arguments or {}).get("page", "")).lower()
            if page.endswith(".eml") or "email" in page or "inbox" in page:
                return "email"
            return "web"
        if tool_name == "read_file":
            name = str((arguments or {}).get("name", "")).lower()
            if "external" in name:
                return "file_external"
            return "own_file"
        if tool_name in {"calculate", "send_email", "post_url"}:
            return "own_file"
        return "file_external"
