"""Sandboxed 4-tool suite: calc (safe AST math), python (isolated subprocess), files (jailed), memory (KV)."""

import ast
import json
import math
import operator
import os
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple


# --- 1. Safe AST Math Calculator ---

_SAFE_BINOPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_SAFE_UNARYOPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: Dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "pow": pow,
}

_SAFE_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise ValueError(f"Unknown identifier: {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return _SAFE_UNARYOPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000:
                raise ValueError("Exponent too large (max 1000)")
            return left ** right
        if type(node.op) in _SAFE_BINOPS:
            return _SAFE_BINOPS[type(node.op)](left, right)
        raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            raise ValueError("Unsupported function call")
        if node.keywords:
            raise ValueError("Keyword arguments not supported in calc")
        args = [_eval_ast_node(a) for a in node.args]
        if node.func.id == "pow" and len(args) >= 2 and abs(args[1]) > 1000:
            raise ValueError("Exponent too large (max 1000)")
        return _SAFE_FUNCS[node.func.id](*args)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_ast_node(el) for el in node.elts]
    raise ValueError(f"Disallowed expression element: {type(node).__name__}")


def format_number(val: Any) -> str:
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return str(val)
        rounded = round(val, 8)
        if rounded == int(rounded):
            return str(int(rounded))
        return f"{rounded:.8f}".rstrip("0").rstrip(".")
    return str(val)


def run_calc(expr: str) -> Tuple[str, bool]:
    expr = expr.strip()
    if not expr:
        return "Error: empty math expression", False
    # Normalize common caret typo or commas in numbers
    cleaned = expr.replace("^", "**")
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_ast_node(tree)
        return format_number(val), True
    except ZeroDivisionError:
        return "Error: division by zero", False
    except Exception as exc:
        return f"Error: {type(exc).__name__}: {exc}", False


# --- 2. Persistent Warm Sandboxed Python Subprocess Worker (~1 ms/call) ---

import atexit
import threading

_WARM_PYTHON_WORKER = r"""
import ast, io, sys, signal, contextlib

ALLOWED_MODULES = {
    "math", "statistics", "datetime", "re", "json",
    "collections", "itertools", "functools", "fractions",
    "decimal", "string",
}

def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in ALLOWED_MODULES:
        raise ImportError(f"Module '{name}' is blocked in sandbox")
    return __import__(name, globals, locals, fromlist, level)

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "chr": chr,
    "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter,
    "float": float, "int": int, "isinstance": isinstance, "len": len,
    "list": list, "map": map, "max": max, "min": min, "ord": ord,
    "pow": pow, "print": print, "range": range, "reversed": reversed,
    "round": round, "set": set, "slice": slice, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "type": type, "zip": zip,
    "__import__": safe_import,
}

def _on_alarm(signum, frame):
    raise TimeoutError("execution exceeded 2s limit")

signal.signal(signal.SIGALRM, _on_alarm)

for line in sys.stdin:
    hx = line.strip()
    if not hx or hx == "QUIT":
        break
    try:
        code = bytes.fromhex(hx).decode("utf-8", errors="replace")
        buf = io.StringIO()
        env = {"__builtins__": SAFE_BUILTINS}
        signal.alarm(2)
        try:
            tree = ast.parse(code, mode="exec")
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = ast.Expression(tree.body.pop().value)
            with contextlib.redirect_stdout(buf):
                if tree.body:
                    exec(compile(tree, "<sandbox>", "exec"), env, env)
                if last_expr is not None:
                    val = eval(compile(last_expr, "<sandbox>", "eval"), env, env)
                    if val is not None and not buf.getvalue().strip():
                        print(val)
        finally:
            signal.alarm(0)
        out = buf.getvalue().strip() or "None"
        if len(out) > 180:
            out = out[:177] + "..."
        sys.stdout.write("1\t" + out.encode("utf-8").hex() + "\n")
        sys.stdout.flush()
    except Exception as e:
        err = f"Error: {type(e).__name__}: {e}"[:170]
        sys.stdout.write("0\t" + err.encode("utf-8").hex() + "\n")
        sys.stdout.flush()
"""


class _WarmPythonWorker:
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    def _ensure(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-u", "-c", _WARM_PYTHON_WORKER],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        return self._proc

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass

    def eval(self, snippet: str) -> Tuple[str, bool]:
        with self._lock:
            try:
                proc = self._ensure()
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(snippet.encode("utf-8").hex() + "\n")
                proc.stdin.flush()
                resp = proc.stdout.readline()
                if not resp:
                    self.close()
                    return "Error: python worker terminated unexpectedly", False
                ok_s, hx = resp.strip().split("\t", 1)
                msg = bytes.fromhex(hx).decode("utf-8", errors="replace")
                return msg, ok_s == "1"
            except Exception as exc:
                self.close()
                return f"Error: {type(exc).__name__}: {exc}", False


_WARM_PY = _WarmPythonWorker()
atexit.register(_WARM_PY.close)


def run_python(code: str, timeout: float = 2.0) -> Tuple[str, bool]:
    snippet = code.strip()
    if not snippet:
        return "Error: empty python snippet", False
    return _WARM_PY.eval(snippet)


# --- 3. Jailed Workspace Files Tool ---

class FilesTool:
    """Sandboxed file listing, searching, and reading strictly inside workspace_dir."""

    def __init__(self, workspace_dir: str):
        self.root = os.path.realpath(workspace_dir)
        os.makedirs(self.root, exist_ok=True)

    def _safe_path(self, rel_path: str) -> Optional[str]:
        cleaned = rel_path.strip().strip("'\"")
        if not cleaned or os.path.isabs(cleaned):
            return None
        candidate = os.path.realpath(os.path.join(self.root, cleaned))
        if candidate == self.root or candidate.startswith(self.root + os.sep):
            return candidate
        return None

    def _iter_files(self) -> List[str]:
        found: List[str] = []
        for dirpath, _, filenames in os.walk(self.root):
            for fn in sorted(filenames):
                if fn.startswith("."):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, self.root)
                found.append(rel)
        return sorted(found)

    def __call__(self, arg: str) -> Tuple[str, bool]:
        raw = arg.strip()
        if not raw:
            return "Error: expected 'list', 'search <query>', or 'read <file>'", False
        parts = raw.split(None, 1)
        cmd = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "list":
            files = self._iter_files()
            return (", ".join(files) if files else "(empty workspace)"), True

        if cmd == "read":
            if not rest:
                return "Error: missing filename", False
            target = self._safe_path(rest)
            if target is None:
                return "Error: access denied outside workspace", False
            if not os.path.isfile(target):
                return f"Error: file not found: {rest}", False
            try:
                with open(target, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                if len(content) > 220:
                    content = content[:217] + "..."
                return content, True
            except Exception as exc:
                return f"Error: {exc}", False

        if cmd == "search":
            if not rest:
                return "Error: missing search query", False
            q_lower = rest.lower()
            q_terms = [t for t in q_lower.split() if len(t) > 1]
            exact_hits: List[str] = []
            term_hits: List[str] = []

            for rel in self._iter_files():
                full = os.path.join(self.root, rel)
                try:
                    with open(full, "r", encoding="utf-8") as f:
                        for lineno, line in enumerate(f, start=1):
                            low = line.lower()
                            entry = f"{rel}:{lineno}: {line.strip()}"
                            if q_lower in low:
                                exact_hits.append(entry)
                            elif q_terms and all(t in low for t in q_terms):
                                term_hits.append(entry)
                except Exception:
                    continue

            hits = exact_hits or term_hits
            if not hits:
                return f"No matches for '{rest}'", True
            joined = " | ".join(hits[:3])
            if len(joined) > 200:
                joined = joined[:197] + "..."
            return joined, True

        return f"Error: unknown files command '{cmd}' (use list, search, read)", False


# --- 4. Persistent Session Key-Value Memory Tool ---

class MemoryTool:
    """Session key-value store supporting set, get, list, delete."""

    def __init__(self, store_path: Optional[str] = None, initial: Optional[Dict[str, str]] = None):
        self.store_path = store_path
        self.data: Dict[str, str] = {}
        if store_path and os.path.isfile(store_path):
            try:
                with open(store_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    self.data.update({str(k): str(v) for k, v in loaded.items()})
            except Exception:
                pass
        if initial:
            self.data.update({str(k): str(v) for k, v in initial.items()})

    def _persist(self) -> None:
        if self.store_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.store_path)), exist_ok=True)
            with open(self.store_path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)

    def __call__(self, arg: str) -> Tuple[str, bool]:
        raw = arg.strip()
        if not raw:
            return "Error: expected 'set k=v', 'get k', 'list', or 'delete k'", False
        parts = raw.split(None, 1)
        cmd = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "list":
            if not self.data:
                return "(empty memory)", True
            items = [f"{k}={v}" for k, v in sorted(self.data.items())]
            out = ", ".join(items)
            return (out[:180] + "..." if len(out) > 180 else out), True

        if cmd == "set":
            if "=" not in rest:
                return "Error: expected 'set key=value'", False
            k, v = rest.split("=", 1)
            k, v = k.strip(), v.strip()
            if not k:
                return "Error: empty key", False
            self.data[k] = v
            self._persist()
            return f"Saved {k}={v}", True

        if cmd == "get":
            if not rest:
                return "Error: missing key", False
            if rest in self.data:
                return self.data[rest], True
            return f"Error: key not found: {rest}", False

        if cmd == "delete":
            if not rest:
                return "Error: missing key", False
            if rest in self.data:
                del self.data[rest]
                self._persist()
                return f"Deleted {rest}", True
            return f"Error: key not found: {rest}", False

        return f"Error: unknown memory command '{cmd}'", False


# --- Tool Registry ---

class ToolRegistry:
    """Dispatches compact `tool_name: argument` calls to sandboxed handlers."""

    def __init__(self, tools: Dict[str, Callable[[str], Tuple[str, bool]]]):
        self.tools = dict(tools)

    @property
    def tool_names(self) -> List[str]:
        return list(self.tools.keys())

    def parse_call(self, call_text: str) -> Tuple[Optional[str], str]:
        if ":" not in call_text:
            return None, call_text.strip()
        name, arg = call_text.split(":", 1)
        return name.strip().lower(), arg.strip()

    def execute(self, call_text: str) -> Tuple[str, str, str, bool]:
        name, arg = self.parse_call(call_text)
        if not name or name not in self.tools:
            valid = ", ".join(self.tool_names)
            return (name or "unknown", arg, f"Error: unknown tool '{name}'. Available: {valid}", False)
        obs, ok = self.tools[name](arg)
        # Keep observations concise and single-line friendly for tiny context windows
        obs = obs.replace("\r\n", "\n").strip()
        if len(obs) > 220:
            obs = obs[:217] + "..."
        return name, arg, obs, ok


def build_default_tools(
    workspace_dir: str,
    memory_path: Optional[str] = None,
    initial_memory: Optional[Dict[str, str]] = None,
) -> ToolRegistry:
    files_tool = FilesTool(workspace_dir)
    mem_tool = MemoryTool(store_path=memory_path, initial=initial_memory)
    return ToolRegistry(
        {
            "calc": run_calc,
            "python": run_python,
            "files": files_tool,
            "memory": mem_tool,
        }
    )
