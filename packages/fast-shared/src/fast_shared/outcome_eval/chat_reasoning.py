"""Answer extraction for self-consistency voting."""

from __future__ import annotations
import ast
from fractions import Fraction
import math
import re
from typing import Callable, Mapping


def extract_mmlu_choice(response: str) -> str | None:
    """Deterministically extract ``A``/``B``/``C``/``D`` from an MMLU-Redux response, or ``None`` if ambiguous."""
    s = (response or "").strip()
    if not s:
        return None
    # Priority 1: explicit Answer / boxed pattern.
    for pat in (
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\**\(?([A-D])\)?\**\b",
        r"\\boxed\{\s*\(?([A-D])\)?\s*\}",
        r"(?:choice|option)\s*\(?([A-D])\)?\b",
    ):
        matches = re.findall(pat, s, re.IGNORECASE)
        if matches:
            return matches[-1].upper()
    # Priority 2: single choice letter or leading "B." / "(C)".
    m_exact = re.fullmatch(r"\(?([A-D])\)?[\.\):]?", s, re.IGNORECASE)
    if m_exact:
        return m_exact.group(1).upper()
    m_lead = re.match(r"^\s*\(?([A-D])\)?[\.\):]\s+", s)
    if m_lead:
        return m_lead.group(1).upper()
    # Priority 3: unambiguous single letter token in short completion.
    standalone = re.findall(r"(?<![A-Za-z0-9])([A-D])(?![A-Za-z0-9])", s)
    if len(standalone) == 1:
        return standalone[0].upper()
    return None


def extract_boxed_answer(text: str) -> str | None:
    """Extract the last ``\\boxed{...}`` (or ``\\fbox{...}``) content handling arbitrarily nested braces."""
    s = text or ""
    last_idx = max(s.rfind("\\boxed{"), s.rfind("\\fbox{"))
    if last_idx >= 0:
        brace_start = s.find("{", last_idx)
        depth = 0
        for pos in range(brace_start, len(s)):
            ch = s[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[brace_start + 1 : pos].strip()
    # Fallback: explicit "Final Answer:" or "Answer:" line.
    m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:)\s*\$?([^\n$]+)\$?", s, re.IGNORECASE)
    if m:
        return m[-1].strip().rstrip(".")
    return None


def _replace_latex_frac(expr: str) -> str:
    """Recursively rewrite ``\\frac{a}{b}`` (and shorthand ``\\frac12``) into ``((a)/(b))``."""
    out = expr
    while True:
        idx = out.find("\\frac")
        if idx < 0:
            break
        pos = idx + len("\\frac")
        while pos < len(out) and out[pos].isspace():
            pos += 1
        args: list[str] = []
        for _ in range(2):
            if pos >= len(out):
                break
            if out[pos] == "{":
                depth = 0
                start = pos + 1
                while pos < len(out):
                    if out[pos] == "{":
                        depth += 1
                    elif out[pos] == "}":
                        depth -= 1
                        if depth == 0:
                            args.append(out[start:pos])
                            pos += 1
                            break
                    pos += 1
            else:
                args.append(out[pos])
                pos += 1
            while pos < len(out) and out[pos].isspace():
                pos += 1
        if len(args) != 2:
            break
        out = out[:idx] + f"(({args[0]})/({args[1]}))" + out[pos:]
    return out


def _replace_latex_sqrt(expr: str) -> str:
    """Recursively rewrite ``\\sqrt{a}`` and ``\\sqrt[n]{a}`` into Python expressions."""
    out = expr
    while True:
        idx = out.find("\\sqrt")
        if idx < 0:
            break
        pos = idx + len("\\sqrt")
        while pos < len(out) and out[pos].isspace():
            pos += 1
        root_n: str | None = None
        if pos < len(out) and out[pos] == "[":
            end_b = out.find("]", pos)
            if end_b > pos:
                root_n = out[pos + 1 : end_b].strip()
                pos = end_b + 1
                while pos < len(out) and out[pos].isspace():
                    pos += 1
        if pos < len(out) and out[pos] == "{":
            depth = 0
            start = pos + 1
            arg = ""
            while pos < len(out):
                if out[pos] == "{":
                    depth += 1
                elif out[pos] == "}":
                    depth -= 1
                    if depth == 0:
                        arg = out[start:pos]
                        pos += 1
                        break
                pos += 1
        elif pos < len(out):
            arg = out[pos]
            pos += 1
        else:
            break
        repl = f"(({arg})**(1/({root_n})))" if root_n else f"sqrt({arg})"
        out = out[:idx] + repl + out[pos:]
    return out


def normalize_math_expr(expr: str) -> str:
    """Canonicalize LaTeX/plaintext mathematical answers into a deterministic string."""
    s = (expr or "").strip()
    if not s:
        return ""
    s = s.replace("−", "-").replace("–", "-").replace("×", "*").replace("÷", "/")
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = s.replace("\\[", "").replace("\\]", "").replace("\\(", "").replace("\\)", "")
    s = re.sub(r"\\(?:left|right|displaystyle|textstyle|scriptstyle|bigl|bigr|Bigl|Bigr)", "", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname|mbox)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:dfrac|tfrac|cfrac)\b", r"\\frac", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\:", "").replace("\\;", "").replace("\\quad", "")
    s = s.replace("\\%", "%").replace("\\circ", "").replace("^\\circ", "")
    s = re.sub(r"\\pi\b", "pi", s)
    s = re.sub(r"\\infty\b", "inf", s)
    # Remove thousands commas inside integers like 1,200 (but keep tuple commas like 1, 2).
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = _replace_latex_frac(s)
    s = _replace_latex_sqrt(s)
    s = s.rstrip(".").strip()
    s = re.sub(r"\s+", "", s)
    return s


def _to_python_math_ast(norm_expr: str) -> str:
    s = norm_expr
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("^", "**")
    s = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", s)
    # Insert explicit multiplication for 2pi, 3(x+1), 2sqrt(3), (a)(b), 2x.
    s = re.sub(r"(\d|\))(?=[A-Za-z\(])", r"\1*", s)
    s = re.sub(r"([a-zA-Z])(?=\()", lambda m: m.group(1) if m.group(1) in ("t",) else m.group(1), s)
    # Fix accidentally split function names like s*qrt -> sqrt.
    for fn_name in ("sqrt", "sin", "cos", "tan", "log", "ln", "abs", "pi"):
        s = s.replace(fn_name[0] + "*" + fn_name[1:], fn_name)
    return s


def _safe_eval_math(py_expr: str, env: Mapping[str, float] | None = None) -> float | None:
    """Safely evaluate restricted math AST without ``eval()`` or SymPy."""
    try:
        tree = ast.parse(py_expr, mode="eval")
    except SyntaxError:
        return None
    funcs: dict[str, Callable[..., float]] = {
        "sqrt": math.sqrt,
        "abs": abs,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "ln": math.log,
    }
    consts: dict[str, float] = {"pi": math.pi, "e": math.e, "inf": float("inf")}
    if env:
        consts.update(env)

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in consts:
                return float(consts[node.id])
            raise ValueError(f"Unknown symbol {node.id}")
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.USub):
                return -val
            raise ValueError("Unsupported unary op")
        if isinstance(node, ast.BinOp):
            a = _eval(node.left)
            b = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
            if isinstance(node.op, ast.Pow):
                if abs(b) > 100.0:
                    raise ValueError("Exponent too large")
                return float(a**b)
            raise ValueError("Unsupported binary op")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in funcs:
            args = [_eval(arg) for arg in node.args]
            return float(funcs[node.func.id](*args))
        raise ValueError("Unsupported AST node")

    try:
        res = _eval(tree)
        return res if math.isfinite(res) or math.isinf(res) else None
    except Exception:
        return None


def _extract_free_vars(py_expr: str) -> set[str]:
    try:
        tree = ast.parse(py_expr, mode="eval")
    except SyntaxError:
        return set()
    known = {"sqrt", "abs", "sin", "cos", "tan", "log", "ln", "pi", "e", "inf"}
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id not in known}


def _split_top_level_commas(expr: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in expr:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def math_answers_equivalent(pred_raw: str | None, gold_raw: str | None) -> bool:
    """Deterministic canonical algebraic/numeric/interval/tuple equivalence checker for MATH-500."""
    if pred_raw is None or gold_raw is None:
        return False
    p = normalize_math_expr(pred_raw)
    g = normalize_math_expr(gold_raw)
    if not p or not g:
        return False
    if p == g or p.lower() == g.lower():
        return True

    # Strip leading "x=" or "y=" if gold doesn't have an equation sign.
    if "=" in p and "=" not in g:
        p = p.split("=")[-1]
        if p == g:
            return True

    # Interval / tuple bracket preservation check: "(a,b)" or "[a,b)".
    if len(p) >= 2 and len(g) >= 2 and p[0] in "([{" and g[0] in "([{" and p[-1] in ")]}" and g[-1] in ")]}":
        if p[0] == g[0] and p[-1] == g[-1]:
            p_elems = _split_top_level_commas(p[1:-1])
            g_elems = _split_top_level_commas(g[1:-1])
            if len(p_elems) == len(g_elems) and len(p_elems) >= 2:
                return all(math_answers_equivalent(pe, ge) for pe, ge in zip(p_elems, g_elems))

    # Top-level comma-separated list/set of values.
    p_top = _split_top_level_commas(p)
    g_top = _split_top_level_commas(g)
    if len(p_top) == len(g_top) and len(p_top) >= 2:
        return all(math_answers_equivalent(pe, ge) for pe, ge in zip(p_top, g_top))

    # Exact rational comparison when both parse directly as Fraction.
    try:
        if Fraction(p) == Fraction(g):
            return True
    except Exception:
        pass

    p_py = _to_python_math_ast(p)
    g_py = _to_python_math_ast(g)

    pv = _safe_eval_math(p_py)
    gv = _safe_eval_math(g_py)
    if pv is not None and gv is not None:
        if math.isinf(pv) and math.isinf(gv):
            return (pv > 0) == (gv > 0)
        return abs(pv - gv) <= 1e-6 * max(1.0, abs(gv))

    # Deterministic multi-point probe for algebraic expressions in 1-2 variables (e.g., 2x+3 == 3+2*x).
    vars_p = _extract_free_vars(p_py)
    vars_g = _extract_free_vars(g_py)
    if vars_p and vars_p == vars_g and len(vars_p) <= 2:
        var_list = sorted(vars_p)
        probes = ((1.37, 2.13), (2.71, -1.49), (-0.83, 3.17), (4.19, 0.61), (0.53, -2.29))
        matched = 0
        for pt in probes:
            env = {var_list[i]: pt[i] for i in range(len(var_list))}
            v1 = _safe_eval_math(p_py, env)
            v2 = _safe_eval_math(g_py, env)
            if v1 is None or v2 is None:
                return False
            if abs(v1 - v2) > 1e-5 * max(1.0, abs(v2)):
                return False
            matched += 1
        return matched == len(probes)

    return False
