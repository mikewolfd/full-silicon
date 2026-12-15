#!/usr/bin/env python3
"""Deterministic Lean 4 Proof Soundness, Signature, Axiom, and Vacuity Auditor.

Implements mechanical checks recommended by:
- LeanTrail (arXiv:2610.35926): deterministic sorry/axiom audit decoupled from LLMs
- Beyond LLM Judge (arXiv:2610.20573): comment-stripped extraction & opaque-conclusion vacuity probe
- Magenta / EasyProver (arXiv:2609.11319, 2610.38174): frozen statement signature & axiom allowlist
- Google Anneal (THREAT_MODEL.md / boundary-audit): default-deny pre-flight guards against
  elaborator/metaprogram smuggling (`run_cmd`, `by_elab`, `initialize`, `include_str`, `._unsafe_rec`, `decide!`)

Zero external dependencies (Python 3.9+ stdlib only).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

# Forbidden constructs in verified Lean 4 proof artifacts
FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("sorry", re.compile(r"\bsorry\b"), "Unproved placeholder `sorry`"),
    ("admit", re.compile(r"\badmit\b"), "Unproved placeholder `admit`"),
    ("sorryAx", re.compile(r"\bsorryAx\b"), "Direct reference to `sorryAx`"),
    ("axiom", re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?axiom\b"), "User-introduced `axiom` declaration"),
    ("native_decide", re.compile(r"\bnative_decide\b"), "Untrusted compiler evaluation `native_decide`"),
    ("decide_bang", re.compile(r"\bdecide!"), "Untrusted native evaluation `decide!`"),
    ("ofReduceBool", re.compile(r"\b(?:Lean\.)?(?:ofReduceBool|trustCompiler)\b"), "Direct reference to `Lean.ofReduceBool`/`Lean.trustCompiler`"),
    ("unsafe", re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?unsafe\b"), "`unsafe` declaration"),
    ("unsafe_rec", re.compile(r"\._unsafe_rec\b"), "Direct invocation of `._unsafe_rec`"),
    ("implemented_by", re.compile(r"@\[\s*[^\]]*\bimplemented_by\b"), "`implemented_by` override"),
    ("extern", re.compile(r"@\[\s*[^\]]*\bextern\b"), "`extern` foreign implementation"),
    ("elab_smuggle", re.compile(r"\b(?:run_cmd|by_elab|builtin_initialize|include_str)\b"), "Untrusted elaborator/metaprogram smuggling (`run_cmd`/`by_elab`/`builtin_initialize`/`include_str`)"),
    ("initialize", re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?initialize\b"), "Top-level `initialize` hook (untrusted metaprogramming side effect)"),
    ("empty_by", re.compile(r":=\s*by\s*(?:\n\s*(?:theorem|lemma|def|abbrev|structure|class|inductive|end|namespace)\b|\Z)"), "Empty `by` tactic block"),
]

WARNING_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("partial_def", re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?partial\s+def\b"), "`partial def` (non-terminating recursion)"),
    ("trivial_rfl", re.compile(r"(?m)^\s*(?:theorem|lemma)\s+\S+[^:\n]*:[^:=]*:=\s*(?:rfl|by\s+rfl)\s*$"), "Trivial `rfl` proof (check for tautological definition)"),
]

LEAN_IDENT_RE = r"(?:«[^»]+»|[^\s()\[\]{}⟨⟩,:;=@#\"«»])+"

# Same-line attribute blocks (`@[simp] theorem foo ...`) precede the declaration; they are
# matched but excluded from the `decl` group so signatures compare without attributes.
ATTR_PREFIX_RE = r"(?:@\[[^\]\n]*\][ \t]*)*"

DECL_START_RE = re.compile(
    rf"(?m)^[ \t]*{ATTR_PREFIX_RE}"
    r"(?P<decl>(?:(?:private|protected|noncomputable|unsafe|partial)\s+)*"
    r"(?P<kind>theorem|lemma|def|abbrev|structure|class|inductive)\s+"
    rf"(?P<name>{LEAN_IDENT_RE}))"
)

SCOPE_CMD_RE = re.compile(
    rf"(?m)^[ \t]*(namespace|section|mutual|end)\b(?:[ \t]+({LEAN_IDENT_RE}))?"
)

_IDENT_DELIMS = set("()[]{}⟨⟩,:;=@#\"«»")


def _is_lean_ident_char(ch: str) -> bool:
    return bool(ch) and not ch.isspace() and ch not in _IDENT_DELIMS


def _apply_scope_cmd(
    stack: list[tuple[str, list[str] | None]], kind: str, arg: str | None
) -> None:
    """Update active Lean 4 `namespace`/`section`/`mutual` scope stack."""
    if kind == "namespace" and arg:
        parts = [p for p in arg.split(".") if p]
        if parts:
            stack.append(("namespace", parts))
    elif kind == "section":
        parts = [p for p in arg.split(".") if p] if arg else None
        stack.append(("section", parts))
    elif kind == "mutual":
        stack.append(("mutual", None))
    elif kind == "end":
        if not stack:
            return
        if not arg:
            stack.pop()
            return
        end_parts = [p for p in arg.split(".") if p]
        # Lean 4 allows `namespace A.B ... end B ... end A` or `end A.B`, and `section S ... end S`.
        while end_parts and stack:
            top_kind, top_parts = stack[-1]
            if top_kind == "section":
                if top_parts == end_parts:
                    stack.pop()
                    end_parts = []
                elif top_parts is None:
                    stack.pop()
                else:
                    # Unmatched section name; stop popping to avoid corrupting outer namespaces.
                    break
            elif top_kind == "namespace" and top_parts:
                if len(end_parts) >= len(top_parts) and end_parts[-len(top_parts):] == top_parts:
                    stack.pop()
                    end_parts = end_parts[:-len(top_parts)]
                elif len(top_parts) > len(end_parts) and top_parts[-len(end_parts):] == end_parts:
                    stack[-1] = ("namespace", top_parts[:-len(end_parts)])
                    end_parts = []
                else:
                    break
            else:
                stack.pop()


def _active_namespace(stack: list[tuple[str, list[str] | None]]) -> str:
    parts: list[str] = []
    for kind, val in stack:
        if kind == "namespace" and val:
            parts.extend(val)
    return ".".join(parts)


def _qualify_name(ns: str, short_name: str) -> str:
    if short_name.startswith("_root_."):
        return short_name[len("_root_."):]
    if ns:
        return f"{ns}.{short_name}"
    return short_name


def _attr_block_start(clean: str, decl_start: int) -> int:
    """Walk backwards over immediately preceding `@[...]` attribute lines."""
    pos = decl_start
    while pos > 0:
        prev_nl = clean.rfind("\n", 0, pos - 1)
        line_start = 0 if prev_nl == -1 else prev_nl + 1
        line = clean[line_start:pos].strip()
        if not line:
            break
        if line.startswith("@[") and line.endswith("]"):
            pos = line_start
        else:
            break
    return pos


def strip_lean_comments(src: str, preserve_strings: bool = True) -> str:
    """Strip Lean 4 `--` line comments and nested `/- ... -/` block comments.

    Preserves newline counts so line numbers remain accurate.
    Optionally replaces string literal contents with spaces so forbidden-token
    scans do not false-positive on text inside strings.
    """
    out: list[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    in_string = False

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append(ch + nxt if preserve_strings else "  ")
                i += 2
                continue
            if ch == '"':
                in_string = False
                out.append('"')
                i += 1
                continue
            out.append(ch if (preserve_strings or ch == "\n") else " ")
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append('"')
            i += 1
            continue

        if ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _is_eq_compiler_bar(chunk: str, j: int) -> bool:
    """Return True if `chunk[j] == '|'` opens an equation-compiler pattern clause (`| pat => ...`),
    as opposed to Mathlib absolute-value notation (`|a - b| ≤ ... := ...`) or `||`/`|>`/`<|`.
    """
    if chunk[j] != "|":
        return False
    if j > 0 and chunk[j - 1] in "|<":
        return False
    if j + 1 < len(chunk) and chunk[j + 1] in "|>":
        return False
    # Equation-compiler clauses begin at the start of a line (only horizontal whitespace since `\n`).
    line_start = chunk.rfind("\n", 0, j)
    if line_start < 0 or chunk[line_start + 1 : j].strip():
        return False
    # Look ahead at nesting depth 0: an equation-compiler branch hits `=>` before `:=` or a closing `|`.
    d = 0
    k = j + 1
    while k < len(chunk):
        ch = chunk[k]
        if ch in "([{":
            d += 1
        elif ch in ")]}":
            d = max(0, d - 1)
        elif d == 0:
            if chunk[k : k + 2] == "=>":
                return True
            if chunk[k : k + 2] == ":=":
                return False
            if ch == "|" and not (k + 1 < len(chunk) and chunk[k + 1] in "|>") and not (k > 0 and chunk[k - 1] in "|<"):
                return False
        k += 1
    return False


def _outer_hyp_prefix_end(ret_type: str) -> int:
    """Return the index in `ret_type` just after outer top-level `∀ ...,` / `H →` prefixes,
    stopping before existential (`∃`), conjunction (`∧`), or nested quantifier conclusions so
    `→` inside binder types (`∀ x : A → B, ...`, `∃ k : Fin 16 → ℝ, ...`) is never split.
    """
    n = len(ret_type)
    pos = 0

    def _kw_at(idx: int, kw: str) -> bool:
        end = idx + len(kw)
        if ret_type[idx:end] != kw:
            return False
        if idx > 0 and _is_lean_ident_char(ret_type[idx - 1]):
            return False
        if end < n and _is_lean_ident_char(ret_type[end]):
            return False
        return True

    while pos < n:
        scan = pos
        while scan < n and ret_type[scan].isspace():
            scan += 1
        if scan >= n:
            break

        # Unparenthesized existential is the conclusion itself — replace the whole thing.
        if ret_type[scan] == "∃" or _kw_at(scan, "Exists"):
            break

        # Outer universal quantifier `∀ ... ,` or `forall ... ,`
        if ret_type[scan] == "∀" or _kw_at(scan, "forall"):
            k = scan + (1 if ret_type[scan] == "∀" else 6)
            depth = 0
            comma_at = None
            while k < n:
                ch = ret_type[k]
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth = max(0, depth - 1)
                elif depth == 0 and ch == ",":
                    comma_at = k
                    break
                k += 1
            if comma_at is None:
                break
            pos = comma_at + 1
            continue

        # Otherwise scan at depth 0 for a top-level implication arrow `→` / `->`.
        # Stop if we hit an unparenthesized quantifier/lambda mid-expression (e.g. `P ∧ ∀ x : A → B, Q x`),
        # since any subsequent `→` belongs inside that inner binder rather than an outer hypothesis.
        depth = 0
        k = scan
        arrow_end = None
        while k < n:
            ch = ret_type[k]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif depth == 0:
                if ch in ("∀", "∃", "λ") or _kw_at(k, "forall") or _kw_at(k, "Exists") or _kw_at(k, "fun"):
                    break
                if ch == "→":
                    arrow_end = k + 1
                    break
                if ret_type[k : k + 2] == "->":
                    arrow_end = k + 2
                    break
            k += 1
        if arrow_end is not None:
            pos = arrow_end
            continue
        break

    return pos


def find_decl_spans(code_no_comments: str) -> dict[str, dict[str, object]]:
    """Extract top-level declarations and their normalized signatures up to `:=` or `where`.

    Keys are namespace-qualified declaration names (e.g. `Foo.Bar.thm`), while each
    entry records both `short_name` and `qualified_name` (plus `namespace` and
    `is_private`).
    """
    matches = list(DECL_START_RE.finditer(code_no_comments))
    scope_cmds = list(SCOPE_CMD_RE.finditer(code_no_comments))
    decls: dict[str, dict[str, object]] = {}

    scope_stack: list[tuple[str, list[str] | None]] = []
    scope_idx = 0

    for idx, m in enumerate(matches):
        start = m.start("decl")
        while scope_idx < len(scope_cmds) and scope_cmds[scope_idx].start() < start:
            sc = scope_cmds[scope_idx]
            _apply_scope_cmd(scope_stack, sc.group(1), sc.group(2))
            scope_idx += 1

        kind = m.group("kind")
        short_name = m.group("name")
        active_ns = _active_namespace(scope_stack)
        qualified_name = _qualify_name(active_ns, short_name)
        header_prefix = code_no_comments[start : m.start("kind")]
        is_private = bool(re.search(r"\bprivate\b", header_prefix))

        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(code_no_comments)
        chunk = code_no_comments[start:end]

        # Locate top-level `:=` or `where` delimiter outside (), [], {},
        # skipping `:=` belonging to local `let`/`letI`/`have`/`haveI` bindings
        # inside the return type (after the declaration's top-level `:`).
        sig_end = None
        depth = 0
        seen_top_colon = False
        pending_local_assign = 0
        j = m.end() - start
        while j < len(chunk):
            c = chunk[j]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth = max(0, depth - 1)
            elif depth == 0:
                if chunk[j:j + 2] == ":=":
                    if pending_local_assign > 0:
                        pending_local_assign -= 1
                        j += 2
                        continue
                    sig_end = j
                    break
                if c == ":" and (j + 1 >= len(chunk) or chunk[j + 1] != "="):
                    seen_top_colon = True
                if seen_top_colon and pending_local_assign == 0 and _is_eq_compiler_bar(chunk, j):
                    sig_end = j
                    break
                if seen_top_colon and (j == 0 or not _is_lean_ident_char(chunk[j - 1])):
                    for kw in ("letI", "let", "haveI", "have"):
                        kw_len = len(kw)
                        if chunk[j:j + kw_len] == kw and (
                            j + kw_len == len(chunk) or not _is_lean_ident_char(chunk[j + kw_len])
                        ):
                            pending_local_assign += 1
                            j += kw_len
                            break
                    else:
                        if chunk[j:j + 5] == "where" and (j == 0 or chunk[j - 1].isspace()) and (
                            j + 5 == len(chunk) or chunk[j + 5].isspace()
                        ) and pending_local_assign == 0:
                            sig_end = j
                            break
                        j += 1
                        continue
                    continue
                if chunk[j:j + 5] == "where" and (j == 0 or chunk[j - 1].isspace()) and (
                    j + 5 == len(chunk) or chunk[j + 5].isspace()
                ) and pending_local_assign == 0:
                    sig_end = j
                    break
            j += 1

        raw_sig = chunk[:sig_end] if sig_end is not None else chunk
        norm_sig = re.sub(r"\s+", " ", raw_sig).strip()
        decls[qualified_name] = {
            "kind": kind,
            "name": qualified_name,
            "short_name": short_name,
            "qualified_name": qualified_name,
            "namespace": active_ns,
            "is_private": is_private,
            "start": start,
            "line_start": m.start(),
            "end": end,
            "sig_end_abs": start + sig_end if sig_end is not None else None,
            "raw_sig": raw_sig,
            "norm_sig": norm_sig,
            "line": code_no_comments.count("\n", 0, start) + 1,
        }
    return decls


def resolve_decl_name(decls: dict[str, dict[str, object]], query: str) -> str:
    """Resolve a user-supplied short or namespace-qualified theorem name uniquely."""
    norm_q = query[len("_root_."):] if query.startswith("_root_.") else query
    if norm_q in decls:
        return norm_q

    short_matches = [
        qname for qname, info in decls.items() if info.get("short_name") == norm_q
    ]
    if len(short_matches) == 1:
        return short_matches[0]
    if len(short_matches) > 1:
        raise ValueError(
            f"Ambiguous theorem name `{query}` matches multiple declarations: "
            f"{', '.join(short_matches)}; pass a namespace-qualified name."
        )

    suffix = f".{norm_q}"
    suffix_matches = [qname for qname in decls if qname.endswith(suffix)]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if len(suffix_matches) > 1:
        raise ValueError(
            f"Ambiguous theorem name `{query}` matches multiple declarations: "
            f"{', '.join(suffix_matches)}; pass a fully qualified name."
        )

    raise KeyError(f"Theorem `{query}` not found in file")


def scan_forbidden(code_masked: str) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    for label, pat, desc in FORBIDDEN_PATTERNS:
        for m in pat.finditer(code_masked):
            line = code_masked.count("\n", 0, m.start()) + 1
            errors.append(f"[FAIL:{label}] line {line}: {desc}")

    for label, pat, desc in WARNING_PATTERNS:
        for m in pat.finditer(code_masked):
            line = code_masked.count("\n", 0, m.start()) + 1
            warnings.append(f"[WARN:{label}] line {line}: {desc}")

    return errors, warnings


def compare_signatures(
    spec_text: str, cand_text: str, target_theorems: list[str] | None
) -> list[str]:
    spec_decls = find_decl_spans(strip_lean_comments(spec_text))
    cand_decls = find_decl_spans(strip_lean_comments(cand_text))
    errors: list[str] = []

    names_to_check = target_theorems if target_theorems else list(spec_decls.keys())
    for query in names_to_check:
        try:
            spec_key = resolve_decl_name(spec_decls, query)
        except KeyError:
            bare_short = query.rsplit(".", 1)[-1]
            if bare_short in spec_decls and not str(spec_decls[bare_short].get("namespace", "")):
                spec_key = bare_short
            else:
                errors.append(f"[FAIL:spec_missing] Target `{query}` not found in spec file")
                continue
        except ValueError as exc:
            errors.append(f"[FAIL:spec_ambiguous] {exc}")
            continue

        if spec_key in cand_decls:
            cand_key = spec_key
        else:
            try:
                cand_key = resolve_decl_name(cand_decls, query)
            except KeyError:
                errors.append(
                    f"[FAIL:missing_decl] Required declaration `{spec_key}` missing in candidate"
                )
                continue
            except ValueError as exc:
                errors.append(f"[FAIL:cand_ambiguous] {exc}")
                continue
            spec_ns = str(spec_decls[spec_key].get("namespace", ""))
            cand_ns = str(cand_decls[cand_key].get("namespace", ""))
            if spec_ns and cand_ns != spec_ns:
                errors.append(
                    f"[FAIL:namespace_drift] `{query}` namespace changed!\n"
                    f"  Spec:      {spec_key}\n"
                    f"  Candidate: {cand_key}"
                )
                continue

        if spec_decls[spec_key]["norm_sig"] != cand_decls[cand_key]["norm_sig"]:
            errors.append(
                f"[FAIL:signature_drift] `{spec_key}` signature changed!\n"
                f"  Spec:      {spec_decls[spec_key]['norm_sig']}\n"
                f"  Candidate: {cand_decls[cand_key]['norm_sig']}"
            )
    return errors


def build_vacuity_probe(src: str, theorem_name: str) -> str:
    """Replace the target theorem's conclusion with an opaque uninhabited Prop `_AuditVacQ`.

    If Lean still compiles the modified file, the proof body is goal-independent
    (most commonly deriving `False` from contradictory hypotheses).
    """
    clean = strip_lean_comments(src)
    decls = find_decl_spans(clean)
    try:
        resolved = resolve_decl_name(decls, theorem_name)
    except KeyError:
        raise ValueError(f"Theorem `{theorem_name}` not found in file") from None

    info = decls[resolved]
    sig_end_abs = info["sig_end_abs"]
    if sig_end_abs is None:
        raise ValueError(f"Could not locate `:=` for `{resolved}`")

    start = int(info["start"])
    sig = clean[start:int(sig_end_abs)]

    # Find the top-level `:` separating binders from the return type
    depth = 0
    colon_pos = None
    i = 0
    while i < len(sig):
        c = sig[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and c == ":" and (i + 1 >= len(sig) or sig[i + 1] != "="):
            colon_pos = i
            break
        i += 1

    if colon_pos is None:
        raise ValueError(f"Could not locate top-level return-type `:` for `{resolved}`")

    # Preserve outer top-level `∀ ...,` and `H →` prefixes so `intro` tactics still elaborate,
    # without splitting arrows inside nested binder types (`∀ x : A → B, ...`, `∃ k : Fin 16 → ℝ, ...`)
    # or inside conjunction conclusions (`P ∧ ∀ x : A → B, Q x`).
    ret_type = sig[colon_pos + 1 :]
    replace_offset = _outer_hyp_prefix_end(ret_type)

    new_sig = sig[: colon_pos + 1] + ret_type[:replace_offset] + " _AuditVacQ "
    # insert the opaque before any same-line (`@[simp] theorem`) or preceding-line attributes
    insert_at = _attr_block_start(clean, int(info["line_start"]))
    probe_header = "opaque _AuditVacQ : Prop\n"
    # Truncate after the target declaration: later declarations that use the target would
    # otherwise fail to elaborate against the opaque conclusion, and that unrelated failure
    # would be misread as "probe rejected" (a false non-vacuity pass).
    rewritten = (
        clean[:insert_at]
        + probe_header
        + clean[insert_at:start]
        + new_sig
        + clean[int(sig_end_abs) : int(info["end"])]
    )
    return rewritten


def _find_lean_tool(tool: str) -> str | None:
    found = shutil.which(tool)
    if found:
        return found
    elan_bin = Path.home() / ".elan" / "bin" / tool
    if elan_bin.is_file() and os.access(elan_bin, os.X_OK):
        return str(elan_bin)
    return None


def _resolve_lake_dir(lean_path: Path, lake_dir: Path | None) -> Path | None:
    if lake_dir is not None:
        return lake_dir
    for parent in [lean_path.parent, *lean_path.parent.parents]:
        if (parent / "lakefile.toml").is_file() or (parent / "lakefile.lean").is_file():
            return parent
    return None


def _has_lean_toolchain_in_ancestors(start_dir: Path) -> bool:
    for parent in [start_dir, *start_dir.parents]:
        if (parent / "lean-toolchain").is_file():
            return True
    return False


def _fallback_elan_toolchain(elan_bin: str | None) -> str | None:
    if not elan_bin:
        return None
    proc = subprocess.run([elan_bin, "toolchain", "list"], capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    for ln in lines:
        if "(default)" in ln:
            return None  # User already has a default toolchain configured.
    if not lines:
        return None
    return lines[0].split()[0]


def run_lean_file(lean_path: Path, lake_dir: Path | None) -> tuple[int, str]:
    eff_lake_dir = _resolve_lake_dir(lean_path, lake_dir)
    lake_bin = _find_lean_tool("lake")
    lean_bin = _find_lean_tool("lean")
    if eff_lake_dir is not None and lake_bin:
        cmd = [lake_bin, "env", "lean", str(lean_path)]
        cwd = str(eff_lake_dir)
    elif lean_bin:
        cmd = [lean_bin, str(lean_path)]
        cwd = str(eff_lake_dir) if eff_lake_dir else str(lean_path.parent)
    else:
        return 127, "Neither `lake` nor `lean` found on PATH or in `$HOME/.elan/bin`."

    env = os.environ.copy()
    elan_dir = str(Path.home() / ".elan" / "bin")
    if elan_dir not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = elan_dir + os.pathsep + env.get("PATH", "")
    if "ELAN_TOOLCHAIN" not in env and not _has_lean_toolchain_in_ancestors(Path(cwd)):
        fallback_tc = _fallback_elan_toolchain(_find_lean_tool("elan"))
        if fallback_tc:
            env["ELAN_TOOLCHAIN"] = fallback_tc

    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, combined.strip()


def run_axiom_check(
    cand_path: Path, theorems: list[str], lake_dir: Path | None
) -> list[str]:
    errors: list[str] = []
    src = cand_path.read_text(encoding="utf-8")
    clean = strip_lean_comments(src)
    decls = find_decl_spans(clean)
    if theorems:
        targets: list[str] = []
        for t in theorems:
            try:
                targets.append(resolve_decl_name(decls, t))
            except (KeyError, ValueError) as exc:
                errors.append(f"[FAIL:unknown_theorem] {exc}")
        if errors:
            return errors
    else:
        targets = [
            qname
            for qname, d in decls.items()
            if d["kind"] in ("theorem", "lemma")
        ]
    if not targets:
        return ["[FAIL:no_theorems] No theorem/lemma declarations found for #print axioms check"]

    print_lines = "\n".join(f"#print axioms _root_.{t}" for t in targets)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", dir=str(cand_path.parent), delete=False, encoding="utf-8"
    ) as tf:
        tf.write(src + "\n\n-- Audit axiom check\n" + print_lines + "\n")
        tmp_path = Path(tf.name)

    try:
        rc, out = run_lean_file(tmp_path, lake_dir)
        if rc != 0:
            errors.append(f"[FAIL:lean_compile] Lean compilation failed (exit {rc}):\n{out}")
            return errors

        # Parse `'foo' depends on axioms: [propext, Classical.choice, Quot.sound]`
        for line in out.splitlines():
            m = re.search(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]", line)
            if m:
                thm = m.group(1)
                axioms = {a.strip() for a in m.group(2).split(",") if a.strip()}
                bad = sorted(axioms - STANDARD_AXIOMS)
                if bad:
                    errors.append(
                        f"[FAIL:nonstandard_axioms] `{thm}` depends on disallowed axioms: {bad}"
                    )
    finally:
        tmp_path.unlink(missing_ok=True)

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic Lean 4 proof soundness, signature, axiom, and vacuity auditor."
    )
    parser.add_argument("candidate", type=Path, help="Candidate Lean 4 file to audit")
    parser.add_argument("--spec", type=Path, help="Frozen specification Lean 4 file to verify signatures against")
    parser.add_argument(
        "--theorem",
        action="append",
        dest="theorems",
        help="Target theorem name (repeatable). Defaults to all declarations in --spec or all theorems in candidate.",
    )
    parser.add_argument(
        "--strip-comments",
        action="store_true",
        help="Print comment-stripped Lean source (for independent back-translation review) and exit.",
    )
    parser.add_argument(
        "--emit-vacuity-probe",
        type=Path,
        help="Write an opaque-conclusion vacuity probe Lean file for the first --theorem and exit.",
    )
    parser.add_argument(
        "--run-lean",
        action="store_true",
        help="Compile candidate with `lake env lean` / `lean` and verify `#print axioms` allowlist.",
    )
    parser.add_argument(
        "--vacuity-check",
        action="store_true",
        help="With --run-lean, compile the opaque-conclusion probe for --vacuity-theorem (or --theorem) and fail if it succeeds.",
    )
    parser.add_argument(
        "--vacuity-theorem",
        action="append",
        dest="vacuity_theorems",
        help="Target theorem(s) for --vacuity-check only (repeatable), without restricting --spec or #print axioms coverage.",
    )
    parser.add_argument(
        "--lake-dir",
        type=Path,
        default=None,
        help="Working directory containing lakefile.lean / lakefile.toml for `lake env lean`.",
    )
    args = parser.parse_args()

    if not args.candidate.is_file():
        print(f"ERROR: Candidate file not found: {args.candidate}", file=sys.stderr)
        return 2

    src = args.candidate.read_text(encoding="utf-8")

    if args.strip_comments:
        stripped = strip_lean_comments(src, preserve_strings=True)
        # Collapse blank spaces left on comment-only lines for cleaner reading
        lines = [line.rstrip() for line in stripped.splitlines()]
        print("\n".join(lines))
        return 0

    if args.emit_vacuity_probe:
        if not args.theorems:
            print("ERROR: --emit-vacuity-probe requires --theorem <Name>", file=sys.stderr)
            return 2
        probe = build_vacuity_probe(src, args.theorems[0])
        args.emit_vacuity_probe.write_text(probe, encoding="utf-8")
        print(f"[OK] Wrote opaque-conclusion vacuity probe for `{args.theorems[0]}` to {args.emit_vacuity_probe}")
        return 0

    errors: list[str] = []
    warnings: list[str] = []

    # 1. Static forbidden construct scan (comments and string bodies masked)
    masked = strip_lean_comments(src, preserve_strings=False)
    e1, w1 = scan_forbidden(masked)
    errors.extend(e1)
    warnings.extend(w1)

    # 2. Frozen specification signature check
    if args.spec:
        if not args.spec.is_file():
            print(f"ERROR: Spec file not found: {args.spec}", file=sys.stderr)
            return 2
        spec_src = args.spec.read_text(encoding="utf-8")
        errors.extend(compare_signatures(spec_src, src, args.theorems))

    # 3. Optional live Lean kernel + `#print axioms` + vacuity check
    if args.run_lean:
        errors.extend(run_axiom_check(args.candidate, args.theorems or [], args.lake_dir))
        if args.vacuity_check:
            targets = args.vacuity_theorems or args.theorems or []
            if not targets:
                warnings.append("[WARN:vacuity_skipped] Pass --vacuity-theorem or --theorem <Name> to run --vacuity-check")
            for t in targets:
                try:
                    probe = build_vacuity_probe(src, t)
                except ValueError as exc:
                    errors.append(f"[FAIL:vacuity_build] {exc}")
                    continue
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".lean", dir=str(args.candidate.parent), delete=False, encoding="utf-8"
                ) as tf:
                    tf.write(probe)
                    probe_path = Path(tf.name)
                try:
                    rc, out = run_lean_file(probe_path, args.lake_dir)
                    if rc == 0:
                        errors.append(
                            f"[FAIL:vacuous_proof] `{t}` still compiled with opaque conclusion `_AuditVacQ`! "
                            "Hypotheses are likely contradictory (deriving False)."
                        )
                finally:
                    probe_path.unlink(missing_ok=True)

    for w in warnings:
        print(w)
    for e in errors:
        print(e)

    if errors:
        print(f"\nAUDIT FAILED ({len(errors)} error(s), {len(warnings)} warning(s))")
        return 1

    print(f"AUDIT PASSED (0 errors, {len(warnings)} warning(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
