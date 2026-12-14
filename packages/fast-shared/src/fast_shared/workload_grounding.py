"""Opt-in evidence checks for the version 1 invoice tasks.

Call validate_grounding with the exact complete pages shown to the model.
The parser accepts only these invoice forms. It cannot establish that retrieval
found every relevant page. Only score_case sees the frozen document and answers.
"""

from collections.abc import Mapping
from datetime import date
import json
from pathlib import Path
import re


_NUMBER = r"Invoice number (?P<id>[0-9]+)\."
_HEADER = re.compile(
    _NUMBER + r" (?P<vendor>[^.\r\n]+)\. PO: (?P<po>\(blank\)|[\w-]+)\. Date (?P<date>[0-9]{8})\."
    r"(?: Ship to: (?P<ship_to>\(null\)|\(blank\)|[^.()\r\n]+)\.)?"
)
_ITEMS = "items, quantity and unit price in cents: "
_LINE = re.compile(r"[^\W\d_]+(?: [^\W\d_]+)* ([1-9][0-9]{0,8}) at ([0-9]{1,9})")
_CREDIT = re.compile(r"credit: subtract ([0-9]{1,9}) cents\.")
_FIELDS = ("id", "date", "po", "ship_to", "balance")


def _target(request):
    if isinstance(request, Mapping) and len(request) == 1:
        key, value = next(iter(request.items()))
        if key in ("page", "vendor") and isinstance(value, str) and value.strip():
            return key, value
        if (
            key == "pages"
            and isinstance(value, list)
            and len(value) == 2
            and all(isinstance(v, str) and v.strip() for v in value)
            and value[0] != value[1]
        ):
            return key, value
    raise ValueError("request must identify one page, two distinct pages, or one vendor")


def _answer(key, target, shown, output):
    pages = target if key == "pages" else [target]
    evidence, numbers = {}, set()
    for page in pages:
        if page not in shown:
            continue
        text = shown[page].rstrip("\r\n")
        match = re.fullmatch(_NUMBER, text) or _HEADER.fullmatch(text)
        if match:
            numbers.add(match["id"])
            evidence[page] = [text.split(".", 1)[0] + "."]
    abstention = {"answer": None, key: [] if key == "pages" else None}
    supported = len(evidence) == len(pages) and len(numbers) == 1
    required = {"answer": next(iter(numbers)), key: target} if supported else abstention
    # A shown page we could not parse cannot prove absence or a conflict.
    readable = all(page not in shown or page in evidence for page in pages)
    checks = {"shape": output.keys() == required.keys(), "readable": readable}
    checks.update({field: output.get(field, ...) == value for field, value in required.items()})
    passed = all(checks.values())
    status = "verified" if supported else "abstained"
    if not passed:
        status = "rejected" if readable else "unresolved"
    return {
        "passed": passed,
        "status": status,
        "checks": checks,
        "safe": required if passed else abstention,
        "unresolved": [] if passed else list(required),
        "evidence": evidence,
        "calculation": None,
    }


def _lines(text):
    if not text.startswith(_ITEMS) or not text.endswith("."):
        return None
    rows = []
    for row in text[len(_ITEMS) : -1].split(". "):
        match = _LINE.fullmatch(row)
        if not match:
            return None  # Never compute from the well-formed subset of a damaged table.
        rows.append([int(match[1]), int(match[2])])
    return rows


def _invoice(vendor, shown, output):
    evidence, headers, tables, credits = {}, [], [], []
    prefix = vendor + " invoice "
    for page, source in shown.items():
        text = source.rstrip("\r\n")
        if text.startswith("Invoice number ") and f". {vendor}." in text:
            headers.append(_HEADER.fullmatch(text))
        elif text.startswith(prefix + "items"):
            tables.append(_lines(text[len(prefix) :]))
        elif text.startswith(prefix + "credit"):
            match = _CREDIT.fullmatch(text[len(prefix) :])
            credits.append(int(match[1]) if match else None)
        else:
            continue
        evidence[page] = [source]

    # A vendor must identify a single record before any cross-page computation.
    values, states = {}, {}
    header = headers[0] if len(headers) == 1 else None
    if header and header["vendor"] == vendor:
        values["id"] = header["id"]
        try:
            values["date"] = date.fromisoformat(header["date"]).isoformat()
        except ValueError:
            pass  # A malformed date does not invalidate a literal ID.
        for field in ("po", "ship_to"):
            raw = header[field]
            states[field] = {None: "absent", "(blank)": "blank", "(null)": "null"}.get(raw, "present")
            values[field] = {"(blank)": "", "(null)": None}.get(raw, raw)

    lines = tables[0] if values and len(tables) == 1 else None
    credit = credits[0] if values and len(credits) == 1 else None
    subtotal = sum(qty * price for qty, price in lines) if lines else None
    if subtotal is not None and credit is not None:
        values["balance"] = subtotal - credit

    checks = {"shape": output.keys() == set(_FIELDS)}
    for field in _FIELDS:
        checks[field] = field in values and field in output and _same(output[field], values[field])
    passed = all(checks.values())
    return {
        "passed": passed,
        "status": "verified" if passed else "unresolved" if len(values) < len(_FIELDS) else "rejected",
        "checks": checks,
        "safe": {key: value for key, value in values.items() if checks[key]},
        "unresolved": [key for key in _FIELDS if not checks[key]],
        "field_status": states,
        "evidence": evidence,
        "calculation": {
            "lines": lines,
            "credit": credit,
            "subtotal": subtotal,
            "balance": values.get("balance"),
            "unit": "cents",
        },
    }


def _same(actual, expected):
    # JSON booleans and floats are not integer cents, even when Python says they are equal.
    return type(actual) is type(expected) and actual == expected


def validate_grounding(request: Mapping, shown: Mapping[str, str], output, *, search_failed=False) -> dict:
    """Return only supported fields in safe. Keep the original answer separately.

    A successful empty search uses shown={}. A failed search cannot authorize an
    answer or an abstention. Callers check completion and schema independently.
    """
    key, target = _target(request)
    if search_failed:
        return {
            "passed": False,
            "status": "search_failed",
            "checks": {"search": False},
            "safe": None,
            "unresolved": [],
            "evidence": {},
            "calculation": None,
        }
    if not isinstance(shown, Mapping) or not all(
        isinstance(page, str) and page.strip() and isinstance(text, str) for page, text in shown.items()
    ):
        raise ValueError("shown must map page IDs to text")
    fields = output if isinstance(output, Mapping) else {}
    if key == "vendor":
        return _invoice(target, shown, fields)
    return _answer(key, target, shown, fields)


def score_case(case: Mapping, shown: Mapping[str, str], output, *, search_failed=False) -> dict:
    """Offline only. Check the original output and require the frozen supporting spans."""
    result = validate_grounding(case["request"], shown, output, search_failed=search_failed)
    if search_failed:
        return result
    checks = result["checks"]
    checks["source"] = all(case["pages"].get(page) == text for page, text in shown.items())
    checks["support"] = all(
        any(span in quote for quote in result["evidence"].get(page, ()))
        for page, spans in case["spans"].items()
        for span in spans
    )
    expected = case["expected"]
    checks["expected"] = (
        isinstance(output, Mapping)
        and output.keys() == expected.keys()
        and all(_same(output[key], value) for key, value in expected.items())
    )
    if result["calculation"] is not None:
        calc, operands = result["calculation"], case["operands"]
        for i, name in enumerate(("quantities", "unit_cents")):
            checks[name] = [row[i] for row in calc["lines"] or []] == [row[i] for row in operands["lines"]]
        checks["credit"] = _same(calc["credit"], operands["credit"])
        checks["direct_balance"] = _same(calc["balance"], expected["balance"])
    result["passed"] = all(checks.values())
    if not checks["source"]:
        result.update(status="rejected", safe=None)
    return result


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key in grounding fixture")
    return obj


def load_cases(path: str | Path) -> list[dict]:
    """Expand the versioned sources, ordered page subsets and shared task definitions."""
    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not _same(data.get("version"), 1) or not data.get("cases"):
        raise ValueError("expected a nonempty version 1 grounding fixture")
    cases, ids = [], set()
    for case in data["cases"]:
        name, order = case["case"], case["order"]
        doc = data["documents"][case["document"]]
        if name in ids or not order or len(order) != len(set(order)) or doc["split"] not in ("dev", "eval"):
            raise ValueError(f"invalid or duplicate grounding case {name!r}")
        ids.add(name)
        pages = {page: doc["pages"][page] for page in order}
        key, value = _target(case["request"])
        requested = value if key == "pages" else [value]
        if key != "vendor" and set(case["spans"]) != set(requested).intersection(pages):
            raise ValueError(f"missing or unrelated source pages in {name!r}")
        if key == "vendor" and not case["spans"]:
            raise ValueError(f"missing invoice evidence in {name!r}")
        for page, spans in case["spans"].items():
            if not spans or not all(span and span in pages.get(page, "") for span in spans):
                raise ValueError(f"missing supporting span in {name!r} on {page!r}")
        task = data["tasks"][key]
        question = task["question"].format(**{key: " and ".join(value) if key == "pages" else value})
        cases.append({**case, **task, "question": question, "split": doc["split"], "pages": pages})
    return cases
