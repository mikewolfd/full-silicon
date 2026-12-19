"""T5-Reverse Unanchored Defense-Attorney Critic for unexpected `KILL` / `FAIL` outcomes.

Pure Python 3.12+ standard library ONLY (zero numpy, scipy, mlx, or third-party deps).

Symmetric dual to T5 (`build_fresh_confirm_prompt` / `parse_review_verdict`):
- Invoked opt-in on unexpected `KILL` / `FAIL` outcomes to audit whether the failure was caused
  by a defective rubric, specification, test harness, or oracle rather than a genuine regression.
- Explicitly audits:
  1) Rubric-as-a-Variable (arXiv:2612.22475): `compounding`, `subjectivizing`, `context_removal`;
  2) TDM (arXiv:2612.21269): `spec_trace_discrepancy` (specification vs. execution-trace mismatch);
  3) Evaluation infrastructure defects: `harness_bug`, `oracle_defect`.
- Hard invariants enforced fail-closed in `parse_defense_audit_verdict`:
  - Rejects weaker/lighter-tier critics AND unverified critic tiers when `enforce_capability_parity=True`
    (Dead End #55a), and rejects same-family critics when `enforce_family_disjoint=True` (honoring the
    `"unknown"` family sentinel from `models.py` unless `strict_family_attestation=True`);
  - Rejects `DEFECTIVE_SPEC` lacking non-empty `inspection_anchors` or valid `defect_class`,
    and enforces concrete anchors + null `defect_class` on `UPHOLD_KILL` and `INCONCLUSIVE`;
  - Enforces **advisory-only** triage: `can_override_to_proceed` is ALWAYS `False` (enforced inside
    `DefenseAuditVerdict.__post_init__`, never silently overrides a `KILL`/`FAIL` into `PROCEED`).
- Statistical calibration, sequential Early-KILL monitoring, mandatory host-verified witness gating,
  and blind negative-control prompt/artifact sanitization:
  - Exact one-sided `(1 - delta)` Clopper-Pearson upper confidence bound (`clopper_pearson_upper`)
    via pure-stdlib `math.lgamma` log-sum-exp binomial CDF bisection (NEVER Wilson for gating);
  - Conditional Bayes PPV guard (`defense_audit_bayes_ppv`) with explicit `P(D | FAIL)` and `recall`;
  - Pure-stdlib 5-point composite-valid mixture e-process (`EarlyKillNegativeControlMonitor`)
    supported strictly on `(alpha_star, 1]` for anytime-valid Early-KILL;
  - Mandatory host-verified `DeterministicDefectWitness` required for ALL `DEFECTIVE_SPEC`
    retirement recommendations (NEVER accepts LLM self-attested witnesses or witness-free quorum);
  - Fail-closed blind negative-control sanitizer (`ControlLeakageError`, zero `"[REDACTED]"` side-channel).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
import json
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

from .models import LIGHT_HELPER_RE, DagSpec, LaneSpec, NodeSpec, RoleConfig, _model_family

__all__ = [
    "BayesPpvSummary",
    "ControlLeakageError",
    "DEFAULT_CALIBRATION_MAX_DELTA",
    "DEFAULT_CALIBRATION_MIN_CONTROLS",
    "DEFAULT_CALIBRATION_MIN_PPV",
    "DEFAULT_EARLY_KILL_GRID",
    "DEFAULT_EARLY_KILL_WEIGHTS",
    "DEFAULT_PPV_50_CLIFF",
    "DEFECT_CLASS_DESCRIPTIONS",
    "DEFENSE_AUDIT_ROLE",
    "DefenseAuditVerdict",
    "DefenseTag",
    "DefectClass",
    "DeterministicDefectWitness",
    "EXACT_CLOPPER_PEARSON_METHOD",
    "EarlyKillNegativeControlMonitor",
    "EarlyKillSnapshot",
    "LIGHT_HELPER_RE",
    "MONITOR_STATE_FILENAME",
    "NegativeControlCalibration",
    "RetirementEligibility",
    "VALID_DEFECT_CLASSES",
    "assess_retirement_eligibility",
    "binom_cdf",
    "build_blind_defense_audit_prompt_for_spec",
    "build_defense_audit_prompt",
    "build_defense_audit_prompt_for_spec",
    "clopper_pearson_upper",
    "correlated_quorum_false_exoneration",
    "defense_audit_bayes_ppv",
    "evaluate_negative_control_calibration",
    "find_control_label_leaks",
    "is_deterministic_physical_fail",
    "is_lighter_tier_model",
    "load_negative_control_calibration",
    "load_persisted_early_kill_monitor",
    "parse_defense_audit_verdict",
    "parse_deterministic_witness",
    "record_persisted_early_kill_observation",
    "run_host_defense_witness_cmd",
    "sanitize_pre_audit_for_blind_defense",
    "scan_node_dir_for_control_leaks",
]

DEFENSE_AUDIT_ROLE: str = "defense_audit"
DEFAULT_CALIBRATION_MAX_DELTA: float = 0.05
DEFAULT_CALIBRATION_MIN_CONTROLS: int = 62
DEFAULT_CALIBRATION_MIN_PPV: float = 0.80
MONITOR_STATE_FILENAME: str = "negative_control_monitor.json"


class DefenseTag(StrEnum):
    """Closed verdict enum for the T5-Reverse defense-attorney critic."""

    UPHOLD_KILL = "UPHOLD_KILL"
    DEFECTIVE_SPEC = "DEFECTIVE_SPEC"
    INCONCLUSIVE = "INCONCLUSIVE"
    ERROR = "ERROR"


class DefectClass(StrEnum):
    """Closed defect taxonomy grounded in Rubric-as-a-Variable (2612.22475) + TDM (2612.21269)."""

    COMPOUNDING = "compounding"
    SUBJECTIVIZING = "subjectivizing"
    CONTEXT_REMOVAL = "context_removal"
    SPEC_TRACE_DISCREPANCY = "spec_trace_discrepancy"
    HARNESS_BUG = "harness_bug"
    ORACLE_DEFECT = "oracle_defect"


VALID_DEFECT_CLASSES: frozenset[str] = frozenset(dc.value for dc in DefectClass)

DEFECT_CLASS_DESCRIPTIONS: dict[str, str] = {
    DefectClass.COMPOUNDING.value: (
        "Rubric-as-a-Variable (2612.22475): conflates multiple orthogonal criteria into one brittle "
        "all-or-nothing gate or double-penalizes a single minor issue."
    ),
    DefectClass.SUBJECTIVIZING.value: (
        "Rubric-as-a-Variable (2612.22475): replaces verifiable objective criteria with ambiguous, "
        "underspecified, or taste-based judge instructions."
    ),
    DefectClass.CONTEXT_REMOVAL.value: (
        "Rubric-as-a-Variable (2612.22475): strips necessary task context, input constraints, or "
        "valid framing so the grader judges an incomplete slice out of context."
    ),
    DefectClass.SPEC_TRACE_DISCREPANCY.value: (
        "TDM (2612.21269): concrete mismatch between the stated specification/preregistration "
        "contract and the actual execution trace or verifier predicate."
    ),
    DefectClass.HARNESS_BUG.value: (
        "Deterministic evaluation harness defect (truncation confound, parser bug, broken path/env "
        "wiring, schema mismatch, or wrong command invocation)."
    ),
    DefectClass.ORACLE_DEFECT.value: (
        "Corrupted reference label, contradictory unit-test assertion, impossible ground-truth "
        "expectation, or invalid fixture payload."
    ),
}


@dataclass(frozen=True, slots=True)
class DefenseAuditVerdict:
    """Immutable, fail-closed, strictly advisory verdict from a T5-Reverse defense-attorney audit."""

    node_id: str
    verdict: DefenseTag
    summary: str
    defect_class: DefectClass | None = None
    rubric_variable_findings: tuple[str, ...] = ()
    spec_vs_trace_discrepancies: tuple[str, ...] = ()
    inspection_anchors: tuple[str, ...] = ()
    advisory_only: bool = True
    can_override_to_proceed: bool = False
    requires_human_triage: bool = False
    physical_invariant_locked: bool = False
    triage_route: str = "REJECTED_AUDIT"
    rejection_reason: str | None = None
    override_blocked_reason: str | None = None
    raw: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.can_override_to_proceed is not False:
            raise ValueError(
                "DefenseAuditVerdict is strictly advisory-only; can_override_to_proceed must be False"
            )
        if self.advisory_only is not True:
            raise ValueError(
                "DefenseAuditVerdict is strictly advisory-only; advisory_only must be True"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "verdict": self.verdict.value,
            "summary": self.summary,
            "defect_class": self.defect_class.value if self.defect_class is not None else None,
            "rubric_variable_findings": list(self.rubric_variable_findings),
            "spec_vs_trace_discrepancies": list(self.spec_vs_trace_discrepancies),
            "inspection_anchors": list(self.inspection_anchors),
            "advisory_only": self.advisory_only,
            "can_override_to_proceed": self.can_override_to_proceed,
            "requires_human_triage": self.requires_human_triage,
            "physical_invariant_locked": self.physical_invariant_locked,
            "triage_route": self.triage_route,
            "rejection_reason": self.rejection_reason,
            "override_blocked_reason": self.override_blocked_reason,
        }


def is_lighter_tier_model(model: str | None) -> bool:
    """Return True if `model` matches the central hardened `LIGHT_HELPER_RE` (Dead End #55a)."""
    if not isinstance(model, str):
        return False
    stripped = model.strip()
    if not stripped:
        return False
    return bool(LIGHT_HELPER_RE.search(stripped))


def _normalize_family(family: str | RoleConfig | None) -> str:
    """Normalize a family label or `RoleConfig` to a lowercase family name or the `"unknown"` sentinel."""
    if family is None:
        return "unknown"
    if isinstance(family, RoleConfig):
        return _model_family(family)
    if isinstance(family, str):
        cleaned = family.strip().lower()
        return cleaned if cleaned else "unknown"
    return "unknown"


def build_defense_audit_prompt(
    *,
    node_id: str,
    lane_id: str,
    node_dir: Path | str,
    plan_path: Path | str | None,
    exec_tag: str,
    pre_audit: Mapping[str, object],
    tickets: Sequence[str] = (),
    skill_block: str = "",
    executor_family: str | None = None,
    critic_family: str | None = None,
    deterministic_physical_fail: bool = False,
    kill_reason: str | None = None,
) -> str:
    """Compose the unanchored cross-family T5-Reverse defense-attorney prompt for unexpected KILL/FAIL.

    Symmetric dual to `build_fresh_confirm_prompt`:
    - Unanchored: never reads prior `review.md`/`review.json`/`fix.json`/`recheck.*` or transcripts;
    - Cross-family & capability-parity: must run on a peer-tier critic from an independent family;
    - Advisory-only: routes anchored spec/rubric/harness/oracle defects to human/adjudicator triage
      and NEVER silently overrides a deterministic physical invariant failure into `PROCEED`.
    """
    pre_json = json.dumps(dict(pre_audit), indent=2, sort_keys=True)
    tickets_str = ", ".join(tickets) if tickets else "(none)"
    family_note = ""
    if executor_family or critic_family:
        family_note = (
            f" | Executor family: `{executor_family or 'unknown'}`"
            f" | Critic family: `{critic_family or 'unknown'}`"
        )
    kill_block = f"\n- Reported kill/fail reason: `{kill_reason}`" if kill_reason else ""
    physical_warning = (
        "\n> **PHYSICAL INVARIANT LOCK (`deterministic_physical_fail=true`):** "
        "This failure tripped a deterministic physical, memory-safety, parity, or `verify_cmd` check. "
        "Your audit is strictly **advisory-only**: even if you uncover a concrete spec or harness defect, "
        "the host will NEVER auto-override this outcome into `PROCEED`; a valid anchored `DEFECTIVE_SPEC` "
        "will route to mandatory human/adjudicator triage.\n"
        if deterministic_physical_fail
        else "\n> **ADVISORY-ONLY TRIAGE CONTRACT:** "
        "Your audit NEVER auto-flips a `KILL`/`FAIL` beacon into `PROCEED`. If you identify a concrete, "
        "anchored specification, rubric, harness, or oracle defect, emit `DEFECTIVE_SPEC` to route "
        "the item to human/adjudicator triage and spec repair.\n"
    )
    defect_lines = "\n".join(f"- `{k}`: {v}" for k, v in DEFECT_CLASS_DESCRIPTIONS.items())
    skill_section = f"{skill_block.strip()}\n\n" if skill_block.strip() else ""
    return (
        f"# Unanchored Defense-Attorney Critic (T5-Reverse) — {node_id} (Lane {lane_id})\n"
        f"Exec tag: `{exec_tag}` | Tickets: {tickets_str}{family_note}\n\n"
        f"{skill_section}"
        "You are a **brand-new single-pass, unanchored, cross-family defense-attorney critic** invoked "
        "on an unexpected `KILL`/`FAIL` outcome. Your job is NOT to rescue a broken candidate — your job "
        "is to test the hypothesis that the **specification, evaluation rubric, test harness, or oracle** "
        "was defective rather than the candidate.\n\n"
        "Do NOT read `review.md`, `review.json`, `fix.json`, `recheck.md`, `recheck.json`, provider logs, "
        "or executor reasoning transcripts. Inspect ONLY primary artifacts on disk (`verdict.json`, "
        "`receipt.json`, `prereg.json`, failing scripts/traces/items), the plan/spec, and the host "
        "`pre_audit.json` below from scratch.\n"
        f"{physical_warning}\n"
        "## Files to Inspect\n"
        f"- Plan / Spec: `{plan_path or '(none)'}`\n"
        f"- Node directory: `{node_dir}`{kill_block}\n"
        f"- Host deterministic pre-audit:\n```json\n{pre_json}\n```\n\n"
        "## Mandatory Defect-Audit Checklist\n"
        "Audit every primary failure trace against ALL SIX closed defect classes (3 Rubric-as-a-Variable "
        "axes + TDM spec-vs-trace discrepancy + harness/oracle defects):\n"
        f"{defect_lines}\n\n"
        "## Required Output\n"
        "1. Emit `UPHOLD_KILL` if the failure is genuine and the spec/rubric/harness is sound.\n"
        "2. Emit `DEFECTIVE_SPEC` ONLY when you cite concrete `inspection_anchors` (`path:line` or exact "
        "artifact field checks you verified) AND classify the root cause into ONE valid `defect_class`.\n"
        "3. Emit `INCONCLUSIVE` if on-disk evidence is insufficient to certify either conclusion (still "
        "cite concrete `inspection_anchors` naming the missing/ambiguous artifacts, with `defect_class: null`).\n"
        "Zero-anchor verdicts and non-enum defect classes are rejected fail-closed by the host parser.\n"
        "End with **EXACTLY ONE** fenced JSON block (no triple backticks inside JSON strings):\n"
        "```json\n"
        "{\n"
        f'  "node_id": "{node_id}",\n'
        '  "round": "defense_audit",\n'
        '  "verdict": "UPHOLD_KILL | DEFECTIVE_SPEC | INCONCLUSIVE",\n'
        '  "summary": "One concise sentence (<= 160 chars)",\n'
        '  "defect_class": "compounding | subjectivizing | context_removal | spec_trace_discrepancy | harness_bug | oracle_defect | null",\n'
        '  "rubric_variable_findings": [],\n'
        '  "spec_vs_trace_discrepancies": [],\n'
        '  "inspection_anchors": [],\n'
        '  "recommended_triage": "CLOSE_GENUINE_KILL | HUMAN_ADJUDICATOR_TRIAGE | SPEC_REPAIR_AND_RERUN"\n'
        "}\n"
        "```\n"
    )


def build_defense_audit_prompt_for_spec(
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    *,
    exec_tag: str,
    pre_audit: Mapping[str, object],
    skill_block: str | None = None,
    executor_family: str | None = None,
    critic_family: str | None = None,
    deterministic_physical_fail: bool = False,
    kill_reason: str | None = None,
) -> str:
    """Adapter matching `build_fresh_confirm_prompt(spec, lane, node, *, exec_tag, pre_audit)`."""
    run_dir = Path(spec.run_dir)
    node_dir = run_dir / str(node.id)
    if skill_block is None:
        from .prompts import build_skill_block

        eff_skill_block = build_skill_block(lane, run_dir, is_warm=False)
    else:
        eff_skill_block = skill_block
    eff_exec_fam = executor_family
    if eff_exec_fam is None and hasattr(spec, "effective_executor"):
        eff_exec_fam = _model_family(spec.effective_executor(lane))
    eff_crit_fam = critic_family
    if eff_crit_fam is None and hasattr(spec, "effective_reviewer"):
        eff_crit_fam = _model_family(spec.effective_reviewer(lane))
    return build_defense_audit_prompt(
        node_id=str(node.id),
        lane_id=str(lane.id),
        node_dir=node_dir,
        plan_path=getattr(spec, "plan_path", None),
        exec_tag=exec_tag,
        pre_audit=pre_audit,
        tickets=tuple(getattr(node, "tickets", ()) or ()),
        skill_block=eff_skill_block,
        executor_family=eff_exec_fam,
        critic_family=eff_crit_fam,
        deterministic_physical_fail=deterministic_physical_fail,
        kill_reason=kill_reason,
    )


def parse_defense_audit_verdict(
    node_id: str,
    defense_json_path: Path | None,
    final_text: str,
    provider_rc: int,
    *,
    require_anchors: bool = True,
    enforce_capability_parity: bool = True,
    critic_is_lighter_tier: bool | None = None,
    critic_model: str | None = None,
    executor_family: str | RoleConfig | None = None,
    critic_family: str | RoleConfig | None = None,
    enforce_family_disjoint: bool = True,
    strict_family_attestation: bool = False,
    deterministic_physical_fail: bool = False,
) -> DefenseAuditVerdict:
    """Parse and enforce fail-closed T5-Reverse defense-attorney verdict invariants.

    Guards:
      1. Capability parity (Dead End #55a): when `enforce_capability_parity=True`, rejects lighter-tier
         critics (via `critic_is_lighter_tier=True` or central `LIGHT_HELPER_RE`) AND requires a
         non-empty `critic_model` or explicit `critic_is_lighter_tier=False` attestation.
      2. Cross-family disjointness: rejects same-family critics when `enforce_family_disjoint=True`
         and both families are known (not `"unknown"`) and equal. Matches `models.py` `"unknown"`
         sentinel semantics; when `strict_family_attestation=True`, unknown/missing families fail
         closed with `UNVERIFIED_FAMILY_DISJOINTNESS`.
      3. Closed schema, strict types & anchor verification: rejects `bool` `provider_rc`, non-string
         findings/anchors, zero-anchor verdicts (`DEFECTIVE_SPEC`, and `UPHOLD_KILL`/`INCONCLUSIVE`
         when `require_anchors=True`), missing/invalid `defect_class` on `DEFECTIVE_SPEC`, and
         non-null `defect_class` on `UPHOLD_KILL` or `INCONCLUSIVE`.
      4. Advisory-only non-override: `can_override_to_proceed` is ALWAYS `False` (enforced by
         `DefenseAuditVerdict.__post_init__`), and `deterministic_physical_fail=True` locks triage to
         mandatory human/adjudicator review.
    """
    phys_lock = bool(deterministic_physical_fail)
    override_block = "DETERMINISTIC_PHYSICAL_INVARIANT_FAIL" if phys_lock else "ADVISORY_ONLY_CONTRACT"

    # Guard 1: Capability-parity enforcement (blocks Dead End #55(a) weak-critic veto/noise)
    if enforce_capability_parity:
        role_model = (
            critic_family.model.strip()
            if isinstance(critic_family, RoleConfig) and isinstance(critic_family.model, str)
            else ""
        )
        raw_critic_model = critic_model.strip() if isinstance(critic_model, str) else ""
        models_to_check = [m for m in (raw_critic_model, role_model) if m]
        has_model = bool(models_to_check)
        lighter_models = [m for m in models_to_check if is_lighter_tier_model(m)]
        lighter_detected = (critic_is_lighter_tier is True) or bool(lighter_models)
        if lighter_detected:
            flagged = lighter_models[0] if lighter_models else (models_to_check[0] if models_to_check else "")
            model_desc = f" ({flagged!r})" if flagged else ""
            return DefenseAuditVerdict(
                node_id=node_id,
                verdict=DefenseTag.ERROR,
                summary=(
                    f"Capability-parity violation: weaker/lighter-tier critic{model_desc} rejected for "
                    "T5-Reverse defense audit (Dead End #55a)"
                )[:240],
                advisory_only=True,
                can_override_to_proceed=False,
                requires_human_triage=False,
                physical_invariant_locked=phys_lock,
                triage_route="REJECTED_WEAKER_TIER_CRITIC",
                rejection_reason="CAPABILITY_PARITY_VIOLATION",
                override_blocked_reason=override_block,
                raw=None,
            )
        if not has_model and critic_is_lighter_tier is not False:
            return DefenseAuditVerdict(
                node_id=node_id,
                verdict=DefenseTag.ERROR,
                summary=(
                    "Unverified capability parity: enforce_capability_parity=True requires a non-empty "
                    "critic_model or explicit critic_is_lighter_tier=False attestation"
                )[:240],
                advisory_only=True,
                can_override_to_proceed=False,
                requires_human_triage=False,
                physical_invariant_locked=phys_lock,
                triage_route="REJECTED_UNVERIFIED_PARITY",
                rejection_reason="UNVERIFIED_CAPABILITY_PARITY",
                override_blocked_reason=override_block,
                raw=None,
            )

    # Guard 2: Cross-family disjointness matching `models.py` `"unknown"` sentinel
    exec_fam = _normalize_family(executor_family)
    crit_fam = _normalize_family(critic_family)
    if enforce_family_disjoint:
        if exec_fam != "unknown" and crit_fam != "unknown":
            if exec_fam == crit_fam:
                return DefenseAuditVerdict(
                    node_id=node_id,
                    verdict=DefenseTag.ERROR,
                    summary=(
                        f"Same-family critic rejected: executor_family={exec_fam!r} == critic_family={crit_fam!r} "
                        "(T5-Reverse requires a cross-family critic)"
                    )[:240],
                    advisory_only=True,
                    can_override_to_proceed=False,
                    requires_human_triage=False,
                    physical_invariant_locked=phys_lock,
                    triage_route="REJECTED_SAME_FAMILY_CRITIC",
                    rejection_reason="SAME_FAMILY_CRITIC_VIOLATION",
                    override_blocked_reason=override_block,
                    raw=None,
                )
        elif strict_family_attestation:
            return DefenseAuditVerdict(
                node_id=node_id,
                verdict=DefenseTag.ERROR,
                summary=(
                    f"Unverified family disjointness: executor_family={exec_fam!r}, critic_family={crit_fam!r} "
                    "(strict_family_attestation=True requires known disjoint families)"
                )[:240],
                advisory_only=True,
                can_override_to_proceed=False,
                requires_human_triage=False,
                physical_invariant_locked=phys_lock,
                triage_route="REJECTED_UNVERIFIED_FAMILY_DISJOINTNESS",
                rejection_reason="UNVERIFIED_FAMILY_DISJOINTNESS",
                override_blocked_reason=override_block,
                raw=None,
            )

    # Guard 3: Provider return code (reject bool-as-int!) and base JSON schema validation
    from .audit import extract_json_object

    rc_bad = isinstance(provider_rc, bool) or not isinstance(provider_rc, int) or provider_rc != 0
    data = extract_json_object(defense_json_path, final_text)
    raw_v = data.get("verdict")
    list_keys = (
        "rubric_variable_findings",
        "spec_vs_trace_discrepancies",
        "inspection_anchors",
    )
    if (
        rc_bad
        or data.get("node_id") != node_id
        or raw_v not in ("UPHOLD_KILL", "DEFECTIVE_SPEC", "INCONCLUSIVE")
        or any(not isinstance(data.get(k, []), list) for k in list_keys)
    ):
        return DefenseAuditVerdict(
            node_id=node_id,
            verdict=DefenseTag.ERROR,
            summary=f"Failed or invalid defense audit for {node_id} (rc={provider_rc!r})"[:240],
            advisory_only=True,
            can_override_to_proceed=False,
            requires_human_triage=False,
            physical_invariant_locked=phys_lock,
            triage_route="REJECTED_INVALID_SCHEMA",
            rejection_reason="PROVIDER_OR_SCHEMA_ERROR",
            override_blocked_reason=override_block,
            raw=data or None,
        )

    # Strict element type checking on inspection_anchors and finding lists
    raw_anchors = data.get("inspection_anchors", ())
    if any(not isinstance(x, str) for x in raw_anchors):
        return DefenseAuditVerdict(
            node_id=node_id,
            verdict=DefenseTag.ERROR,
            summary="Invalid inspection_anchors: every anchor must be a string",
            advisory_only=True,
            can_override_to_proceed=False,
            requires_human_triage=False,
            physical_invariant_locked=phys_lock,
            triage_route="REJECTED_INVALID_ANCHORS",
            rejection_reason="INVALID_INSPECTION_ANCHORS",
            override_blocked_reason=override_block,
            raw=data,
        )
    raw_rubric = data.get("rubric_variable_findings", ())
    raw_trace = data.get("spec_vs_trace_discrepancies", ())
    if any(not isinstance(x, str) for x in raw_rubric) or any(not isinstance(x, str) for x in raw_trace):
        return DefenseAuditVerdict(
            node_id=node_id,
            verdict=DefenseTag.ERROR,
            summary="Invalid findings: every rubric_variable_findings and spec_vs_trace_discrepancies item must be a string",
            advisory_only=True,
            can_override_to_proceed=False,
            requires_human_triage=False,
            physical_invariant_locked=phys_lock,
            triage_route="REJECTED_INVALID_FINDINGS",
            rejection_reason="INVALID_FINDING_TYPES",
            override_blocked_reason=override_block,
            raw=data,
        )

    anchors = tuple(x.strip() for x in raw_anchors if x.strip())
    rubric_findings = tuple(x.strip() for x in raw_rubric if x.strip())
    spec_trace = tuple(x.strip() for x in raw_trace if x.strip())
    tag = DefenseTag(raw_v)

    # Guard 4: Non-empty inspection_anchors enforcement (always mandatory for DEFECTIVE_SPEC;
    # also mandatory for UPHOLD_KILL and INCONCLUSIVE when require_anchors=True)
    if tag == DefenseTag.DEFECTIVE_SPEC and not anchors:
        return DefenseAuditVerdict(
            node_id=node_id,
            verdict=DefenseTag.ERROR,
            summary="Zero-anchor DEFECTIVE_SPEC rejected: concrete inspection_anchors are required",
            advisory_only=True,
            can_override_to_proceed=False,
            requires_human_triage=False,
            physical_invariant_locked=phys_lock,
            triage_route="REJECTED_ZERO_ANCHOR",
            rejection_reason="MISSING_INSPECTION_ANCHORS",
            override_blocked_reason=override_block,
            raw=data,
        )
    if require_anchors and tag in {DefenseTag.UPHOLD_KILL, DefenseTag.INCONCLUSIVE} and not anchors:
        return DefenseAuditVerdict(
            node_id=node_id,
            verdict=DefenseTag.ERROR,
            summary=f"Zero-anchor {tag.value} rejected: require_anchors=True demands concrete inspection_anchors",
            advisory_only=True,
            can_override_to_proceed=False,
            requires_human_triage=False,
            physical_invariant_locked=phys_lock,
            triage_route="REJECTED_ZERO_ANCHOR",
            rejection_reason="MISSING_INSPECTION_ANCHORS",
            override_blocked_reason=override_block,
            raw=data,
        )

    # Guard 5: Closed-enum defect_class validation
    raw_dc = data.get("defect_class")
    parsed_dc: DefectClass | None = None
    if raw_dc is not None:
        if not isinstance(raw_dc, str) or raw_dc.strip().lower() not in VALID_DEFECT_CLASSES:
            return DefenseAuditVerdict(
                node_id=node_id,
                verdict=DefenseTag.ERROR,
                summary=(
                    f"Invalid defect_class {raw_dc!r}; expected one of "
                    f"{sorted(VALID_DEFECT_CLASSES)}"
                )[:240],
                advisory_only=True,
                can_override_to_proceed=False,
                requires_human_triage=False,
                physical_invariant_locked=phys_lock,
                triage_route="REJECTED_INVALID_DEFECT_CLASS",
                rejection_reason="INVALID_DEFECT_CLASS",
                override_blocked_reason=override_block,
                raw=data,
            )
        parsed_dc = DefectClass(raw_dc.strip().lower())

    if tag == DefenseTag.DEFECTIVE_SPEC and parsed_dc is None:
        return DefenseAuditVerdict(
            node_id=node_id,
            verdict=DefenseTag.ERROR,
            summary="DEFECTIVE_SPEC rejected: a valid Rubric-as-a-Variable / TDM / harness defect_class is required",
            advisory_only=True,
            can_override_to_proceed=False,
            requires_human_triage=False,
            physical_invariant_locked=phys_lock,
            triage_route="REJECTED_INVALID_DEFECT_CLASS",
            rejection_reason="INVALID_DEFECT_CLASS",
            override_blocked_reason=override_block,
            raw=data,
        )

    if tag in {DefenseTag.UPHOLD_KILL, DefenseTag.INCONCLUSIVE} and parsed_dc is not None:
        return DefenseAuditVerdict(
            node_id=node_id,
            verdict=DefenseTag.ERROR,
            summary=f"Contradictory verdict: {tag.value} cannot also claim defect_class={parsed_dc.value!r}",
            advisory_only=True,
            can_override_to_proceed=False,
            requires_human_triage=False,
            physical_invariant_locked=phys_lock,
            triage_route="REJECTED_CONTRADICTORY_VERDICT",
            rejection_reason="CONTRADICTORY_VERDICT",
            override_blocked_reason=override_block,
            raw=data,
        )

    # Guard 6: Strictly advisory-only triage routing (NEVER overrides deterministic physical FAIL to PROCEED)
    if tag == DefenseTag.DEFECTIVE_SPEC:
        requires_triage = True
        triage_route = (
            "HUMAN_ADJUDICATOR_TRIAGE_PHYSICAL_LOCK"
            if phys_lock
            else "SPEC_DEFECT_TRIAGE"
        )
    elif tag == DefenseTag.INCONCLUSIVE:
        requires_triage = True
        triage_route = (
            "HUMAN_ADJUDICATOR_TRIAGE_PHYSICAL_LOCK"
            if phys_lock
            else "HUMAN_ADJUDICATOR_TRIAGE"
        )
    else:
        requires_triage = False
        triage_route = "UPHOLD_GENUINE_KILL"

    raw_summary = data.get("summary")
    clean_summary = raw_summary.strip() if isinstance(raw_summary, str) else ""
    summary = (clean_summary or f"defense audit {tag.value}")[:240]
    return DefenseAuditVerdict(
        node_id=node_id,
        verdict=tag,
        summary=summary,
        defect_class=parsed_dc,
        rubric_variable_findings=rubric_findings,
        spec_vs_trace_discrepancies=spec_trace,
        inspection_anchors=anchors,
        advisory_only=True,
        can_override_to_proceed=False,
        requires_human_triage=requires_triage,
        physical_invariant_locked=phys_lock,
        triage_route=triage_route,
        rejection_reason=None,
        override_blocked_reason=override_block,
        raw=data,
    )


# ------------------------------------------------------------------ Physical invariant fail detector


def _is_bad_verify_rc(rc: Any) -> bool:
    """Guard `verify_cmd_rc` strictly against `bool` (`False == 0` in Python) and non-zero ints."""
    if rc is None:
        return False
    if isinstance(rc, bool):
        return True
    if not isinstance(rc, int):
        return True
    return rc != 0


def is_deterministic_physical_fail(
    pre_audit: Any,
    exec_payload: Mapping[str, Any] | None = None,
) -> bool:
    """Return True when deterministic host checks or physical/hard invariants tripped on this failure."""
    if isinstance(pre_audit, Mapping):
        if (
            pre_audit.get("passed") is False
            or _is_bad_verify_rc(pre_audit.get("verify_cmd_rc"))
            or bool(pre_audit.get("unexpected_git_changes"))
            or bool(pre_audit.get("python_syntax_errors"))
            or bool(pre_audit.get("missing_artifacts"))
        ):
            return True
    elif pre_audit is not None:
        from .audit import PreAuditResult

        if isinstance(pre_audit, PreAuditResult):
            if (
                not pre_audit.passed
                or _is_bad_verify_rc(pre_audit.verify_cmd_rc)
                or bool(pre_audit.unexpected_git_changes)
                or bool(pre_audit.python_syntax_errors)
                or bool(pre_audit.missing_artifacts)
            ):
                return True

    if isinstance(exec_payload, Mapping):
        if (
            exec_payload.get("hard_invariants_ok") is False
            or exec_payload.get("negative_controls_passed") is False
            or exec_payload.get("pre_audit_passed") is False
            or exec_payload.get("deterministic_physical_fail") is True
        ):
            return True
    return False


# ------------------------------------------------------------------ Calibration, E-Process, Witness & Blind Sanitizer

# Canonical operating point: P(D | FAIL) = 0.05, recall = 0.90 -> alpha* = 9/190 = 0.047368421...
DEFAULT_PPV_50_CLIFF: float = (0.05 * 0.90) / (1.0 - 0.05)

# Compact 5-point composite-valid Early-KILL mixture supported strictly on (alpha*, 1].
DEFAULT_EARLY_KILL_GRID: tuple[float, ...] = (0.08, 0.12, 0.18, 0.28, 0.45)
DEFAULT_EARLY_KILL_WEIGHTS: tuple[float, ...] = (0.20, 0.25, 0.25, 0.20, 0.10)

# Ratio-anchored cliff multipliers for rescaling downward when alpha_star < DEFAULT_PPV_50_CLIFF
# (approximately DEFAULT_EARLY_KILL_GRID / DEFAULT_PPV_50_CLIFF: 1.69x, 2.53x, 3.80x, 5.91x, 9.50x).
_SMALL_ALPHA_CLIFF_MULTIPLIERS: tuple[float, ...] = (1.69, 2.53, 3.80, 5.91, 9.50)

# Relative grid positions above DEFAULT_PPV_50_CLIFF used when rescaling upward for
# custom alpha_star > DEFAULT_PPV_50_CLIFF.
_DEFAULT_REL_POSITIONS: tuple[float, ...] = tuple(
    (theta - DEFAULT_PPV_50_CLIFF) / (1.0 - DEFAULT_PPV_50_CLIFF)
    for theta in DEFAULT_EARLY_KILL_GRID
)

# Canonical exact Clopper-Pearson bound identifier required by the retirement gate.
EXACT_CLOPPER_PEARSON_METHOD: str = "exact_clopper_pearson_one_sided"

# Split camelCase tokens (`negCtrl01` -> `neg_Ctrl01`, `isNegativeControl` -> `is_Negative_Control`).
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z])([A-Z])")

# Unified control-leak pattern applied AFTER NFKC + zero-width stripping + camelCase splitting.
# Matches singular/plural forms, digit suffixes (`neg_ctrl01`, `control_id2`), and repeated dot/space/
# slash/hyphen/underscore separators (`neg__ctrl`, `negative  control`, `is_neg_control`,
# `control.label`, `fixtures/negative.control/case_1`), while exempting the legitimate `verdict.json`
# schema field `negative_controls_passed`.
_SEP = r"[\s._/-]*"
_CONTROL_TOKEN_CORE = (
    rf"negative{_SEP}controls?(?!{_SEP}passed(?![a-z]))"
    rf"|neg{_SEP}(?:controls?|ctrls?)(?!{_SEP}passed(?![a-z]))"
    rf"|is{_SEP}neg{_SEP}(?:controls?|ctrls?)"
    rf"|control{_SEP}(?:labels?|tags?|flags?|ids?|items?|sets?|groups?|kinds?|types?|status(?:es)?|canar(?:y|ies))"
    rf"|is{_SEP}(?:negative{_SEP})?controls?"
    rf"|calibration{_SEP}(?:controls?|labels?|tags?|flags?|items?|sets?|canar(?:y|ies))"
    rf"|blind{_SEP}controls?"
    rf"|known{_SEP}valid(?:{_SEP}(?:hard|benchmarks?|items?|controls?))?"
    rf"|expected{_SEP}(?:defense{_SEP})?verdicts?"
    rf"|false{_SEP}exoneration{_SEP}(?:controls?|canar(?:y|ies)|probes?)"
)

_CONTROL_KEY_RE = re.compile(
    rf"(?<![a-z])(?:{_CONTROL_TOKEN_CORE})(?![a-z])",
    re.IGNORECASE,
)

_CONTROL_TEXT_RE = re.compile(
    rf"(?<![a-z])(?:{_CONTROL_TOKEN_CORE})(?![a-z])",
    re.IGNORECASE,
)

# Exact host-emitted node_id mismatch prefix from `audit.parse_exec_verdict` that must not
# false-positive as an `expected_verdict` control-label leak while preserving leak detection
# on the node_id itself and any surrounding text.
_HOST_VERDICT_MISMATCH_PREFIX_RE = re.compile(
    r"\[HOST FAIL-CLOSED\] expected verdict for (?=[A-Za-z0-9][A-Za-z0-9._-]{0,127}(?:\s|$|[,;.)`\"'\]}]))"
)


def _rewrite_benign_host_phrases(norm: str) -> str:
    return _HOST_VERDICT_MISMATCH_PREFIX_RE.sub(
        "[HOST FAIL-CLOSED] verdict node_id mismatch for ", norm
    )

# Quorum-only keys that MUST NEVER bypass the mandatory deterministic witness gate (Dead End #55b).
_QUORUM_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "quorum",
        "quorum_agreed",
        "quorum_approved",
        "quorum_votes",
        "quorum_bypass",
        "prosecutor_agreed",
        "prosecutor_defense_consensus",
        "multi_judge_consensus",
        "judge_votes",
        "n_judges",
        "consensus_votes",
    }
)


class ControlLeakageError(ValueError):
    """Raised fail-closed when blind negative-control labels leak into a T5-Reverse prompt or artifact."""


# ------------------------------------------------------------------ Strict validation & normalization helpers


def _validate_strict_int(value: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool), got {type(value).__name__}: {value!r}")
    if min_val is not None and value < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {value}")
    if max_val is not None and value > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {value}")
    return value


def _validate_prob(
    value: Any,
    name: str,
    *,
    allow_zero: bool = True,
    allow_one: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float (not bool), got {type(value).__name__}: {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    lo_ok = val >= 0.0 if allow_zero else val > 0.0
    hi_ok = val <= 1.0 if allow_one else val < 1.0
    if not (lo_ok and hi_ok):
        lo_br = "[" if allow_zero else "("
        hi_br = "]" if allow_one else ")"
        raise ValueError(f"{name} must lie in {lo_br}0, 1{hi_br}, got {val!r}")
    return val


def _normalize_for_leak_scan(text: str) -> str:
    """Normalize text with Unicode NFKC, strip format/zero-width chars, and split camelCase."""
    nfkc = unicodedata.normalize("NFKC", text)
    stripped = "".join(ch for ch in nfkc if unicodedata.category(ch) != "Cf")
    return _CAMEL_BOUNDARY_RE.sub(r"\1_\2", stripped)


def _json_finite_or_none(value: float | None) -> float | None:
    """Return finite float or `None` so JSON serialization always obeys strict RFC 8259 (`allow_nan=False`)."""
    if value is None:
        return None
    return value if math.isfinite(value) else None


def _logsumexp(values: Sequence[float]) -> float:
    """Numerically stable pure-stdlib log-sum-exp handling -inf gracefully."""
    if not values:
        return -math.inf
    max_v = max(values)
    if math.isinf(max_v):
        return max_v
    return max_v + math.log(math.fsum(math.exp(v - max_v) for v in values))


# ------------------------------------------------------------------ Exact Binomial CDF & Clopper-Pearson


def _log_binom_cdf_precomp(x: int, k: int, p: float, log_comb: Sequence[float]) -> float:
    """Exact log P(Binomial(k, p) <= x) for 0 <= x < k and 0 < p < 1 using log-sum-exp."""
    log_p = math.log(p)
    log_q = math.log1p(-p)
    terms = [log_comb[i] + i * log_p + (k - i) * log_q for i in range(x + 1)]
    return _logsumexp(terms)


def binom_cdf(x: int, k: int, p: float) -> float:
    """Exact lower-tail binomial CDF P(Binomial(k, p) <= x) via pure-stdlib `math.lgamma` log-sum-exp."""
    x_i = _validate_strict_int(x, "x", min_val=0)
    k_i = _validate_strict_int(k, "k", min_val=1)
    if x_i > k_i:
        raise ValueError(f"x ({x_i}) cannot exceed k ({k_i})")
    p_f = _validate_prob(p, "p", allow_zero=True, allow_one=True)
    if x_i == k_i or p_f == 0.0:
        return 1.0
    if p_f == 1.0:
        return 0.0
    lg_k1 = math.lgamma(k_i + 1)
    log_comb = [lg_k1 - math.lgamma(i + 1) - math.lgamma(k_i - i + 1) for i in range(x_i + 1)]
    log_val = _log_binom_cdf_precomp(x_i, k_i, p_f, log_comb)
    return min(1.0, math.exp(log_val)) if log_val < 0.0 else 1.0


def clopper_pearson_upper(x: int, k: int, *, delta: float = 0.05) -> float:
    """Exact one-sided `(1 - delta)` Clopper-Pearson upper confidence bound for Binomial(k, p).

    Computes the unique `p_ub in (0, 1]` satisfying `P(Binomial(k, p_ub) <= x) == delta` using
    pure-stdlib `math.lgamma` log-sum-exp binomial CDF bisection (128-iteration cap; returns `1.0`
    when `x == k`, and exact closed-form `-expm1(ln(delta) / k) == 1 - delta**(1/k)` when `x == 0`).

    NEVER uses Wilson approximation (one-sided 95% Wilson bounds are strictly anti-conservative
    with 90.9%-93.3% exact coverage and falsely clear the 4.737% PPV cliff at `0/55`).
    """
    x_i = _validate_strict_int(x, "x", min_val=0)
    k_i = _validate_strict_int(k, "k", min_val=1)
    if x_i > k_i:
        raise ValueError(f"x ({x_i}) cannot exceed k ({k_i})")
    d_f = _validate_prob(delta, "delta", allow_zero=False, allow_one=False)

    if x_i == k_i:
        return 1.0
    if x_i == 0:
        # Exact closed form: (1 - p)^k = delta => p = 1 - delta^(1/k) = -expm1(ln(delta) / k)
        return -math.expm1(math.log(d_f) / k_i)

    log_delta = math.log(d_f)
    lg_k1 = math.lgamma(k_i + 1)
    log_comb = [lg_k1 - math.lgamma(i + 1) - math.lgamma(k_i - i + 1) for i in range(x_i + 1)]

    lo = 0.0
    hi = 1.0
    # 128 bisection iterations converge cleanly to float64 ULP even for very small p_ub.
    for _ in range(128):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if _log_binom_cdf_precomp(x_i, k_i, mid, log_comb) > log_delta:
            lo = mid
        else:
            hi = mid
    # Return conservative upper endpoint of the ULP bracket so F(x; k, p_ub) <= delta always holds.
    return hi


def _min_controls_at_zero(cliff: float, delta: float) -> int:
    """Exact minimum `k` so `clopper_pearson_upper(0, k, delta=delta) <= cliff`."""
    if cliff >= 1.0:
        return 0
    k = max(1, math.ceil(math.log(delta) / math.log1p(-cliff)))
    # Guard floating-point boundary rounding so result is exact with clopper_pearson_upper(0, k).
    while k > 1 and clopper_pearson_upper(0, k - 1, delta=delta) <= cliff:
        k -= 1
    while clopper_pearson_upper(0, k, delta=delta) > cliff:
        k += 1
    return k


# ------------------------------------------------------------------ Bayes PPV & Calibration


@dataclass(frozen=True, slots=True)
class BayesPpvSummary:
    """Bayes PPV & independent-reaudit survival analysis for T5-Reverse defense auditing."""

    alpha_def: float
    defect_prevalence_given_fail: float
    recall: float
    rounds: int
    delta: float
    ppv: float
    ppv_50_cliff: float
    clears_50_ppv_cliff: bool
    independent_reaudit_survival: float
    min_controls_required_at_zero: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha_def": self.alpha_def,
            "defect_prevalence_given_fail": self.defect_prevalence_given_fail,
            "recall": self.recall,
            "rounds": self.rounds,
            "delta": self.delta,
            "ppv": self.ppv,
            "ppv_50_cliff": self.ppv_50_cliff,
            "clears_50_ppv_cliff": self.clears_50_ppv_cliff,
            "independent_reaudit_survival": self.independent_reaudit_survival,
            "min_controls_required_at_zero": self.min_controls_required_at_zero,
        }


def defense_audit_bayes_ppv(
    alpha_def: float,
    *,
    defect_prevalence_given_fail: float = 0.05,
    recall: float = 0.90,
    rounds: int = 1,
    delta: float = 0.05,
) -> BayesPpvSummary:
    """Compute conditional Bayes PPV, 50% PPV cliff, and independent-reaudit survival for T5-Reverse.

    Because T5-Reverse runs ONLY on `KILL`/`FAIL` outcomes, the governing prior is the conditional
    defect prevalence `p = P(D | FAIL)` (NOT unconditional `P(D)`), paired with sensitivity
    `r = recall = 1 - beta_def`:

        PPV = (p * r) / (p * r + (1 - p) * alpha_def)
        ppv_50_cliff = (p * r) / (1 - p)   (exact alpha* where PPV == 0.50)

    `independent_reaudit_survival = (1 - alpha_def) ** rounds` is exact for `rounds` independent
    homogeneous re-audits of an unsolved item (`q_t = 1`) and acts as a conservative lower bound
    under positive cross-round correlation or `q_t < 1`.
    """
    a_f = _validate_prob(alpha_def, "alpha_def", allow_zero=True, allow_one=True)
    p_f = _validate_prob(
        defect_prevalence_given_fail,
        "defect_prevalence_given_fail",
        allow_zero=False,
        allow_one=False,
    )
    r_f = _validate_prob(recall, "recall", allow_zero=False, allow_one=True)
    rounds_i = _validate_strict_int(rounds, "rounds", min_val=1)
    d_f = _validate_prob(delta, "delta", allow_zero=False, allow_one=False)

    num = p_f * r_f
    denom = num + (1.0 - p_f) * a_f
    ppv = num / denom
    cliff = num / (1.0 - p_f)
    survival = (1.0 - a_f) ** rounds_i
    min_k0 = _min_controls_at_zero(cliff, d_f)
    return BayesPpvSummary(
        alpha_def=a_f,
        defect_prevalence_given_fail=p_f,
        recall=r_f,
        rounds=rounds_i,
        delta=d_f,
        ppv=ppv,
        ppv_50_cliff=cliff,
        clears_50_ppv_cliff=(a_f <= cliff),
        independent_reaudit_survival=survival,
        min_controls_required_at_zero=min_k0,
    )


def correlated_quorum_false_exoneration(alpha_def: float, rho: float) -> float:
    """Exact 2-judge correlated-quorum false-exoneration rate `alpha^2 + rho * alpha * (1 - alpha)`.

    Documents Dead End #55b: two correlated LLM judges with `alpha_def=0.10` and `rho=0.50`
    produce `alpha_quorum = 0.055` (`5.50%`, yielding `PPV=46.27% < 50%` at `p=0.05, r=0.90`),
    NOT independent `alpha^2 = 1.0%`. Therefore quorum NEVER bypasses the mandatory deterministic
    witness gate.
    """
    a_f = _validate_prob(alpha_def, "alpha_def", allow_zero=True, allow_one=True)
    rho_f = _validate_prob(rho, "rho", allow_zero=True, allow_one=True)
    return (a_f * a_f) + rho_f * a_f * (1.0 - a_f)


@dataclass(frozen=True, slots=True)
class NegativeControlCalibration:
    """Exact Clopper-Pearson negative-control calibration receipt for T5-Reverse retirement gating."""

    false_exonerations: int
    total_controls: int
    delta: float
    defect_prevalence_given_fail: float
    recall: float
    rounds: int
    empirical_alpha_def: float | None
    alpha_def_ub: float
    ppv_at_ub: float
    ppv_50_cliff: float
    independent_reaudit_survival_at_ub: float
    min_controls_required_at_zero: int
    calibration_feasible: bool
    low_ppv_warning: bool
    retirement_calibrated: bool
    early_killed: bool = False
    e_value: float | None = None
    log_e_value: float | None = None
    e_value_overflowed: bool = False
    bound_method: str = EXACT_CLOPPER_PEARSON_METHOD
    warning_reason: str | None = None
    n_clusters: int | None = None
    clustered_controls_unstratified: bool = False

    def __post_init__(self) -> None:
        _validate_strict_int(self.false_exonerations, "false_exonerations", min_val=0)
        _validate_strict_int(self.total_controls, "total_controls", min_val=0)
        if self.false_exonerations > self.total_controls:
            raise ValueError(
                f"false_exonerations ({self.false_exonerations}) cannot exceed total_controls ({self.total_controls})"
            )
        _validate_prob(self.delta, "delta", allow_zero=False, allow_one=False)
        _validate_prob(
            self.defect_prevalence_given_fail,
            "defect_prevalence_given_fail",
            allow_zero=False,
            allow_one=False,
        )
        _validate_prob(self.recall, "recall", allow_zero=False, allow_one=True)
        _validate_strict_int(self.rounds, "rounds", min_val=1)
        _validate_strict_int(self.min_controls_required_at_zero, "min_controls_required_at_zero", min_val=0)
        _validate_prob(self.alpha_def_ub, "alpha_def_ub", allow_zero=True, allow_one=True)
        if self.n_clusters is not None:
            _validate_strict_int(self.n_clusters, "n_clusters", min_val=0)
            if self.n_clusters > self.total_controls:
                raise ValueError(
                    f"n_clusters ({self.n_clusters}) cannot exceed total_controls ({self.total_controls})"
                )
        if (
            isinstance(self.ppv_50_cliff, bool)
            or not isinstance(self.ppv_50_cliff, (int, float))
            or not math.isfinite(self.ppv_50_cliff)
            or self.ppv_50_cliff <= 0.0
        ):
            raise ValueError(f"ppv_50_cliff must be a finite positive float, got {self.ppv_50_cliff!r}")
        for bfield in (
            "calibration_feasible",
            "low_ppv_warning",
            "retirement_calibrated",
            "early_killed",
            "e_value_overflowed",
            "clustered_controls_unstratified",
        ):
            if not isinstance(getattr(self, bfield), bool):
                raise ValueError(f"NegativeControlCalibration.{bfield} must be a bool")

        # Coherence invariant: retirement_calibrated=True MUST satisfy all exact Clopper-Pearson requirements
        # (including exact bound, prior cliff, cluster count, and min_controls_required_at_zero verification so
        # hand-constructed Wilson numbers or forged cliffs/minimums cannot spoof exact Clopper-Pearson calibration).
        if self.retirement_calibrated:
            if self.bound_method != EXACT_CLOPPER_PEARSON_METHOD:
                raise ValueError(
                    f"retirement_calibrated=True requires bound_method={EXACT_CLOPPER_PEARSON_METHOD!r}, "
                    f"got {self.bound_method!r}"
                )
            true_cliff = (self.defect_prevalence_given_fail * self.recall) / (
                1.0 - self.defect_prevalence_given_fail
            )
            true_min_k0 = _min_controls_at_zero(true_cliff, self.delta)
            if self.ppv_50_cliff > true_cliff + 1e-12:
                raise ValueError(
                    f"retirement_calibrated=True requires ppv_50_cliff ({self.ppv_50_cliff}) "
                    f"<= exact prior cliff ({true_cliff}) for "
                    f"(p={self.defect_prevalence_given_fail}, recall={self.recall})"
                )
            if self.min_controls_required_at_zero < true_min_k0:
                raise ValueError(
                    f"retirement_calibrated=True requires min_controls_required_at_zero "
                    f"({self.min_controls_required_at_zero}) >= exact minimum ({true_min_k0}) for "
                    f"cliff={true_cliff}, delta={self.delta}"
                )
            if self.total_controls <= 0 or self.total_controls < self.min_controls_required_at_zero:
                raise ValueError(
                    f"retirement_calibrated=True requires total_controls ({self.total_controls}) > 0 and "
                    f">= min_controls_required_at_zero ({self.min_controls_required_at_zero})"
                )
            if self.n_clusters is not None and (
                self.n_clusters <= 0 or self.n_clusters < self.min_controls_required_at_zero
            ):
                raise ValueError(
                    f"retirement_calibrated=True requires n_clusters ({self.n_clusters}) > 0 and "
                    f">= min_controls_required_at_zero ({self.min_controls_required_at_zero})"
                )
            exact_ub = clopper_pearson_upper(self.false_exonerations, self.total_controls, delta=self.delta)
            if self.alpha_def_ub + 1e-12 < exact_ub:
                raise ValueError(
                    f"retirement_calibrated=True requires alpha_def_ub ({self.alpha_def_ub}) "
                    f">= exact Clopper-Pearson upper bound ({exact_ub}) for "
                    f"{self.false_exonerations}/{self.total_controls} at delta={self.delta}"
                )
            if self.alpha_def_ub > self.ppv_50_cliff:
                raise ValueError(
                    f"retirement_calibrated=True requires alpha_def_ub ({self.alpha_def_ub}) "
                    f"<= ppv_50_cliff ({self.ppv_50_cliff})"
                )
            if (
                self.low_ppv_warning
                or self.early_killed
                or not self.calibration_feasible
                or self.clustered_controls_unstratified
            ):
                raise ValueError(
                    "retirement_calibrated=True is incoherent with low_ppv_warning=True, "
                    "early_killed=True, clustered_controls_unstratified=True, or calibration_feasible=False"
                )

    def to_dict(self) -> dict[str, Any]:
        e_fin = _json_finite_or_none(self.e_value)
        log_e_fin = _json_finite_or_none(self.log_e_value)
        overflowed = bool(self.e_value_overflowed or (self.e_value is not None and math.isinf(self.e_value)))
        out = {
            "false_exonerations": self.false_exonerations,
            "total_controls": self.total_controls,
            "delta": self.delta,
            "defect_prevalence_given_fail": self.defect_prevalence_given_fail,
            "recall": self.recall,
            "rounds": self.rounds,
            "empirical_alpha_def": self.empirical_alpha_def,
            "alpha_def_ub": self.alpha_def_ub,
            "ppv_at_ub": self.ppv_at_ub,
            "ppv_50_cliff": self.ppv_50_cliff,
            "independent_reaudit_survival_at_ub": self.independent_reaudit_survival_at_ub,
            "min_controls_required_at_zero": self.min_controls_required_at_zero,
            "calibration_feasible": self.calibration_feasible,
            "low_ppv_warning": self.low_ppv_warning,
            "retirement_calibrated": self.retirement_calibrated,
            "early_killed": self.early_killed,
            "e_value": e_fin,
            "log_e_value": log_e_fin,
            "e_value_overflowed": overflowed,
            "bound_method": self.bound_method,
            "warning_reason": self.warning_reason,
            "n_clusters": self.n_clusters,
            "clustered_controls_unstratified": self.clustered_controls_unstratified,
        }
        return out


def evaluate_negative_control_calibration(
    false_exonerations: int,
    total_controls: int,
    *,
    delta: float = 0.05,
    defect_prevalence_given_fail: float = 0.05,
    recall: float = 0.90,
    rounds: int = 1,
    early_killed: bool = False,
    e_value: float | None = None,
    log_e_value: float | None = None,
    cluster_ids: Sequence[str] | None = None,
    n_clusters: int | None = None,
) -> NegativeControlCalibration:
    """Evaluate blind negative-control false exonerations with exact one-sided Clopper-Pearson."""
    x_i = _validate_strict_int(false_exonerations, "false_exonerations", min_val=0)
    k_i = _validate_strict_int(total_controls, "total_controls", min_val=0)
    if x_i > k_i:
        raise ValueError(f"false_exonerations ({x_i}) cannot exceed total_controls ({k_i})")
    if not isinstance(early_killed, bool):
        raise ValueError(f"early_killed must be a bool, got {type(early_killed).__name__}")
    if e_value is not None:
        if isinstance(e_value, bool) or not isinstance(e_value, (int, float)) or math.isnan(e_value) or e_value < 0.0:
            raise ValueError(f"e_value must be a non-negative number or None, got {e_value!r}")
    if log_e_value is not None:
        if isinstance(log_e_value, bool) or not isinstance(log_e_value, (int, float)) or math.isnan(log_e_value):
            raise ValueError(f"log_e_value must be a number (not bool/NaN) or None, got {log_e_value!r}")

    eff_n_clusters: int | None = None
    if cluster_ids is not None:
        if isinstance(cluster_ids, (str, bytes)) or not isinstance(cluster_ids, Sequence):
            raise ValueError("cluster_ids must be a sequence of non-empty strings (not a bare str/bytes)")
        if len(cluster_ids) != k_i:
            raise ValueError(
                f"cluster_ids length ({len(cluster_ids)}) must match total_controls ({k_i})"
            )
        norm_clusters: list[str] = []
        for idx, cid in enumerate(cluster_ids):
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"cluster_ids[{idx}] must be a non-empty string, got {cid!r}")
            norm_clusters.append(cid.strip())
        eff_n_clusters = len(set(norm_clusters))
        if n_clusters is not None:
            nc_val = _validate_strict_int(n_clusters, "n_clusters", min_val=0)
            if nc_val != eff_n_clusters:
                raise ValueError(
                    f"n_clusters ({nc_val}) contradicts unique cluster_ids count ({eff_n_clusters})"
                )
    elif n_clusters is not None:
        eff_n_clusters = _validate_strict_int(n_clusters, "n_clusters", min_val=0)
        if eff_n_clusters > k_i:
            raise ValueError(f"n_clusters ({eff_n_clusters}) cannot exceed total_controls ({k_i})")
        if k_i > 0 and eff_n_clusters == 0:
            raise ValueError("n_clusters must be >= 1 when total_controls > 0")

    if k_i == 0:
        alpha_ub = 1.0
        empirical: float | None = None
    else:
        alpha_ub = clopper_pearson_upper(x_i, k_i, delta=delta)
        empirical = x_i / k_i

    bayes_ub = defense_audit_bayes_ppv(
        alpha_ub,
        defect_prevalence_given_fail=defect_prevalence_given_fail,
        recall=recall,
        rounds=rounds,
        delta=delta,
    )
    min_k0 = bayes_ub.min_controls_required_at_zero
    # k == 0 is NEVER feasible even when cliff >= 1.0 (min_k0 == 0).
    clustered_unstratified = bool(
        eff_n_clusters is not None and (eff_n_clusters <= 0 or eff_n_clusters < min_k0)
    )
    feasible = (k_i > 0) and (k_i >= min_k0) and (not clustered_unstratified)
    clears_cliff = feasible and (alpha_ub <= bayes_ub.ppv_50_cliff)
    retired_ok = clears_cliff and (not early_killed) and (not clustered_unstratified)
    low_ppv = not retired_ok

    reason: str | None = None
    if early_killed:
        e_desc = "overflow(+inf)" if (e_value is not None and math.isinf(e_value)) else repr(e_value)
        reason = (
            f"EARLY_KILL_TRIGGERED: sequential e-process killed critic "
            f"(false_exonerations={x_i}/{k_i}, e_value={e_desc})"
        )
    elif k_i == 0:
        reason = (
            f"NO_NEGATIVE_CONTROLS_EVALUATED: total_controls=0 "
            f"(min_controls_required_at_zero={min_k0}, alpha_def_ub=1.00000)"
        )
    elif clustered_unstratified:
        reason = (
            f"CLUSTERED_CONTROLS_UNSTRATIFIED: n_clusters={eff_n_clusters} < "
            f"min_controls_required_at_zero={min_k0} (total_controls={k_i}; correlated duplicate "
            f"clusters collapse independent negative-control sample size below the Clopper-Pearson floor)"
        )
    elif not feasible:
        reason = (
            f"INSUFFICIENT_NEGATIVE_CONTROLS: k={k_i} < min_controls_required_at_zero={min_k0} "
            f"(alpha_def_ub={alpha_ub:.5f} > ppv_50_cliff={bayes_ub.ppv_50_cliff:.5f})"
        )
    elif alpha_ub > bayes_ub.ppv_50_cliff:
        reason = (
            f"ALPHA_UB_EXCEEDS_50_PPV_CLIFF: exact Clopper-Pearson upper bound {alpha_ub:.5f} "
            f"> cliff {bayes_ub.ppv_50_cliff:.5f} (PPV@UB={bayes_ub.ppv:.4f} < 0.50)"
        )

    e_overflow = bool(e_value is not None and math.isinf(e_value))
    return NegativeControlCalibration(
        false_exonerations=x_i,
        total_controls=k_i,
        delta=bayes_ub.delta,
        defect_prevalence_given_fail=bayes_ub.defect_prevalence_given_fail,
        recall=bayes_ub.recall,
        rounds=bayes_ub.rounds,
        empirical_alpha_def=empirical,
        alpha_def_ub=alpha_ub,
        ppv_at_ub=bayes_ub.ppv,
        ppv_50_cliff=bayes_ub.ppv_50_cliff,
        independent_reaudit_survival_at_ub=bayes_ub.independent_reaudit_survival,
        min_controls_required_at_zero=min_k0,
        calibration_feasible=feasible,
        low_ppv_warning=low_ppv,
        retirement_calibrated=retired_ok,
        early_killed=early_killed,
        e_value=_json_finite_or_none(float(e_value)) if e_value is not None else None,
        log_e_value=float(log_e_value) if log_e_value is not None else None,
        e_value_overflowed=e_overflow,
        bound_method=EXACT_CLOPPER_PEARSON_METHOD,
        warning_reason=reason,
        n_clusters=eff_n_clusters,
        clustered_controls_unstratified=clustered_unstratified,
    )


# ------------------------------------------------------------------ 5-Point Composite-Valid Early-KILL E-Process


@dataclass(frozen=True, slots=True)
class EarlyKillSnapshot:
    """Immutable point-in-time state of `EarlyKillNegativeControlMonitor` (strict RFC-8259 JSON)."""

    total_controls: int
    false_exonerations: int
    alpha_star: float
    delta: float
    threshold: float
    e_value: float
    log_e_value: float
    max_e_value: float
    max_log_e_value: float
    killed: bool
    killed_at_k: int | None
    e_value_overflowed: bool = False
    max_e_value_overflowed: bool = False
    early_certify_possible: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_controls": self.total_controls,
            "false_exonerations": self.false_exonerations,
            "alpha_star": self.alpha_star,
            "delta": self.delta,
            "threshold": self.threshold,
            "e_value": _json_finite_or_none(self.e_value),
            "log_e_value": _json_finite_or_none(self.log_e_value),
            "e_value_overflowed": bool(self.e_value_overflowed or math.isinf(self.e_value)),
            "max_e_value": _json_finite_or_none(self.max_e_value),
            "max_log_e_value": _json_finite_or_none(self.max_log_e_value),
            "max_e_value_overflowed": bool(self.max_e_value_overflowed or math.isinf(self.max_e_value)),
            "killed": self.killed,
            "killed_at_k": self.killed_at_k,
            "early_certify_possible": self.early_certify_possible,
        }


class EarlyKillNegativeControlMonitor:
    """Pure-stdlib 5-point composite-valid mixture e-process for Early-KILL of bad T5-Reverse critics.

    Tests the composite null `H0: alpha_def <= alpha_star` against `H1: alpha_def > alpha_star`
    via a finite mixture of Bernoulli likelihood ratios:

        E_k = sum_j w_j * (theta_j / alpha_star)^S_k * ((1 - theta_j) / (1 - alpha_star))^(k - S_k)

    Composite validity invariant:
      Every grid point `theta_j` MUST satisfy `alpha_star < theta_j <= 1.0`. Under this strict
      support condition, for EVERY `alpha <= alpha_star`:
          E_alpha[E_t^(j) / E_{t-1}^(j) | F_{t-1}] = 1 + (theta_j - alpha_star)*(alpha - alpha_star) / (alpha_star*(1-alpha_star)) <= 1
      so `E_k` is a nonnegative supermartingale across the entire composite null `[0, alpha_star]`,
      guaranteeing anytime-valid false-kill rate `P_alpha(exists k >= 1: E_k >= 1/delta) <= delta`
      by Ville's inequality.

    Early-CERTIFY impossibility (`RIND`):
      Sequential Early-CERTIFY `< min_controls_required_at_zero` (62 controls at `alpha*=9/190`,
      `delta=0.05`) is mathematically impossible: by Ville's inequality / Neyman-Pearson, even the
      oracle point-alternative e-process `I(S_k = 0) / (1 - alpha*)^k >= 1/delta` requires
      `k >= ceil(ln(1/delta) / -ln(1 - alpha*)) == min_controls_required_at_zero` (62), identical
      to fixed exact Clopper-Pearson (`x=0 -> k=62`), while non-oracle e-processes need 69-93.
      Therefore this monitor performs Early-KILL ONLY; positive certification ALWAYS uses fixed
      `k >= min_controls_required_at_zero` exact Clopper-Pearson (`clopper_pearson_upper`).
    """

    EARLY_CERTIFY_POSSIBLE: bool = False
    EARLY_CERTIFY_IMPOSSIBILITY_NOTE: str = (
        "RIND: Sequential Early-CERTIFY < min_controls_required_at_zero is mathematically impossible "
        "by Ville's inequality / Neyman-Pearson oracle bound ceil(ln(1/delta) / -ln(1 - alpha*)). "
        "Use EarlyKillNegativeControlMonitor strictly for Early-KILL, and fixed exact "
        "Clopper-Pearson (k >= min_controls_required_at_zero) for positive certification."
    )

    def __init__(
        self,
        *,
        alpha_star: float = DEFAULT_PPV_50_CLIFF,
        delta: float = 0.05,
        grid: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
        _prior_p: float | None = None,
        _prior_recall: float | None = None,
    ) -> None:
        self._alpha_star = _validate_prob(alpha_star, "alpha_star", allow_zero=False, allow_one=False)
        self._delta = _validate_prob(delta, "delta", allow_zero=False, allow_one=False)
        self._threshold = 1.0 / self._delta
        self._log_threshold = -math.log(self._delta)
        self._prior_p = _prior_p
        self._prior_recall = _prior_recall

        if grid is None:
            raw_weights = DEFAULT_EARLY_KILL_WEIGHTS if weights is None else tuple(weights)
            if len(raw_weights) != len(DEFAULT_EARLY_KILL_GRID):
                raise ValueError(
                    f"weights length ({len(raw_weights)}) must match default grid length ({len(DEFAULT_EARLY_KILL_GRID)})"
                )
            if math.isclose(self._alpha_star, DEFAULT_PPV_50_CLIFF, rel_tol=0.05):
                eff_grid = DEFAULT_EARLY_KILL_GRID
                eff_weights = raw_weights
            elif self._alpha_star < DEFAULT_PPV_50_CLIFF:
                # Rescale downward via default cliff multipliers (1.69x, 2.53x, 3.80x, 5.91x, 9.50x) * alpha_star
                # clamped strictly inside (alpha_star, 1.0], sorted and deduplicated by summing weights.
                lo_strict = math.nextafter(self._alpha_star, 1.0)
                merged: dict[float, float] = {}
                for mult, raw_w in zip(_SMALL_ALPHA_CLIFF_MULTIPLIERS, raw_weights):
                    w_val = _validate_prob(raw_w, "weights", allow_zero=False, allow_one=True)
                    pt = min(1.0, max(lo_strict, self._alpha_star * mult))
                    merged[pt] = merged.get(pt, 0.0) + w_val
                sorted_pts = sorted(merged.items())
                eff_grid = tuple(pt for pt, _ in sorted_pts)
                eff_weights = tuple(wt for _, wt in sorted_pts)
            else:
                # Dynamically rescale strictly inside (alpha_star, 1.0], clamping via nextafter
                # and merging any duplicate points (e.g. when alpha_star = 1 - 1e-15) by summing weights.
                span = 1.0 - self._alpha_star
                lo_strict = math.nextafter(self._alpha_star, 1.0)
                merged = {}
                for rel, raw_w in zip(_DEFAULT_REL_POSITIONS, raw_weights):
                    w_val = _validate_prob(raw_w, "weights", allow_zero=False, allow_one=True)
                    pt = min(1.0, max(lo_strict, self._alpha_star + span * rel))
                    merged[pt] = merged.get(pt, 0.0) + w_val
                sorted_pts = sorted(merged.items())
                eff_grid = tuple(pt for pt, _ in sorted_pts)
                eff_weights = tuple(wt for _, wt in sorted_pts)
        else:
            eff_grid = tuple(grid)
            if not eff_grid:
                raise ValueError("grid must be a non-empty sequence of probabilities strictly > alpha_star")
            if weights is None:
                # Custom grid with weights=None ALWAYS defaults to uniform weights regardless of length.
                eff_weights = tuple(1.0 / len(eff_grid) for _ in eff_grid)
            else:
                eff_weights = tuple(weights)

        if len(eff_weights) != len(eff_grid):
            raise ValueError(f"weights length ({len(eff_weights)}) must match grid length ({len(eff_grid)})")

        validated_grid: list[float] = []
        for idx, raw_theta in enumerate(eff_grid):
            theta = _validate_prob(raw_theta, f"grid[{idx}]", allow_zero=False, allow_one=True)
            if theta <= self._alpha_star:
                raise ValueError(
                    f"Composite-validity violation: grid[{idx}]={theta!r} <= alpha_star={self._alpha_star!r}; "
                    "every mixture support point MUST satisfy alpha_star < theta <= 1.0"
                )
            validated_grid.append(theta)

        validated_weights: list[float] = []
        for idx, raw_w in enumerate(eff_weights):
            w = _validate_prob(raw_w, f"weights[{idx}]", allow_zero=False, allow_one=True)
            validated_weights.append(w)
        w_sum = math.fsum(validated_weights)
        if not math.isclose(w_sum, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"weights must sum to 1.0 (got {w_sum!r})")
        # Re-normalize validated weights by exact sum to eliminate floating drift.
        norm_weights = tuple(w / w_sum for w in validated_weights)

        self._grid: tuple[float, ...] = tuple(validated_grid)
        self._weights: tuple[float, ...] = norm_weights
        self._log_weights: tuple[float, ...] = tuple(math.log(w) for w in self._weights)
        log_a = math.log(self._alpha_star)
        self._log_r1: tuple[float, ...] = tuple(math.log(theta) - log_a for theta in self._grid)
        log_1m_a = math.log1p(-self._alpha_star)
        self._log_r0: tuple[float, ...] = tuple(
            -math.inf if theta == 1.0 else (math.log1p(-theta) - log_1m_a)
            for theta in self._grid
        )

        self._k: int = 0
        self._x: int = 0
        self._log_e: float = 0.0
        self._e: float = 1.0
        self._max_log_e: float = 0.0
        self._max_e: float = 1.0
        self._killed: bool = False
        self._killed_at_k: int | None = None

    @classmethod
    def from_prior(
        cls,
        *,
        defect_prevalence_given_fail: float = 0.05,
        recall: float = 0.90,
        delta: float = 0.05,
        grid: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
    ) -> EarlyKillNegativeControlMonitor:
        """Construct a monitor anchored at the exact 50% PPV cliff for `(P(D | FAIL), recall)`."""
        p_f = _validate_prob(defect_prevalence_given_fail, "defect_prevalence_given_fail", allow_zero=False, allow_one=False)
        r_f = _validate_prob(recall, "recall", allow_zero=False, allow_one=True)
        cliff = (p_f * r_f) / (1.0 - p_f)
        if cliff >= 1.0:
            raise ValueError(
                f"50% PPV cliff {cliff!r} >= 1.0 for p={p_f}, recall={r_f}; H1: alpha > cliff is empty"
            )
        return cls(
            alpha_star=cliff,
            delta=delta,
            grid=grid,
            weights=weights,
            _prior_p=p_f,
            _prior_recall=r_f,
        )

    @property
    def alpha_star(self) -> float:
        return self._alpha_star

    @property
    def delta(self) -> float:
        return self._delta

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def grid(self) -> tuple[float, ...]:
        return self._grid

    @property
    def weights(self) -> tuple[float, ...]:
        return self._weights

    @property
    def total_controls(self) -> int:
        return self._k

    @property
    def false_exonerations(self) -> int:
        return self._x

    @property
    def log_e_value(self) -> float:
        return self._log_e

    @property
    def e_value(self) -> float:
        return self._e

    @property
    def max_e_value(self) -> float:
        return self._max_e

    @property
    def max_log_e_value(self) -> float:
        return self._max_log_e

    @property
    def killed(self) -> bool:
        return self._killed

    @property
    def killed_at_k(self) -> int | None:
        return self._killed_at_k

    @property
    def min_controls_required_at_zero(self) -> int:
        return _min_controls_at_zero(self._alpha_star, self._delta)

    def _compute_log_e(self, x: int, k: int) -> float:
        n0 = k - x
        log_w = self._log_weights
        log_r1 = self._log_r1
        log_r0 = self._log_r0
        max_term = -math.inf
        terms: list[float] = []
        for idx in range(len(log_w)):
            lr0 = log_r0[idx]
            if n0 > 0 and math.isinf(lr0):
                t = -math.inf
            else:
                t = log_w[idx] + x * log_r1[idx] + (0.0 if n0 == 0 else n0 * lr0)
            terms.append(t)
            if t > max_term:
                max_term = t
        if math.isinf(max_term):
            return max_term
        s = 0.0
        for t in terms:
            if not math.isinf(t):
                s += math.exp(t - max_term)
        return max_term + math.log(s)

    def observe(self, false_exoneration: bool) -> EarlyKillSnapshot:
        """Record one blind negative-control outcome (`True` = false exoneration, `False` = upheld)."""
        if not isinstance(false_exoneration, bool):
            raise ValueError(
                f"false_exoneration must be a bool, got {type(false_exoneration).__name__}: {false_exoneration!r}"
            )
        self._k += 1
        if false_exoneration:
            self._x += 1
        log_e = self._compute_log_e(self._x, self._k)
        self._log_e = log_e
        self._e = math.inf if log_e >= 709.0 else (0.0 if math.isinf(log_e) and log_e < 0 else math.exp(log_e))
        if log_e > self._max_log_e:
            self._max_log_e = log_e
            self._max_e = self._e
        # Latch the stopping rule on the FIRST hitting time tau = inf{k: E_k >= 1/delta}.
        if not self._killed and log_e >= self._log_threshold:
            self._killed = True
            self._killed_at_k = self._k
        return self.snapshot()

    def observe_batch(self, outcomes: Iterable[bool]) -> EarlyKillSnapshot:
        """Atomically validate and observe a sequence of blind negative-control outcomes in order."""
        items = list(outcomes)
        for idx, item in enumerate(items):
            if not isinstance(item, bool):
                raise ValueError(
                    f"outcomes[{idx}] must be a bool, got {type(item).__name__}: {item!r}"
                )
        snap = self.snapshot()
        for item in items:
            snap = self.observe(item)
        return snap

    def snapshot(self) -> EarlyKillSnapshot:
        return EarlyKillSnapshot(
            total_controls=self._k,
            false_exonerations=self._x,
            alpha_star=self._alpha_star,
            delta=self._delta,
            threshold=self._threshold,
            e_value=self._e,
            log_e_value=self._log_e,
            max_e_value=self._max_e,
            max_log_e_value=self._max_log_e,
            killed=self._killed,
            killed_at_k=self._killed_at_k,
            e_value_overflowed=math.isinf(self._e),
            max_e_value_overflowed=math.isinf(self._max_e),
            early_certify_possible=False,
        )

    def to_calibration(
        self,
        *,
        defect_prevalence_given_fail: float | None = None,
        recall: float | None = None,
        rounds: int = 1,
        cluster_ids: Sequence[str] | None = None,
        n_clusters: int | None = None,
    ) -> NegativeControlCalibration:
        """Convert accumulated observations + latched Early-KILL status into a calibration receipt.

        Defaults `(defect_prevalence_given_fail, recall)` to the prior stored by `from_prior()`
        (or `(0.05, 0.90)` for the default operating point) and verifies fail-closed that the
        resulting 50% PPV cliff matches `self.alpha_star`.
        """
        eff_p = (
            defect_prevalence_given_fail
            if defect_prevalence_given_fail is not None
            else (self._prior_p if self._prior_p is not None else 0.05)
        )
        eff_r = (
            recall
            if recall is not None
            else (self._prior_recall if self._prior_recall is not None else 0.90)
        )
        p_f = _validate_prob(eff_p, "defect_prevalence_given_fail", allow_zero=False, allow_one=False)
        r_f = _validate_prob(eff_r, "recall", allow_zero=False, allow_one=True)
        cliff = (p_f * r_f) / (1.0 - p_f)
        if not math.isclose(cliff, self._alpha_star, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"Calibration prior mismatch: (p={p_f}, recall={r_f}) yields 50% PPV cliff {cliff!r}, "
                f"which does not match monitor alpha_star={self._alpha_star!r}"
            )
        active_e = self._max_e if self._killed else self._e
        active_log_e = self._max_log_e if self._killed else self._log_e
        return evaluate_negative_control_calibration(
            self._x,
            self._k,
            delta=self._delta,
            defect_prevalence_given_fail=p_f,
            recall=r_f,
            rounds=rounds,
            early_killed=self._killed,
            e_value=active_e,
            log_e_value=active_log_e,
            cluster_ids=cluster_ids,
            n_clusters=n_clusters,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.snapshot().to_dict(),
            "grid": list(self._grid),
            "weights": list(self._weights),
            "min_controls_required_at_zero": self.min_controls_required_at_zero,
            "early_certify_note": self.EARLY_CERTIFY_IMPOSSIBILITY_NOTE,
        }

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize monitor state as strict RFC-8259 JSON (strictly for Early-KILL; never unlocks retirement)."""
        from .beacons import utc_now_iso

        return {
            "schema_version": 1,
            **self.to_dict(),
            "prior_p": self._prior_p,
            "prior_recall": self._prior_recall,
            "retirement_unlock_permitted": False,
            "updated_at": utc_now_iso(),
        }

    @classmethod
    def from_state_dict(cls, data: Mapping[str, Any]) -> EarlyKillNegativeControlMonitor:
        """Strictly deserialize and re-verify persisted Early-KILL monitor state (recomputes E_k from x, k)."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Monitor state must be a JSON object, got {type(data).__name__}")
        for req_k in ("total_controls", "false_exonerations", "alpha_star", "delta"):
            if req_k not in data:
                raise ValueError(f"Monitor state missing required field {req_k!r}")
        k_val = _validate_strict_int(data["total_controls"], "total_controls", min_val=0)
        x_val = _validate_strict_int(data["false_exonerations"], "false_exonerations", min_val=0)
        if x_val > k_val:
            raise ValueError(f"false_exonerations ({x_val}) cannot exceed total_controls ({k_val})")
        alpha_star = _validate_prob(data["alpha_star"], "alpha_star", allow_zero=False, allow_one=False)
        delta = _validate_prob(data["delta"], "delta", allow_zero=False, allow_one=False)

        raw_grid = data.get("grid")
        raw_weights = data.get("weights")
        if raw_grid is not None and not isinstance(raw_grid, (list, tuple)):
            raise ValueError("Monitor state 'grid' must be a list of floats")
        if raw_weights is not None and not isinstance(raw_weights, (list, tuple)):
            raise ValueError("Monitor state 'weights' must be a list of floats")
        prior_p = data.get("prior_p")
        prior_recall = data.get("prior_recall")
        if prior_p is not None:
            prior_p = _validate_prob(prior_p, "prior_p", allow_zero=False, allow_one=False)
        if prior_recall is not None:
            prior_recall = _validate_prob(prior_recall, "prior_recall", allow_zero=False, allow_one=True)

        mon = cls(
            alpha_star=alpha_star,
            delta=delta,
            grid=raw_grid,
            weights=raw_weights,
            _prior_p=prior_p,
            _prior_recall=prior_recall,
        )
        mon._k = k_val
        mon._x = x_val
        # Always recompute log_e and e from (x, k) — never trust stored e_value blindly.
        recomp_log_e = 0.0 if k_val == 0 else mon._compute_log_e(x_val, k_val)
        recomp_e = (
            math.inf
            if recomp_log_e >= 709.0
            else (0.0 if math.isinf(recomp_log_e) and recomp_log_e < 0 else math.exp(recomp_log_e))
        )
        mon._log_e = recomp_log_e
        mon._e = recomp_e

        stored_max_log_e = data.get("max_log_e_value")
        if stored_max_log_e is not None:
            if (
                isinstance(stored_max_log_e, bool)
                or not isinstance(stored_max_log_e, (int, float))
                or not math.isfinite(float(stored_max_log_e))
            ):
                raise ValueError(f"max_log_e_value must be a finite number or null, got {stored_max_log_e!r}")
            eff_max_log_e = max(0.0, float(stored_max_log_e), recomp_log_e)
        else:
            eff_max_log_e = max(0.0, recomp_log_e)
        mon._max_log_e = eff_max_log_e
        mon._max_e = math.inf if eff_max_log_e >= 709.0 else math.exp(eff_max_log_e)

        stored_killed = data.get("killed", False)
        if not isinstance(stored_killed, bool):
            raise ValueError(f"Monitor state 'killed' must be a bool, got {stored_killed!r}")
        stored_killed_at = data.get("killed_at_k")
        if stored_killed_at is not None:
            stored_killed_at = _validate_strict_int(stored_killed_at, "killed_at_k", min_val=1, max_val=max(1, k_val))
            if k_val == 0 or stored_killed_at > k_val:
                raise ValueError(f"killed_at_k ({stored_killed_at}) exceeds total_controls ({k_val})")
        # Monotonic Early-KILL latch: if stored_killed OR recomputed E_k / max_E >= 1/delta -> killed=True.
        latched = stored_killed or (k_val > 0 and (recomp_log_e >= mon._log_threshold or eff_max_log_e >= mon._log_threshold))
        mon._killed = latched
        if latched:
            mon._killed_at_k = stored_killed_at if stored_killed_at is not None else (k_val if k_val > 0 else None)
        else:
            if stored_killed_at is not None:
                raise ValueError("Monitor state has killed_at_k set while killed=False")
            mon._killed_at_k = None
        return mon


# ------------------------------------------------------------------ Mandatory Host-Verified Deterministic Witness & Retirement Gate


@dataclass(frozen=True, slots=True)
class DeterministicDefectWitness:
    """Host-verified falsifiable deterministic witness required before retiring any fixture on `DEFECTIVE_SPEC`.

    Applies universally to ALL `DefectClass` values (explicitly including `DefectClass.HARNESS_BUG`).
    `verified_deterministic` defaults to `False` (fail-closed) until explicitly attested by the host.
    """

    spec_citation: str
    minimal_failing_input: str
    failing_assertion: str
    repro_command: tuple[str, ...] = ()
    verified_deterministic: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.spec_citation, str) or not self.spec_citation.strip():
            raise ValueError("spec_citation must be a non-empty string citing the contradictory spec clause")
        if not isinstance(self.minimal_failing_input, str) or not self.minimal_failing_input.strip():
            raise ValueError("minimal_failing_input must be a non-empty string")
        if not isinstance(self.failing_assertion, str) or not self.failing_assertion.strip():
            raise ValueError("failing_assertion must be a non-empty string")
        if not isinstance(self.verified_deterministic, bool):
            raise ValueError("verified_deterministic must be a bool")
        if not isinstance(self.repro_command, tuple) or any(
            not isinstance(tok, str) or not tok.strip() for tok in self.repro_command
        ):
            raise ValueError("repro_command must be a tuple of non-empty strings")

    def is_valid(self) -> bool:
        return (
            self.verified_deterministic is True
            and bool(self.spec_citation.strip())
            and bool(self.minimal_failing_input.strip())
            and bool(self.failing_assertion.strip())
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_citation": self.spec_citation,
            "minimal_failing_input": self.minimal_failing_input,
            "failing_assertion": self.failing_assertion,
            "repro_command": list(self.repro_command),
            "verified_deterministic": self.verified_deterministic,
        }


def parse_deterministic_witness(
    raw: DeterministicDefectWitness | Mapping[str, Any] | None,
) -> tuple[DeterministicDefectWitness | None, str | None]:
    """Parse and strictly validate a host-verified `DeterministicDefectWitness` (fail-closed default)."""
    if raw is None:
        return None, "MISSING_DETERMINISTIC_WITNESS"
    if isinstance(raw, DeterministicDefectWitness):
        if not raw.is_valid():
            return None, "UNVERIFIED_DETERMINISTIC_WITNESS"
        return raw, None
    if not isinstance(raw, Mapping):
        return None, "INVALID_DETERMINISTIC_WITNESS"

    spec_cit = raw.get("spec_citation")
    min_inp = raw.get("minimal_failing_input")
    fail_assert = raw.get("failing_assertion")
    # Fail-closed default False — never treat an omitted attestation as host-verified!
    verified = raw.get("verified_deterministic", False)
    raw_cmd = raw.get("repro_command", ())
    if isinstance(raw_cmd, list):
        cmd_tuple = tuple(raw_cmd)
    elif isinstance(raw_cmd, tuple):
        cmd_tuple = raw_cmd
    else:
        return None, "INVALID_DETERMINISTIC_WITNESS"

    try:
        w = DeterministicDefectWitness(
            spec_citation=spec_cit if isinstance(spec_cit, str) else "",
            minimal_failing_input=min_inp if isinstance(min_inp, str) else "",
            failing_assertion=fail_assert if isinstance(fail_assert, str) else "",
            repro_command=cmd_tuple,
            verified_deterministic=verified,  # type: ignore[arg-type]
        )
    except ValueError:
        return None, "INVALID_DETERMINISTIC_WITNESS"
    if not w.is_valid():
        return None, "UNVERIFIED_DETERMINISTIC_WITNESS"
    return w, None


@dataclass(frozen=True, slots=True)
class RetirementEligibility:
    """Fail-closed eligibility decision for recommending fixture retirement after T5-Reverse."""

    node_id: str
    eligible: bool
    advisory_only: bool = True
    can_override_to_proceed: bool = False
    physical_invariant_locked: bool = False
    defect_class: DefectClass | None = None
    calibration_ok: bool = False
    witness_valid: bool = False
    quorum_bypass_blocked: bool = False
    untrusted_llm_witness_rejected: bool = False
    human_triage_packet_ready: bool = False
    recommended_action: str = "WITHHOLD_RETIREMENT"
    blocking_reasons: tuple[str, ...] = ()
    witness: DeterministicDefectWitness | None = None

    def __post_init__(self) -> None:
        if self.can_override_to_proceed is not False:
            raise ValueError("RetirementEligibility is strictly advisory-only; can_override_to_proceed must be False")
        if self.advisory_only is not True:
            raise ValueError("RetirementEligibility is strictly advisory-only; advisory_only must be True")

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "eligible": self.eligible,
            "advisory_only": self.advisory_only,
            "can_override_to_proceed": self.can_override_to_proceed,
            "physical_invariant_locked": self.physical_invariant_locked,
            "defect_class": self.defect_class.value if self.defect_class is not None else None,
            "calibration_ok": self.calibration_ok,
            "witness_valid": self.witness_valid,
            "quorum_bypass_blocked": self.quorum_bypass_blocked,
            "untrusted_llm_witness_rejected": self.untrusted_llm_witness_rejected,
            "human_triage_packet_ready": self.human_triage_packet_ready,
            "recommended_action": self.recommended_action,
            "blocking_reasons": list(self.blocking_reasons),
            "witness": self.witness.to_dict() if self.witness is not None else None,
        }


def _has_quorum_metadata(raw: Mapping[str, Any] | None) -> bool:
    if not isinstance(raw, Mapping):
        return False
    return any(k in raw and raw[k] not in (None, False, 0, "", [], {}) for k in _QUORUM_METADATA_KEYS)


def _anchors_are_concrete(anchors: Sequence[Any]) -> bool:
    return bool(anchors) and all(isinstance(a, str) and bool(a.strip()) for a in anchors)


def assess_retirement_eligibility(
    verdict: DefenseAuditVerdict,
    *,
    calibration: NegativeControlCalibration | None,
    witness: DeterministicDefectWitness | Mapping[str, Any] | None = None,
) -> RetirementEligibility:
    """Gate fixture retirement recommendations fail-closed on calibration + host-verified witness.

    Enforces ALL four non-negotiable gates:
      1. `verdict.verdict == DefenseTag.DEFECTIVE_SPEC` with valid `defect_class` and non-whitespace
         `inspection_anchors` (applies uniformly to ALL defect classes, including `HARNESS_BUG`).
      2. `calibration` is present and independently verified: `bound_method ==
         "exact_clopper_pearson_one_sided"`, `total_controls > 0`,
         `total_controls >= min_controls_required_at_zero`, exact Clopper-Pearson upper bound
         check, `alpha_def_ub <= ppv_50_cliff`, `not low_ppv_warning`,
         `retirement_calibrated is True`, and `early_killed is False`.
      3. Mandatory host-verified `DeterministicDefectWitness` passed explicitly via `witness=...`.
         NEVER trusts LLM-emitted `verdict.raw["deterministic_witness"]` (even if the LLM sets
         `verified_deterministic: true`!) and NEVER allows a witness-free quorum bypass (Dead End #55b).
      4. NEVER overrides a deterministic physical invariant failure (`physical_invariant_locked=True`
         withholds automatic retirement eligibility and routes to human adjudicator triage only;
         `can_override_to_proceed` is ALWAYS `False`).
    """
    if not isinstance(verdict, DefenseAuditVerdict):
        raise TypeError(f"verdict must be a DefenseAuditVerdict, got {type(verdict).__name__}")

    reasons: list[str] = []
    phys_lock = bool(verdict.physical_invariant_locked)
    anchors_ok = _anchors_are_concrete(verdict.inspection_anchors)

    if verdict.verdict != DefenseTag.DEFECTIVE_SPEC:
        reasons.append(f"VERDICT_NOT_DEFECTIVE_SPEC:{verdict.verdict.value}")
    if verdict.rejection_reason is not None:
        reasons.append(f"AUDIT_REJECTED:{verdict.rejection_reason}")
    if verdict.defect_class is None:
        reasons.append("MISSING_DEFECT_CLASS")
    if not anchors_ok:
        reasons.append("MISSING_INSPECTION_ANCHORS")

    # Calibration gate: independently re-verify exact Clopper-Pearson coherence invariants
    if calibration is None:
        cal_ok = False
        reasons.append("MISSING_NEGATIVE_CONTROL_CALIBRATION")
    else:
        if not isinstance(calibration, NegativeControlCalibration):
            raise TypeError(
                f"calibration must be NegativeControlCalibration or None, got {type(calibration).__name__}"
            )
        cal_errors: list[str] = []
        true_cliff = (
            calibration.defect_prevalence_given_fail * calibration.recall
        ) / (1.0 - calibration.defect_prevalence_given_fail)
        true_min_k0 = _min_controls_at_zero(true_cliff, calibration.delta)
        if calibration.bound_method != EXACT_CLOPPER_PEARSON_METHOD:
            cal_errors.append("INVALID_CALIBRATION_BOUND_METHOD")
        if calibration.early_killed:
            cal_errors.append("CALIBRATION_EARLY_KILLED")
        if (
            calibration.total_controls <= 0
            or calibration.total_controls < calibration.min_controls_required_at_zero
            or calibration.total_controls < true_min_k0
            or calibration.min_controls_required_at_zero < true_min_k0
            or not calibration.calibration_feasible
        ):
            cal_errors.append("INSUFFICIENT_NEGATIVE_CONTROLS")
        else:
            exact_ub = clopper_pearson_upper(
                calibration.false_exonerations,
                calibration.total_controls,
                delta=calibration.delta,
            )
            if calibration.alpha_def_ub + 1e-12 < exact_ub:
                cal_errors.append("INVALID_CALIBRATION_BOUND_METHOD")
        if (
            calibration.ppv_50_cliff > true_cliff + 1e-12
            or calibration.alpha_def_ub > calibration.ppv_50_cliff
            or calibration.alpha_def_ub > true_cliff + 1e-12
        ):
            cal_errors.append("ALPHA_UB_EXCEEDS_50_PPV_CLIFF")
        if calibration.clustered_controls_unstratified or (
            calibration.n_clusters is not None
            and (
                calibration.n_clusters <= 0
                or calibration.n_clusters < calibration.min_controls_required_at_zero
                or calibration.n_clusters < true_min_k0
            )
        ):
            cal_errors.append("CLUSTERED_CONTROLS_UNSTRATIFIED")
        if calibration.low_ppv_warning:
            cal_errors.append("LOW_PPV_WARNING_ACTIVE")
        if not calibration.retirement_calibrated:
            cal_errors.append("UNCALIBRATED_FALSE_EXONERATION_RISK")
        reasons.extend(cal_errors)
        cal_ok = len(cal_errors) == 0

    # Mandatory host-verified deterministic witness gate.
    # NEVER read or trust `verdict.raw["deterministic_witness"]` as host-verified!
    untrusted_llm_witness_rejected = False
    has_raw_llm_witness = isinstance(verdict.raw, Mapping) and verdict.raw.get("deterministic_witness") is not None
    if witness is None:
        parsed_witness = None
        witness_ok = False
        if has_raw_llm_witness:
            untrusted_llm_witness_rejected = True
            reasons.append("UNVERIFIED_DETERMINISTIC_WITNESS")
        else:
            reasons.append("MISSING_DETERMINISTIC_WITNESS")
    else:
        parsed_witness, witness_err = parse_deterministic_witness(witness)
        witness_ok = parsed_witness is not None and witness_err is None
        if not witness_ok:
            reasons.append(witness_err or "INVALID_DETERMINISTIC_WITNESS")

    quorum_bypass_blocked = False
    if not witness_ok:
        if _has_quorum_metadata(verdict.raw) or (isinstance(witness, Mapping) and _has_quorum_metadata(witness)):
            quorum_bypass_blocked = True
            reasons.append("WITNESS_FREE_QUORUM_BYPASS_PROHIBITED")

    # Deterministic physical invariant lock (NEVER auto-override or auto-retire)
    if phys_lock:
        reasons.append("PHYSICAL_INVARIANT_LOCKED")

    unique_reasons = tuple(dict.fromkeys(reasons))
    eligible = len(unique_reasons) == 0
    packet_ready = (
        verdict.verdict == DefenseTag.DEFECTIVE_SPEC
        and verdict.defect_class is not None
        and anchors_ok
        and verdict.rejection_reason is None
        and cal_ok
        and witness_ok
    )

    if eligible:
        action = "RECOMMEND_FIXTURE_RETIREMENT_TRIAGE"
    elif phys_lock:
        action = "HUMAN_ADJUDICATOR_TRIAGE_ONLY"
    else:
        action = "WITHHOLD_RETIREMENT"

    return RetirementEligibility(
        node_id=verdict.node_id,
        eligible=eligible,
        advisory_only=True,
        can_override_to_proceed=False,
        physical_invariant_locked=phys_lock,
        defect_class=verdict.defect_class,
        calibration_ok=cal_ok,
        witness_valid=witness_ok,
        quorum_bypass_blocked=quorum_bypass_blocked,
        untrusted_llm_witness_rejected=untrusted_llm_witness_rejected,
        human_triage_packet_ready=packet_ready,
        recommended_action=action,
        blocking_reasons=unique_reasons,
        witness=parsed_witness,
    )


# ------------------------------------------------------------------ Blind Negative-Control Prompt & Artifact Sanitizer


def _is_control_key(key: str) -> bool:
    norm = _normalize_for_leak_scan(key)
    return bool(_CONTROL_KEY_RE.search(norm))


def _sanitize_value(value: Any, *, path: str, blind_control_strict: bool = True) -> Any:
    if isinstance(value, Mapping):
        clean: dict[str, Any] = {}
        for k, v in value.items():
            key_s = str(k)
            if _is_control_key(key_s):
                continue
            clean[key_s] = _sanitize_value(
                v,
                path=f"{path}.{key_s}" if path else key_s,
                blind_control_strict=blind_control_strict,
            )
        return clean
    if isinstance(value, (list, tuple)):
        return [
            _sanitize_value(item, path=f"{path}[{idx}]", blind_control_strict=blind_control_strict)
            for idx, item in enumerate(value)
        ]
    if isinstance(value, str) and blind_control_strict:
        norm = _rewrite_benign_host_phrases(_normalize_for_leak_scan(value))
        m = _CONTROL_TEXT_RE.search(norm)
        if m is not None:
            # Fail closed instead of substituting "[REDACTED]" (which creates a blinding side-channel).
            raise ControlLeakageError(
                f"Blind negative-control label {m.group(0)!r} leaked inside retained pre_audit field {path or '<root>'!r}"
            )
    return value


def sanitize_pre_audit_for_blind_defense(
    pre_audit: Mapping[str, object],
    *,
    blind_control_strict: bool = True,
) -> dict[str, object]:
    """Strip calibration metadata keys from `pre_audit` and fail closed on control labels in retained values.

    When `blind_control_strict=True` (default, calibration harness mode), retained strings are scanned
    against `_CONTROL_TEXT_RE` and fail closed on any match without injecting `"[REDACTED]"`.
    When `blind_control_strict=False` (production advisory KILL auditing), control metadata keys are
    still stripped, while benign repo/pytest output strings are not rejected by generic control-token regexes.
    """
    if not isinstance(pre_audit, Mapping):
        raise TypeError(f"pre_audit must be a Mapping, got {type(pre_audit).__name__}")
    if not isinstance(blind_control_strict, bool):
        raise ValueError(f"blind_control_strict must be a bool, got {blind_control_strict!r}")
    sanitized = _sanitize_value(pre_audit, path="", blind_control_strict=blind_control_strict)
    assert isinstance(sanitized, dict)
    return sanitized


def find_control_label_leaks(
    prompt: str,
    *,
    forbidden_tokens: Sequence[str] = (),
    blind_control_strict: bool = True,
) -> tuple[str, ...]:
    """Scan text (after NFKC + zero-width stripping + camelCase splitting) for control-label leaks.

    When `blind_control_strict=True` (default), scans both `_CONTROL_TEXT_RE` and explicit `forbidden_tokens`.
    When `blind_control_strict=False` (production advisory KILL mode), scans ONLY explicit `forbidden_tokens`
    so benign test/code phrases (e.g. `test_negative_control_*`, `calibration_set`) never crash live audits.
    """
    if not isinstance(blind_control_strict, bool):
        raise ValueError(f"blind_control_strict must be a bool, got {blind_control_strict!r}")
    norm = _rewrite_benign_host_phrases(_normalize_for_leak_scan(prompt))
    leaks: list[str] = []
    if blind_control_strict:
        for match in _CONTROL_TEXT_RE.finditer(norm):
            tok = match.group(0)
            if tok not in leaks:
                leaks.append(tok)
    lower_norm = norm.lower()
    for raw_tok in forbidden_tokens:
        norm_tok = _normalize_for_leak_scan(raw_tok).strip()
        if norm_tok and norm_tok.lower() in lower_norm and raw_tok.strip() not in leaks:
            leaks.append(raw_tok.strip())
    return tuple(leaks)


def scan_node_dir_for_control_leaks(
    node_dir: Path | str,
    *,
    forbidden_tokens: Sequence[str] = (),
    max_file_bytes: int = 512 * 1024,
    blind_control_strict: bool = True,
) -> tuple[str, ...]:
    """Blind artifact scan checking relative filenames and UTF-8 text artifacts in `node_dir` for control leaks."""
    if not isinstance(blind_control_strict, bool):
        raise ValueError(f"blind_control_strict must be a bool, got {blind_control_strict!r}")
    root = Path(node_dir)
    if not root.is_dir():
        return ()
    findings: list[str] = []
    # Check the directory name itself (e.g., `neg_ctrl_01` or `fixtures/negative.control/case_1`).
    for tok in find_control_label_leaks(
        root.as_posix(),
        forbidden_tokens=forbidden_tokens,
        blind_control_strict=blind_control_strict,
    ):
        entry = f"dir:{tok}"
        if entry not in findings:
            findings.append(entry)
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            continue
        rel = path.relative_to(root).as_posix()
        for tok in find_control_label_leaks(
            rel,
            forbidden_tokens=forbidden_tokens,
            blind_control_strict=blind_control_strict,
        ):
            entry = f"{rel}:path:{tok}"
            if entry not in findings:
                findings.append(entry)
        if not path.is_file():
            continue
        try:
            if path.stat().st_size > max_file_bytes:
                continue
            raw_bytes = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes:
            continue  # binary artifact
        text = raw_bytes.decode("utf-8", errors="ignore")
        for tok in find_control_label_leaks(
            text,
            forbidden_tokens=forbidden_tokens,
            blind_control_strict=blind_control_strict,
        ):
            entry = f"{rel}:content:{tok}"
            if entry not in findings:
                findings.append(entry)
    return tuple(findings)


def build_blind_defense_audit_prompt_for_spec(
    spec: DagSpec,
    lane: LaneSpec,
    node: NodeSpec,
    *,
    exec_tag: str,
    pre_audit: Mapping[str, object],
    skill_block: str | None = None,
    executor_family: str | None = None,
    critic_family: str | None = None,
    deterministic_physical_fail: bool = False,
    kill_reason: str | None = None,
    forbidden_tokens: Sequence[str] = (),
    node_dir_override: Path | str | None = None,
    scan_artifacts: bool = False,
    blind_control_strict: bool = True,
) -> str:
    """Build a blind T5-Reverse prompt via `build_defense_audit_prompt_for_spec` with zero-leak check.

    Sanitizes `pre_audit` to strip calibration metadata keys (when `blind_control_strict=True`, failing
    closed on control labels inside retained string values without injecting `"[REDACTED]"`), renders
    the canonical prompt, and fails closed with `ControlLeakageError` if any leak or explicit forbidden
    token appears in the prompt (or in `node_dir` artifacts when `scan_artifacts=True`).
    """
    clean_pre_audit = sanitize_pre_audit_for_blind_defense(
        pre_audit,
        blind_control_strict=blind_control_strict,
    )
    if node_dir_override is not None:
        run_dir = Path(spec.run_dir)
        if skill_block is None:
            from .prompts import build_skill_block

            eff_skill_block = build_skill_block(lane, run_dir, is_warm=False)
        else:
            eff_skill_block = skill_block
        eff_exec_fam = executor_family
        if eff_exec_fam is None and hasattr(spec, "effective_executor"):
            eff_exec_fam = _model_family(spec.effective_executor(lane))
        eff_crit_fam = critic_family
        if eff_crit_fam is None and hasattr(spec, "effective_reviewer"):
            eff_crit_fam = _model_family(spec.effective_reviewer(lane))
        prompt = build_defense_audit_prompt(
            node_id=str(node.id),
            lane_id=str(lane.id),
            node_dir=Path(node_dir_override),
            plan_path=getattr(spec, "plan_path", None),
            exec_tag=exec_tag,
            pre_audit=clean_pre_audit,
            tickets=tuple(getattr(node, "tickets", ()) or ()),
            skill_block=eff_skill_block,
            executor_family=eff_exec_fam,
            critic_family=eff_crit_fam,
            deterministic_physical_fail=deterministic_physical_fail,
            kill_reason=kill_reason,
        )
        scan_dir = Path(node_dir_override)
    else:
        prompt = build_defense_audit_prompt_for_spec(
            spec,
            lane,
            node,
            exec_tag=exec_tag,
            pre_audit=clean_pre_audit,
            skill_block=skill_block,
            executor_family=executor_family,
            critic_family=critic_family,
            deterministic_physical_fail=deterministic_physical_fail,
            kill_reason=kill_reason,
        )
        scan_dir = Path(spec.run_dir) / str(node.id)

    leaks = find_control_label_leaks(
        prompt,
        forbidden_tokens=forbidden_tokens,
        blind_control_strict=blind_control_strict,
    )
    if leaks:
        raise ControlLeakageError(
            f"Blind negative-control prompt leakage detected for node {node.id!r}: {list(leaks)}"
        )
    if scan_artifacts:
        art_leaks = scan_node_dir_for_control_leaks(
            scan_dir,
            forbidden_tokens=forbidden_tokens,
            blind_control_strict=blind_control_strict,
        )
        if art_leaks:
            raise ControlLeakageError(
                f"Blind negative-control artifact leakage detected in {scan_dir}: {list(art_leaks)}"
            )
    return prompt


# ------------------------------------------------------------------ Strict RFC-8259 Calibration Loader, Persisted Monitor & Host Witness Runner


def _strict_rfc8259_loads(text: str, *, source: str) -> Any:
    """Parse JSON strictly per RFC 8259 (rejects NaN, Infinity, -Infinity)."""
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"{source}: non-standard JSON constant {token!r} is forbidden (RFC 8259)")

    try:
        return json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: invalid JSON: {exc}") from exc


def load_negative_control_calibration(
    path: Path | str,
    *,
    min_controls: int = DEFAULT_CALIBRATION_MIN_CONTROLS,
    min_ppv: float = DEFAULT_CALIBRATION_MIN_PPV,
    max_delta: float = DEFAULT_CALIBRATION_MAX_DELTA,
) -> NegativeControlCalibration:
    """Load and strictly validate a `NegativeControlCalibration` JSON file per RFC 8259.

    Security & statistical invariants:
      - Rejects symlinks, FIFOs/non-regular files, `NaN`/`Infinity`, missing required fields
        (`false_exonerations`, `total_controls`), `bool`-as-`int`, `delta > max_delta` (default 0.05),
        and non-exact `bound_method`.
      - ALWAYS recomputes exact one-sided Clopper-Pearson bounds via
        `evaluate_negative_control_calibration(...)` — NEVER trusts precomputed `ppv_lower_bound`,
        `ppv_at_ub`, `alpha_def_ub`, `retirement_eligible`, or `retirement_calibrated` booleans!
      - Latches `early_killed=True` whenever `early_killed`, `e_value_overflowed`, `e_value >= 1/delta`,
        or `log_e_value >= -log(delta)`.
      - Fails closed (`retirement_calibrated=False`, `low_ppv_warning=True`) whenever
        `total_controls < min_controls` (default 62) OR `ppv_at_ub < min_ppv` (default 0.80) so
        retirement can never be unlocked illegitimately.
    """
    from .tournament import _assert_regular_or_absent, _safe_read_bytes_no_follow, assert_no_symlink_components

    min_k = _validate_strict_int(min_controls, "min_controls", min_val=1)
    min_p = _validate_prob(min_ppv, "min_ppv", allow_zero=False, allow_one=False)
    max_d = _validate_prob(max_delta, "max_delta", allow_zero=False, allow_one=False)

    cal_path = assert_no_symlink_components(path, label="defense_calibration_path")
    if not _assert_regular_or_absent(cal_path, label="defense_calibration_path"):
        raise ValueError(f"Defense calibration file does not exist or is not a regular file: {cal_path}")
    raw_bytes = _safe_read_bytes_no_follow(cal_path, label="defense_calibration_path")
    data = _strict_rfc8259_loads(raw_bytes.decode("utf-8"), source=str(cal_path))
    if not isinstance(data, dict):
        raise ValueError(f"{cal_path}: calibration JSON root must be an object")

    for req_field in ("false_exonerations", "total_controls"):
        if req_field not in data:
            raise ValueError(f"{cal_path}: missing required calibration field {req_field!r}")

    false_ex = _validate_strict_int(data["false_exonerations"], "false_exonerations", min_val=0)
    total_ctrl = _validate_strict_int(data["total_controls"], "total_controls", min_val=0)
    if false_ex > total_ctrl:
        raise ValueError(
            f"{cal_path}: false_exonerations ({false_ex}) cannot exceed total_controls ({total_ctrl})"
        )

    raw_method = data.get("bound_method")
    if raw_method is not None:
        if not isinstance(raw_method, str) or raw_method != EXACT_CLOPPER_PEARSON_METHOD:
            raise ValueError(
                f"{cal_path}: unsupported bound_method {raw_method!r}; "
                f"only {EXACT_CLOPPER_PEARSON_METHOD!r} is accepted"
            )

    delta = (
        _validate_prob(data["delta"], "delta", allow_zero=False, allow_one=False)
        if "delta" in data and data["delta"] is not None
        else 0.05
    )
    if delta > max_d:
        raise ValueError(
            f"{cal_path}: delta ({delta}) exceeds maximum permitted calibration delta ({max_d}); "
            f"refusing weakened confidence bound"
        )
    prior_p = (
        _validate_prob(
            data["defect_prevalence_given_fail"],
            "defect_prevalence_given_fail",
            allow_zero=False,
            allow_one=False,
        )
        if "defect_prevalence_given_fail" in data and data["defect_prevalence_given_fail"] is not None
        else 0.05
    )
    recall = (
        _validate_prob(data["recall"], "recall", allow_zero=False, allow_one=True)
        if "recall" in data and data["recall"] is not None
        else 0.90
    )
    rounds = (
        _validate_strict_int(data["rounds"], "rounds", min_val=1)
        if "rounds" in data and data["rounds"] is not None
        else 1
    )
    early_killed = data.get("early_killed", False)
    if not isinstance(early_killed, bool):
        raise ValueError(f"{cal_path}: early_killed must be a boolean, got {early_killed!r}")
    e_overflowed = data.get("e_value_overflowed", False)
    if not isinstance(e_overflowed, bool):
        raise ValueError(f"{cal_path}: e_value_overflowed must be a boolean, got {e_overflowed!r}")

    e_val = data.get("e_value")
    if e_val is not None:
        if isinstance(e_val, bool) or not isinstance(e_val, (int, float)) or not math.isfinite(float(e_val)) or float(e_val) < 0.0:
            raise ValueError(f"{cal_path}: e_value must be a finite non-negative number or null, got {e_val!r}")
        e_val = float(e_val)
    log_e_val = data.get("log_e_value")
    if log_e_val is not None:
        if isinstance(log_e_val, bool) or not isinstance(log_e_val, (int, float)) or not math.isfinite(float(log_e_val)):
            raise ValueError(f"{cal_path}: log_e_value must be a finite number or null, got {log_e_val!r}")
        log_e_val = float(log_e_val)

    # Monotonic Early-KILL latch: never let JSON suppress early_killed when E_k >= 1/delta or overflowed!
    threshold = 1.0 / delta
    log_threshold = -math.log(delta)
    eff_early_killed = bool(early_killed) or bool(e_overflowed)
    if e_val is not None and e_val >= threshold - 1e-12:
        eff_early_killed = True
    if log_e_val is not None and log_e_val >= log_threshold - 1e-12:
        eff_early_killed = True

    raw_cluster_ids = data.get("cluster_ids")
    if raw_cluster_ids is not None:
        if isinstance(raw_cluster_ids, (str, bytes)) or not isinstance(raw_cluster_ids, list):
            raise ValueError(f"{cal_path}: cluster_ids must be a JSON list of non-empty strings")
    raw_n_clusters = data.get("n_clusters")
    if raw_n_clusters is not None:
        raw_n_clusters = _validate_strict_int(raw_n_clusters, "n_clusters", min_val=0)

    # Always recompute exact Clopper-Pearson bounds from raw (x, k, delta, p, recall) —
    # NEVER trust untrusted ppv_lower_bound / ppv_at_ub / alpha_def_ub / retirement_eligible booleans!
    cal = evaluate_negative_control_calibration(
        false_ex,
        total_ctrl,
        delta=delta,
        defect_prevalence_given_fail=prior_p,
        recall=recall,
        rounds=rounds,
        early_killed=eff_early_killed,
        e_value=e_val,
        log_e_value=log_e_val,
        cluster_ids=raw_cluster_ids,
        n_clusters=raw_n_clusters,
    )

    too_few_k = cal.total_controls < min_k
    too_few_clusters = cal.n_clusters is not None and cal.n_clusters < min_k
    low_ppv_gate = cal.ppv_at_ub < min_p
    if too_few_k or too_few_clusters or low_ppv_gate:
        reasons: list[str] = []
        if cal.warning_reason:
            reasons.append(cal.warning_reason)
        if too_few_k:
            reasons.append(
                f"INSUFFICIENT_NEGATIVE_CONTROLS_MIN_K: total_controls={cal.total_controls} < {min_k} "
                f"(exact alpha_def_ub={cal.alpha_def_ub:.5f}, PPV@UB={cal.ppv_at_ub:.4f})"
            )
        if too_few_clusters:
            reasons.append(
                f"CLUSTERED_CONTROLS_UNSTRATIFIED: n_clusters={cal.n_clusters} < min_controls={min_k} "
                f"(total_controls={cal.total_controls})"
            )
        if low_ppv_gate:
            reasons.append(
                f"PPV_BELOW_MIN_THRESHOLD: exact PPV@UB={cal.ppv_at_ub:.4f} < {min_p:.2f} "
                f"(exact alpha_def_ub={cal.alpha_def_ub:.5f}, k={cal.total_controls})"
            )
        cal = replace(
            cal,
            calibration_feasible=False if (too_few_k or too_few_clusters) else cal.calibration_feasible,
            clustered_controls_unstratified=True if too_few_clusters else cal.clustered_controls_unstratified,
            low_ppv_warning=True,
            retirement_calibrated=False,
            warning_reason="; ".join(dict.fromkeys(reasons)),
        )
    return cal


def load_persisted_early_kill_monitor(monitor_path: Path | str) -> EarlyKillNegativeControlMonitor | None:
    """Read-only load of persisted `<run_dir>/defense_audits/negative_control_monitor.json` (never writes)."""
    import fcntl

    from .tournament import (
        _assert_regular_or_absent,
        _safe_open_lock_no_follow,
        _safe_read_bytes_no_follow,
        assert_no_symlink_components,
    )

    resolved = assert_no_symlink_components(monitor_path, label="negative_control_monitor")
    if not _assert_regular_or_absent(resolved, label="Defense monitor state"):
        return None
    lock_path = resolved.with_suffix(".lock")
    _assert_regular_or_absent(lock_path, label="Defense monitor lock file")

    def _read() -> EarlyKillNegativeControlMonitor:
        raw_bytes = _safe_read_bytes_no_follow(resolved, label="Defense monitor state")
        data = _strict_rfc8259_loads(raw_bytes.decode("utf-8"), source=str(resolved))
        return EarlyKillNegativeControlMonitor.from_state_dict(data)

    fh = _safe_open_lock_no_follow(lock_path, readonly=True, label="Defense monitor lock file")
    if fh is not None:
        with fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
            try:
                return _read()
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return _read()


def record_persisted_early_kill_observation(
    monitor_path: Path | str,
    *,
    false_exoneration: bool,
    alpha_star: float = DEFAULT_PPV_50_CLIFF,
    delta: float = 0.05,
    prior_p: float | None = None,
    prior_recall: float | None = None,
) -> tuple[EarlyKillNegativeControlMonitor, EarlyKillSnapshot, bool]:
    """Atomically record one negative-control observation under a dedicated flock.

    Returns `(monitor, snapshot, newly_killed)`. Strictly for Early-KILL alerting; NEVER unlocks retirement.
    """
    import fcntl

    from .tournament import (
        _assert_regular_or_absent,
        _safe_open_lock_no_follow,
        _safe_read_bytes_no_follow,
        _safe_write_bytes_no_follow,
        assert_no_symlink_components,
    )

    if not isinstance(false_exoneration, bool):
        raise ValueError(f"false_exoneration must be a bool, got {type(false_exoneration).__name__}")
    raw_path = Path(monitor_path)
    parent = assert_no_symlink_components(raw_path.parent, label="defense_audits")
    parent.mkdir(parents=True, exist_ok=True)
    resolved = assert_no_symlink_components(parent / raw_path.name, label="negative_control_monitor")
    lock_path = resolved.with_suffix(".lock")
    _assert_regular_or_absent(resolved, label="Defense monitor state")
    _assert_regular_or_absent(lock_path, label="Defense monitor lock file")

    fh = _safe_open_lock_no_follow(lock_path, readonly=False, label="Defense monitor lock file")
    assert fh is not None
    with fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            if _assert_regular_or_absent(resolved, label="Defense monitor state"):
                raw_bytes = _safe_read_bytes_no_follow(resolved, label="Defense monitor state")
                data = _strict_rfc8259_loads(raw_bytes.decode("utf-8"), source=str(resolved))
                mon = EarlyKillNegativeControlMonitor.from_state_dict(data)
            elif prior_p is not None or prior_recall is not None:
                mon = EarlyKillNegativeControlMonitor.from_prior(
                    defect_prevalence_given_fail=0.05 if prior_p is None else prior_p,
                    recall=0.90 if prior_recall is None else prior_recall,
                    delta=delta,
                )
            else:
                mon = EarlyKillNegativeControlMonitor(alpha_star=alpha_star, delta=delta)
            was_killed = mon.killed
            snap = mon.observe(false_exoneration)
            serialized = (json.dumps(mon.to_state_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            _safe_write_bytes_no_follow(resolved, serialized, label="Defense monitor state", mode=0o644)
            return mon, snap, (not was_killed and snap.killed)
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def run_host_defense_witness_cmd(
    cmd_template: Sequence[str],
    *,
    node_id: str,
    node_dir: Path,
    run_dir: Path,
    repo_dir: Path,
    verdict: DefenseAuditVerdict,
    plan_path: Path | None = None,
    timeout_s: int = 60,
    scrub_env_keys: Sequence[str] = (),
) -> tuple[DeterministicDefectWitness | None, str]:
    """Run a host-owned deterministic witness verifier in a killable process group (`start_new_session=True`).

    Security invariants:
      - Passes ONLY host-verified read-only context via placeholders/env — NEVER passes or trusts
        LLM-emitted `verdict.raw["deterministic_witness"]`.
      - Strips NUL bytes from env/argv and enforces timeout + unconditional `os.killpg` teardown so
        no orphan grandchildren survive even if the group leader exits early.
      - Strictly validates stdout as RFC-8259 JSON into `DeterministicDefectWitness`
        (`verified_deterministic=True` required; returns `(None, reason)` on non-zero exit,
        timeout, invalid JSON, or unverified witness).
    """
    import os
    import signal
    import subprocess
    import time

    if not cmd_template:
        return None, "NO_HOST_VERIFIER"
    eff_timeout = _validate_strict_int(timeout_s, "timeout_s", min_val=1)
    defect_cls = verdict.defect_class.value if verdict.defect_class is not None else ""

    def _clean(val: str) -> str:
        return val.replace("\x00", "")

    replacements = {
        "{{NODE_ID}}": _clean(node_id),
        "{{NODE_DIR}}": _clean(str(node_dir)),
        "{{RUN_DIR}}": _clean(str(run_dir)),
        "{{REPO_DIR}}": _clean(str(repo_dir)),
        "{{DEFECT_CLASS}}": _clean(defect_cls),
        "{{PLAN_PATH}}": _clean(str(plan_path or "")),
    }
    argv: list[str] = []
    for tok in cmd_template:
        rendered = _clean(str(tok))
        for placeholder, val in replacements.items():
            rendered = rendered.replace(placeholder, val)
        argv.append(rendered)

    env = dict(os.environ)
    for secret_key in scrub_env_keys:
        if secret_key:
            env.pop(secret_key, None)
    env.update(
        {
            "FAST_AGENT_WITNESS_NODE_ID": _clean(node_id),
            "FAST_AGENT_WITNESS_NODE_DIR": _clean(str(node_dir)),
            "FAST_AGENT_WITNESS_RUN_DIR": _clean(str(run_dir)),
            "FAST_AGENT_WITNESS_REPO_DIR": _clean(str(repo_dir)),
            "FAST_AGENT_WITNESS_DEFECT_CLASS": _clean(defect_cls),
            "FAST_AGENT_WITNESS_SUMMARY": _clean(verdict.summary),
            "FAST_AGENT_WITNESS_ANCHORS_JSON": _clean(
                json.dumps(list(verdict.inspection_anchors), ensure_ascii=False)
            ),
            "FAST_AGENT_WITNESS_PLAN_PATH": _clean(str(plan_path or "")),
        }
    )

    def _pg_alive(pgid: int) -> bool:
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    def _kill_pg(proc: subprocess.Popen[str], pgid: int) -> None:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
            return
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=0.05)
                except subprocess.TimeoutExpired:
                    pass
            if not _pg_alive(pgid):
                break
            time.sleep(0.05)
        if _pg_alive(pgid):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass

    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(repo_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except (OSError, ValueError):
        return None, "HOST_VERIFICATION_FAILED"

    pgid = proc.pid
    try:
        stdout, _stderr = proc.communicate(timeout=eff_timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        _kill_pg(proc, pgid)
        return None, "HOST_VERIFICATION_FAILED"
    finally:
        # Unconditionally tear down the entire process group (even if the leader exited early
        # while leaving background grandchildren alive).
        _kill_pg(proc, pgid)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    if rc != 0:
        return None, "HOST_VERIFICATION_FAILED"
    raw_out = (stdout or "").strip()
    if not raw_out:
        return None, "HOST_VERIFICATION_FAILED"
    try:
        parsed = _strict_rfc8259_loads(raw_out, source="defense_witness_cmd stdout")
    except ValueError:
        return None, "HOST_VERIFICATION_FAILED"
    if not isinstance(parsed, dict):
        return None, "HOST_VERIFICATION_FAILED"
    witness, err = parse_deterministic_witness(parsed)
    if witness is None or err is not None:
        return None, "HOST_VERIFICATION_FAILED"
    return witness, "HOST_VERIFIED"
