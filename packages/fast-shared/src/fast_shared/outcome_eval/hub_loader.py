"""Pinned assets and intent labels used by decision models."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping
import urllib.parse
import urllib.request


DEFAULT_CACHE_DIR = Path.home() / ".cache/fast-silicon/outcome-benchmarks"


DEFAULT_LOCK_FILENAME = "outcome_benchmarks.lock.json"


ALLOWED_CODING_LICENSES: frozenset[str] = frozenset(
    {"apache-2.0", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "isc", "mit"}
)


CLINC150_DOMAINS: dict[str, tuple[str, ...]] = {
    "banking": (
        "account_blocked",
        "balance",
        "bill_balance",
        "bill_due",
        "freeze_account",
        "interest_rate",
        "min_payment",
        "order_checks",
        "pay_bill",
        "pin_change",
        "report_fraud",
        "routing",
        "spending_history",
        "transactions",
        "transfer",
    ),
    "credit_cards": (
        "application_status",
        "apr",
        "card_declined",
        "credit_limit",
        "credit_limit_change",
        "credit_score",
        "damaged_card",
        "expiration_date",
        "improve_credit_score",
        "international_fees",
        "new_card",
        "redeem_rewards",
        "replacement_card_duration",
        "report_lost_card",
        "rewards_balance",
    ),
    "kitchen_and_dining": (
        "accept_reservations",
        "calories",
        "cancel_reservation",
        "confirm_reservation",
        "cook_time",
        "food_last",
        "how_busy",
        "ingredient_substitution",
        "ingredients_list",
        "meal_suggestion",
        "nutrition_info",
        "recipe",
        "restaurant_reservation",
        "restaurant_reviews",
        "restaurant_suggestion",
    ),
    "home": (
        "calendar",
        "calendar_update",
        "next_song",
        "order",
        "order_status",
        "play_music",
        "reminder",
        "reminder_update",
        "shopping_list",
        "shopping_list_update",
        "smart_home",
        "todo_list",
        "todo_list_update",
        "update_playlist",
        "what_song",
    ),
    "auto_and_commute": (
        "current_location",
        "directions",
        "distance",
        "gas",
        "gas_type",
        "jump_start",
        "last_maintenance",
        "mpg",
        "oil_change_how",
        "oil_change_when",
        "schedule_maintenance",
        "tire_change",
        "tire_pressure",
        "traffic",
        "uber",
    ),
    "travel": (
        "book_flight",
        "book_hotel",
        "car_rental",
        "carry_on",
        "exchange_rate",
        "flight_status",
        "international_visa",
        "lost_luggage",
        "plug_type",
        "timezone",
        "translate",
        "travel_alert",
        "travel_notification",
        "travel_suggestion",
        "vaccines",
    ),
    "utility": (
        "alarm",
        "calculator",
        "date",
        "definition",
        "find_phone",
        "flip_coin",
        "make_call",
        "measurement_conversion",
        "roll_dice",
        "share_location",
        "spelling",
        "text",
        "time",
        "timer",
        "weather",
    ),
    "work": (
        "direct_deposit",
        "income",
        "insurance",
        "insurance_change",
        "meeting_schedule",
        "next_holiday",
        "payday",
        "pto_balance",
        "pto_request",
        "pto_request_status",
        "pto_used",
        "rollover_401k",
        "schedule_meeting",
        "taxes",
        "w2",
    ),
    "small_talk": (
        "are_you_a_bot",
        "do_you_have_pets",
        "fun_fact",
        "goodbye",
        "greeting",
        "how_old_are_you",
        "meaning_of_life",
        "tell_joke",
        "thank_you",
        "what_are_your_hobbies",
        "what_can_i_ask_you",
        "what_is_your_name",
        "where_are_you_from",
        "who_do_you_work_for",
        "who_made_you",
    ),
    "meta": (
        "cancel",
        "change_accent",
        "change_ai_name",
        "change_language",
        "change_speed",
        "change_user_name",
        "change_volume",
        "maybe",
        "no",
        "repeat",
        "reset_settings",
        "sync_device",
        "user_name",
        "whisper_mode",
        "yes",
    ),
}


def resolve_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve local staging directory for pinned outcome benchmark datasets."""
    raw = cache_dir or os.environ.get("FAST_SILICON_OUTCOME_CACHE") or DEFAULT_CACHE_DIR
    return Path(raw).expanduser().resolve()


def resolve_lockfile_path(lock_path: str | Path | None = None) -> Path:
    """Resolve an external lockfile from ``lock_path``, ``FAST_SILICON_OUTCOME_LOCKFILE``, or cwd.

    This runtime distribution does not bundle a benchmark lockfile; callers without a
    lockfile should pass ``lock={...}`` inline to ``download_pinned_file()``.
    """
    if lock_path is not None:
        p = Path(lock_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Outcome benchmark lockfile not found: {p}")
        return p
    env_p = os.environ.get("FAST_SILICON_OUTCOME_LOCKFILE")
    if env_p:
        p = Path(env_p).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"FAST_SILICON_OUTCOME_LOCKFILE does not exist: {p}")
    local = Path.cwd() / DEFAULT_LOCK_FILENAME
    if local.is_file():
        return local
    raise FileNotFoundError(
        "No bundled benchmark lockfile is shipped in this runtime; pass lock={...} inline, "
        "pass lock_path explicitly, or set FAST_SILICON_OUTCOME_LOCKFILE."
    )


def load_lockfile(lock_path: str | Path | None = None) -> tuple[dict[str, Any], str]:
    """Load lockfile JSON and return ``(lock_dict, lockfile_sha256)``."""
    p = resolve_lockfile_path(lock_path)
    raw_bytes = p.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict) or "datasets" not in data:
        raise ValueError(f"Malformed outcome benchmark lockfile: {p}")
    return data, digest


def compute_file_sha256(path: str | Path) -> str:
    """Stream SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_pinned_file(
    dataset_key: str,
    filename: str,
    *,
    lock: Mapping[str, Any] | None = None,
    lock_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    verify_checksum: bool = True,
    repo_type: str = "dataset",
) -> Path:
    """Download/resolve a single pinned file from HuggingFace Hub into ``cache_dir/<dataset_key>/<filename>``."""
    if lock is None:
        lock, _ = load_lockfile(lock_path)
    ds = lock["datasets"][dataset_key]
    if ds.get("gated", False):
        raise PermissionError(f"Refusing gated dataset {dataset_key!r}")

    # Hard license safety checks on excluded subsets before any network call.
    fn_low = filename.lower()
    if dataset_key == "legalbench_rag" and ("maud" in fn_low.split("/") or fn_low.endswith("maud.json")):
        raise ValueError("Refusing excluded LegalBench-RAG subset 'maud' (unverified upstream license)")
    if dataset_key == "longembed" and "summ_screen_fd" in fn_low:
        raise ValueError("Refusing excluded LongEmbed subset 'summ_screen_fd' (CC-BY-SA-4.0)")
    if dataset_key in ("mbpp", "humaneval_plus"):
        _require_allowed_coding_license(dataset_key, ds)

    base_cache = resolve_cache_dir(cache_dir)
    dest_root = base_cache / dataset_key
    local_candidate = dest_root / filename

    pinned_meta = ds.get("pinned_files", {}).get(filename, {})
    expected_sha = pinned_meta.get("sha256")

    if local_candidate.is_file():
        if verify_checksum and expected_sha:
            actual = compute_file_sha256(local_candidate)
            if actual != expected_sha:
                raise ValueError(
                    f"Checksum mismatch for cached {dataset_key}/{filename}: got {actual}, expected {expected_sha}"
                )
        return local_candidate

    if str(ds.get("source") or "").strip().lower() == "github":
        if local_files_only:
            raise FileNotFoundError(
                f"Offline mode enabled and GitHub pinned file missing from cache: {local_candidate}"
            )
        raw_url = (
            f"https://raw.githubusercontent.com/{ds['repo_id']}/{ds['revision']}/"
            f"{urllib.parse.quote(filename.lstrip('/'), safe='/')}"
        )
        local_candidate.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = local_candidate.with_name(f".{local_candidate.name}.tmp.{os.getpid()}")
        req = urllib.request.Request(raw_url, headers={"User-Agent": "fast-silicon-outcome-eval/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out_fp:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out_fp.write(chunk)
            if verify_checksum and expected_sha:
                actual = compute_file_sha256(tmp_path)
                if actual != expected_sha:
                    tmp_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"Checksum mismatch for downloaded {dataset_key}/{filename}: got {actual}, expected {expected_sha}"
                    )
            tmp_path.replace(local_candidate)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        downloaded = local_candidate
    else:
        from huggingface_hub import hf_hub_download

        dest_root.mkdir(parents=True, exist_ok=True)
        model_options = {"token": False, "user_agent": "fast-silicon/1.0"} if repo_type == "model" else {}
        downloaded = Path(
            hf_hub_download(
                repo_id=str(ds["repo_id"]),
                filename=filename,
                repo_type=repo_type,
                revision=str(ds["revision"]),
                local_dir=str(dest_root),
                local_files_only=local_files_only,
                **model_options,
            )
        )
        if verify_checksum and expected_sha:
            actual = compute_file_sha256(downloaded)
            if actual != expected_sha:
                downloaded.unlink(missing_ok=True)
                raise ValueError(
                    f"Checksum mismatch for downloaded {dataset_key}/{filename}: got {actual}, expected {expected_sha}"
                )
    return downloaded


def _require_allowed_coding_license(dataset_key: str, ds: Mapping[str, Any]) -> None:
    """Enforce permissive license allowlist for coding benchmarks before any network/file access."""
    lic = str(ds.get("license") or "").strip().lower()
    if lic not in ALLOWED_CODING_LICENSES:
        raise ValueError(
            f"Refusing coding dataset {dataset_key!r} with unapproved license {ds.get('license')!r}; "
            f"allowed={sorted(ALLOWED_CODING_LICENSES)}"
        )
