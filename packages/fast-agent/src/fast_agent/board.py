"""Channel-scoped, append-only peer-to-peer message board (`board.jsonl`).

Enforces read AND write epistemic barriers between execution lanes, blind reviewers,
variant siblings, and holdout evaluators while letting in-flight lanes share discoveries
passively (between turns) or urgently (`interrupt=True`, via mid-turn checkpoint + resume).
"""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
import re
import threading
from typing import Any

from .beacons import atomic_write_text, utc_now_iso

__all__ = [
    "BoardPost",
    "BoardStore",
    "allowed_channels",
    "allowed_write_channels",
    "format_board_delta",
]

_CHANNEL_RE = re.compile(r"^#[a-zA-Z0-9_:-]{1,64}$")


@dataclass(frozen=True)
class BoardPost:
    """Single immutable message on `<run_dir>/board.jsonl`."""

    id: int
    ts: str
    lane: str
    node: str
    role: str
    channel: str
    kind: str
    text: str
    interrupt: bool = False
    refs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "ts": self.ts,
            "lane": self.lane,
            "node": self.node,
            "role": self.role,
            "channel": self.channel,
            "kind": self.kind,
            "text": self.text,
            "interrupt": self.interrupt,
            "refs": list(self.refs),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoardPost:
        return cls(
            id=int(data["id"]),
            ts=str(data.get("ts") or ""),
            lane=str(data.get("lane") or ""),
            node=str(data.get("node") or ""),
            role=str(data.get("role") or ""),
            channel=str(data.get("channel") or "#shared"),
            kind=str(data.get("kind") or "NOTE"),
            text=str(data.get("text") or ""),
            interrupt=bool(data.get("interrupt", False)),
            refs=tuple(str(x) for x in (data.get("refs") or ())),
        )


def allowed_channels(lane_id: str, role: str, *, variant_id: str | None = None) -> frozenset[str]:
    """Host-enforced read channel visibility preserving blind review, T5 confirm, T5-Reverse defense audit, and sibling isolation."""
    r = role.strip().lower()
    if r in {"confirm", "defense_audit"}:
        # Unanchored T5 Fresh Critic and T5-Reverse Defense Critic have zero board visibility.
        return frozenset()
    if r in {"review", "recheck"}:
        return frozenset({"#review"})
    if r in {"holdout", "adjudicate"}:
        return frozenset({"#holdout"})
    if r == "steal":
        return frozenset({"#shared", "#review", f"#lane:{lane_id}"})
    if variant_id:
        return frozenset({"#shared", f"#variant:{variant_id}"})
    return frozenset({"#shared", f"#lane:{lane_id}"})


def allowed_write_channels(lane_id: str, role: str, *, variant_id: str | None = None) -> frozenset[str] | None:
    """Host-enforced write channel ACL. Returns `None` for unrestricted `operator` role."""
    r = role.strip().lower()
    if r == "operator":
        return None
    if r in {"confirm", "defense_audit"}:
        return frozenset()
    if r in {"review", "recheck"}:
        return frozenset({"#review"})
    if r in {"holdout", "adjudicate"}:
        return frozenset({"#holdout"})
    if r == "steal":
        return frozenset({"#shared", f"#lane:{lane_id}"})
    if variant_id:
        return frozenset({"#shared", f"#variant:{variant_id}"})
    return frozenset({"#shared", f"#lane:{lane_id}"})


def format_board_delta(posts: list[BoardPost], *, max_chars: int = 4000) -> str:
    """Format unseen board posts into a compact prompt block."""
    if not posts:
        return ""
    lines = ["## Live Board Updates (since your last turn)"]
    for p in posts:
        flag = " [URGENT]" if p.interrupt else ""
        ref_s = f" refs={list(p.refs)}" if p.refs else ""
        lines.append(f"- `#{p.id}` [{p.channel}] `{p.kind}`{flag} ({p.lane}/{p.node}/{p.role}): {p.text}{ref_s}")
    body = "\n".join(lines)
    if len(body) > max_chars:
        body = body[: max_chars - 20].rstrip() + "\n... (truncated)"
    return body + "\n"


class BoardStore:
    """Flock-serialized append-only NDJSON board + per-session read cursors with stat-cached polling."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.board_path = run_dir / "board.jsonl"
        self.cursors_path = run_dir / "board_cursors.json"
        self._lock_path = run_dir / "board.lock"
        self._cache_lock = threading.Lock()
        self._cached_sig: tuple[int, int] | None = None
        self._cached_posts: list[BoardPost] = []

    def _with_lock(self, fn: Any) -> Any:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with self._lock_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                return fn()
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _read_all_unlocked(self) -> list[BoardPost]:
        if not self.board_path.is_file():
            return []
        posts: list[BoardPost] = []
        for line in self.board_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                if isinstance(raw, dict) and "id" in raw:
                    posts.append(BoardPost.from_dict(raw))
            except (ValueError, KeyError, TypeError):
                continue
        return posts

    def _read_cursors_unlocked(self) -> dict[str, int]:
        if not self.cursors_path.is_file():
            return {}
        try:
            raw = json.loads(self.cursors_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {str(k): int(v) for k, v in raw.items()}
        except (OSError, ValueError, TypeError):
            pass
        return {}

    def post(
        self,
        *,
        lane: str,
        node: str,
        role: str,
        channel: str,
        text: str,
        kind: str = "NOTE",
        interrupt: bool = False,
        refs: tuple[str, ...] = (),
        variant_id: str | None = None,
    ) -> BoardPost:
        if not _CHANNEL_RE.match(channel):
            raise ValueError(f"Invalid board channel {channel!r}; expected '#name'")
        writable = allowed_write_channels(lane, role, variant_id=variant_id)
        if writable is not None and channel not in writable:
            raise PermissionError(f"Role {role!r} on lane {lane!r} may not post to {channel!r} (allowed: {sorted(writable)})")

        def _append() -> BoardPost:
            existing = self._read_all_unlocked()
            next_id = (existing[-1].id + 1) if existing else 1
            entry = BoardPost(
                id=next_id,
                ts=utc_now_iso(),
                lane=lane,
                node=node,
                role=role,
                channel=channel,
                kind=kind.strip().upper() or "NOTE",
                text=text.strip(),
                interrupt=bool(interrupt),
                refs=tuple(refs),
            )
            with self.board_path.open("a", encoding="utf-8") as bf:
                bf.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
                bf.flush()
            return entry

        result = self._with_lock(_append)
        with self._cache_lock:
            self._cached_sig = None
        return result

    def list_posts(self, *, channel: str | None = None, since_id: int = 0) -> list[BoardPost]:
        def _read() -> list[BoardPost]:
            posts = [p for p in self._read_all_unlocked() if p.id > since_id]
            if channel is not None:
                posts = [p for p in posts if p.channel == channel]
            return posts

        return self._with_lock(_read)

    def read_delta(
        self,
        lane_id: str,
        role: str,
        *,
        advance_cursor: bool = True,
        variant_id: str | None = None,
    ) -> list[BoardPost]:
        allowed = allowed_channels(lane_id, role, variant_id=variant_id)
        if not allowed:
            return []
        cursor_key = f"{lane_id}:{role}" + (f":{variant_id}" if variant_id else "")

        def _delta() -> list[BoardPost]:
            cursors = self._read_cursors_unlocked()
            last_id = cursors.get(cursor_key, 0)
            posts = self._read_all_unlocked()
            visible = [p for p in posts if p.id > last_id and p.channel in allowed]
            if advance_cursor and posts:
                cursors[cursor_key] = posts[-1].id
                atomic_write_text(self.cursors_path, json.dumps(cursors, indent=2, sort_keys=True) + "\n")
            return visible

        return self._with_lock(_delta)

    def has_interrupt(
        self,
        lane_id: str,
        role: str,
        *,
        variant_id: str | None = None,
        ignore_self_node: str | None = None,
    ) -> BoardPost | None:
        """Fast stat-cached check for unseen interrupt posts visible to `(lane_id, role)`."""
        allowed = allowed_channels(lane_id, role, variant_id=variant_id)
        if not allowed:
            return None
        try:
            st = self.board_path.stat()
            sig = (st.st_size, st.st_mtime_ns)
        except OSError:
            return None
        with self._cache_lock:
            if self._cached_sig != sig:
                self._cached_posts = self._with_lock(self._read_all_unlocked)
                self._cached_sig = sig
            posts = self._cached_posts
        if not any(p.interrupt for p in posts):
            return None
        cursor_key = f"{lane_id}:{role}" + (f":{variant_id}" if variant_id else "")
        last_id = self._read_cursors_unlocked().get(cursor_key, 0)
        for p in reversed(posts):
            if p.id <= last_id:
                break
            if p.interrupt and p.channel in allowed and (ignore_self_node is None or p.node != ignore_self_node):
                return p
        return None
