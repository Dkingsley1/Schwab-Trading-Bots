"""Check retained JSONL prefixes and measure backlog pace without changing any data.

Callers own file custody, the writer lease and SQL readback. A prefix match
is a candidate for replay, never evidence of a primary insert.
"""

from datetime import datetime, timezone
from math import ceil
import re

OWNERS = ("crypto_trading", "crypto_governance", "crypto_shadow_attribution")
MIB = 1024**2


def claims(root, plan, states, today, *, channel):
    """Validate the recorded identity, boundary and SHA-256 for every source owner."""
    result = {}
    for row in plan["files"]:
        rel = row["source_rel"]
        match = channel.fullmatch(rel)
        if not match or match[1] >= today:
            continue
        for owner in OWNERS:
            if rel not in states[owner]:
                continue
            state = states[owner][rel]
            receipt = state.get("sql_prefix_receipt") or {}
            offset, lines = state.get("last_offset_bytes"), state.get("last_line")
            digest = receipt.get("observed_prefix_sha256")
            identity = state.get("source_file_identity")
            valid = (
                type(lines) is int
                and lines > 0
                and type(offset) is int
                and 0 < offset <= 5 * 1024**3
                and identity in (str(root / rel), f"{root / rel}#inode={state.get('file_inode')}")
                and receipt.get("schema_version") == 1
                and receipt.get("source_file_identity") == identity
                and receipt.get("last_offset_bytes") == offset
                and receipt.get("last_line") == receipt.get("verified_sql_records") == lines
                and isinstance(digest, str)
                and re.fullmatch("[0-9a-f]{64}", digest)
            )
            item = result.setdefault(rel, {"pending_estimate": row["lines"], "claims": {}})
            item["claims"][owner] = dict(
                offset=offset,
                lines=lines,
                expected=digest,
                status="pending" if valid else "invalid_receipt",
            )
    return result


def compare(stream, owners, check):
    """Read each interval once using a stream that updates its sha digest on read."""
    if any(
        type(c.get("offset")) is not int or not 0 < c["offset"] <= 5 * 1024**3
        for c in owners.values()
        if c.get("status") == "pending"
    ):
        raise ValueError("invalid_prefix_offset")
    offsets = sorted({r["offset"] for r in owners.values() if r["status"] == "pending"})
    consumed = lines = 0
    findings = {}
    for offset in offsets:
        while consumed < offset:
            check()
            block = stream.read(min(MIB, offset - consumed))
            if not block:
                raise ValueError("source_short")
            consumed += len(block)
            lines += block.count(b"\n")
        digest = stream.sha.hexdigest()
        for owner, claim in owners.items():
            if claim["status"] == "pending" and claim["offset"] == offset:
                match = block.endswith(b"\n") and lines == claim["lines"] and digest == claim["expected"]
                findings[owner] = dict(
                    status="prefix_matched" if match else "prefix_mismatch",
                    observed_lines=lines,
                    observed_sha256=digest,
                )
    return consumed, findings


def replay_candidates(
    root, states, fingerprints, other_claims, now, *, proof, channel, control_source, control_owners
):
    """The proof identifies candidates only. Never inherit an absent shard's cursor."""
    try:
        files = proof["files"]
        if (
            proof["status"] != "prefixes_matched"
            or proof["primary_credit"] is not False
            or proof["checkpoint_hashes"] != fingerprints
            or set(states) != set(OWNERS)
            or not 0
            <= (now - datetime.fromisoformat(proof["timestamp_utc"])).total_seconds()
            <= 7 * 86400
            or type(files) is not dict
            or not 0 < len(files) <= 256
        ):
            return {}
        plan = {"files": [{"source_rel": rel, "lines": 0} for rel in files]}
        live = claims(root, plan, states, now.strftime("%Y%m%d"), channel=channel)
        selected = {}
        for rel, item in live.items():
            if rel.startswith("governance/channels/decision/"):
                required = {"crypto_trading"}
            elif control_source.fullmatch(rel):
                required = set(control_owners)
            else:
                continue
            row = files[rel]
            owners = item["claims"]
            if (
                rel in other_claims
                or set(owners) != required
                or set(row["claims"]) != required
                or type(row["primary_index_rows"]) is not int
                or row["primary_index_rows"] != 0
            ):
                continue
            if all(
                c["status"] == "pending"
                and row["claims"][name]
                == dict(
                    c, status="prefix_matched", observed_lines=c["lines"], observed_sha256=c["expected"]
                )
                for name, c in owners.items()
            ):
                selected[rel] = owners
        return selected
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, AttributeError, OverflowError):
        return {}


COUNT_FIELDS = (
    "timestamp_utc",
    "measurement_scope",
    "paper_generation_id",
    "paper_log_identity",
    "excluded_legacy_checkpoint_sources",
    "discovery_revision",
    "count_revision",
    "available_file_selection_complete",
    "global_backlog_complete",
    "historical_trade_backlog_count",
    "pending_lines_total",
    "pending_lines",
    "pending_lines_deferred",
    "paper_entry_authority",
)


def validated_measurement(evidence, now):
    """Validate a scoped observation and retain only the fields used to compare counts."""
    if not evidence.get("timestamp_utc"):
        raise ValueError(evidence.get("reason") or "count_receipt_unavailable")
    current = {k: evidence[k] for k in COUNT_FIELDS if k in evidence}
    stamp = datetime.fromisoformat(current["timestamp_utc"])
    if (
        not stamp.tzinfo
        or not 0 <= (now - stamp).total_seconds() <= 300
        or current.get("measurement_scope") != "forward_paper_current_backlog_v1"
        or not all(
            current.get(k)
            for k in ("paper_generation_id", "paper_log_identity", "excluded_legacy_checkpoint_sources")
        )
        or current.get("available_file_selection_complete") is not True
        or current.get("global_backlog_complete") is not False
        or current.get("paper_entry_authority") is not False
        or current.get("historical_trade_backlog_count", -1) is not None
        or any(
            type(current.get(k)) is not int or current[k] < 0
            for k in ("pending_lines", "pending_lines_total", "pending_lines_deferred")
        )
        or current["pending_lines_total"] != current["pending_lines"] + current["pending_lines_deferred"]
    ):
        raise ValueError("incomplete_or_stale_master_count")
    return current


def net_progress(previous, current):
    """Measure net change between compatible observations, including new arrivals."""
    fields = (
        "measurement_scope",
        "paper_generation_id",
        "paper_log_identity",
        "excluded_legacy_checkpoint_sources",
    )
    if (
        not all(type(item) is dict for item in (previous, current))
        or current.get("measurement_scope") != "forward_paper_current_backlog_v1"
        or previous.get("discovery_revision") != current.get("discovery_revision")
        or previous.get("count_revision") != current.get("count_revision")
        or any(not current.get(k) or previous.get(k) != current[k] for k in fields)
    ):
        return None
    for item in (previous, current):
        if (
            item.get("available_file_selection_complete") is not True
            or item.get("global_backlog_complete") is not False
            or item.get("historical_trade_backlog_count") is not None
            or any(
                type(item.get(k)) is not int or item[k] < 0
                for k in ("pending_lines_total", "pending_lines", "pending_lines_deferred")
            )
            or item["pending_lines_total"] != item["pending_lines"] + item["pending_lines_deferred"]
        ):
            return None
    try:
        start, end = [datetime.fromisoformat(item["timestamp_utc"]) for item in (previous, current)]
        seconds = (end - start).total_seconds()
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not (start.tzinfo and end.tzinfo and 0 < seconds <= 86400):
        return None
    delta = previous["pending_lines_total"] - current["pending_lines_total"]
    return dict(
        previous_measured_at=previous["timestamp_utc"],
        measured_at=current["timestamp_utc"],
        previous_pending_lines=previous["pending_lines_total"],
        net_lines_removed=delta,
        net_lines_removed_per_hour=round(delta * 3600 / seconds, 1),
        queue_shrinking=delta > 0,
        scope="available_sources_only",
        completion_credit=False,
    )


def pace(evidence, now, deadline):
    """Give a planning rate on old measurements, never a current balance or clearance."""
    left = (deadline - now).total_seconds()
    result = dict(
        target_utc=deadline.isoformat(),
        timestamp_utc=now.isoformat(),
        seconds_remaining=max(0, int(left)),
        scope="available_sources_only",
        status="recount_required" if left > 0 else "deadline_unverified",
        global_backlog_complete=False,
        paper_entry_authority=False,
        completion_credit=False,
        current_pending_lines=None,
    )
    try:
        stamp = datetime.fromisoformat(evidence["timestamp_utc"])
        if stamp > now:
            return result
        # Validate the original count at its own time. Freshness is checked below.
        observation = validated_measurement(evidence, stamp)
        count = observation["pending_lines_total"]
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return result
    age = (now - stamp).total_seconds()
    result.update(
        last_measured_at=stamp.isoformat(),
        last_pending_lines=count,
        count_age_seconds=round(age, 1),
        count_coverage=evidence.get("count_coverage"),
    )
    if left > 0 and count:
        result["planning_net_lines_per_hour"] = ceil(count * 3600 / left)
    if age > 300:
        return result
    result["current_pending_lines"] = count
    if left <= 0:
        if stamp >= deadline and count > 0:
            result["status"] = "deadline_pending"
        return result
    if count == 0:
        result["status"] = "available_zero_history_unverified"
        return result
    result["status"] = "pace_unverified"
    trend = evidence.get("net_progress")
    try:
        start = datetime.fromisoformat(trend["previous_measured_at"])
        elapsed = (stamp - start).total_seconds()
        delta = trend["net_lines_removed"]
        previous = trend["previous_pending_lines"]
        if (
            trend.get("scope") != "available_sources_only"
            or trend.get("completion_credit") is not False
            or trend.get("measured_at") != evidence["timestamp_utc"]
            or type(delta) is not int
            or type(previous) is not int
            or previous < 0
            or previous - count != delta
            or not 60 <= elapsed <= 86400
        ):
            return result
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return result
    result.update(
        measured_net_lines_per_hour=round(delta * 3600 / elapsed, 1),
        status="on_pace" if delta * left >= count * elapsed else "behind_pace",
    )
    return result


def main():
    """Read a scoped count as JSON on standard input and report only aggregate progress."""
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deadline",
        type=datetime.fromisoformat,
        required=True,
        help="ISO 8601 deadline with a UTC offset",
    )
    args = parser.parse_args()
    if args.deadline.tzinfo is None:
        parser.error("deadline needs an explicit timezone")
    raw = sys.stdin.buffer.read(8 * MIB + 1)
    if len(raw) > 8 * MIB:
        parser.error("measurement exceeds the 8 MiB input limit")
    try:
        evidence = json.loads(raw)
    except (ValueError, RecursionError):
        parser.error("expected one JSON measurement on standard input")
    report = pace(evidence, datetime.now(timezone.utc), args.deadline)
    report.pop("count_coverage", None)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["current_pending_lines"] is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
