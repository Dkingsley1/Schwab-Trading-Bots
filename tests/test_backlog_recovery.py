"""Offline tests with synthetic data only."""

from datetime import datetime, timezone, timedelta
import hashlib
import io
import json
import re
import subprocess
import sys

import pytest

from core import backlog_recovery as probe

CONTROL = re.compile(r"governance/shadow_crypto/master_control_(20[0-9]{6})\.jsonl")
OWNERS = ("crypto_governance", "crypto_shadow_attribution")


class Stream(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.sha = hashlib.sha256()

    def read(self, size):
        assert 0 < size <= probe.MIB
        part = super().read(size)
        self.sha.update(part)
        return part


def claim(data, count):
    return dict(
        status="pending", lines=count, offset=len(data), expected=hashlib.sha256(data).hexdigest()
    )


def test_one_pass_validates_each_boundary_without_crediting_equal_counts():
    part = b"a" * probe.MIB + b"\n"
    data = part + b"b\n"
    source = Stream(data)
    verified, result = probe.compare(
        source,
        {
            "early": claim(part, 1),
            "late": claim(data, 2),
            "wrong_hash": claim(part + b"c\n", 2),
            "short": claim(data[:-1], 1),
            "bad_count": claim(data, 3),
            "invalid": {"status": "invalid_receipt"},
        },
        lambda: None,
    )
    assert verified == source.tell() == len(data)
    assert {key for key, row in result.items() if row["status"] == "prefix_matched"} == {"early", "late"}
    assert "invalid" not in result


def test_truncated_source_does_not_publish_partial_progress():
    owners = {"early": claim(b"x\n", 1), "late": claim(b"x\ny\n", 2)}
    with pytest.raises(ValueError, match="source_short"):
        probe.compare(Stream(b"x\n"), owners, lambda: None)
    assert all(c["status"] == "pending" for c in owners.values())


def test_overlap_only_counts_closed_enrolled_source_once(tmp_path):
    rel = "governance/shadow_crypto/master_control_20261010.jsonl"
    today = rel.replace("1010", "1011")
    state = dict(source_file_identity=str(tmp_path / rel), last_offset_bytes=3, last_line=1)
    receipt = dict(state, schema_version=1, verified_sql_records=1, observed_prefix_sha256="a" * 64)
    good = dict(state, sql_prefix_receipt=receipt)
    plan = {"files": [dict(source_rel=name, lines=20) for name in [rel, today, "../wrong"]]}
    states = {owner: {rel: good, today: good} for owner in probe.OWNERS}
    states[probe.OWNERS[0]][rel] = dict(good, last_line=2)
    result = probe.claims(tmp_path, plan, states, "20261011", channel=CONTROL)
    assert list(result) == [rel]
    assert result[rel]["pending_estimate"] == 20
    assert [c["status"] for c in result[rel]["claims"].values()] == [
        "invalid_receipt",
        "pending",
        "pending",
    ]


def test_closed_replay_requires_exact_current_owners_and_empty_primary(tmp_path):
    now = datetime(2026, 12, 27, tzinfo=timezone.utc)
    rel = "governance/shadow_crypto/master_control_20261010.jsonl"
    fingerprint = {owner: "a" * 64 for owner in probe.OWNERS}
    states = {owner: {} for owner in probe.OWNERS}
    for name in OWNERS:
        state = dict(source_file_identity=str(tmp_path / rel), last_offset_bytes=2, last_line=1)
        states[name][rel] = dict(
            state,
            sql_prefix_receipt=dict(
                state, schema_version=1, verified_sql_records=1, observed_prefix_sha256="a" * 64
            ),
        )
    claims = {
        name: dict(
            offset=2,
            lines=1,
            expected="a" * 64,
            observed_lines=1,
            observed_sha256="a" * 64,
            status="prefix_matched",
        )
        for name in OWNERS
    }
    row = dict(primary_index_rows=0, claims=claims)
    proof = dict(
        timestamp_utc=now.isoformat(),
        status="prefixes_matched",
        checkpoint_hashes=fingerprint,
        primary_credit=False,
        files={rel: row},
    )

    def leads(other=(), hashes=fingerprint):
        return probe.replay_candidates(
            tmp_path,
            states,
            hashes,
            other,
            now,
            proof=proof,
            channel=CONTROL,
            control_source=CONTROL,
            control_owners=OWNERS,
        )

    assert set(leads()[rel]) == set(OWNERS)
    assert not leads({rel})
    proof["timestamp_utc"] = (now - timedelta(days=8)).isoformat()
    assert not leads()
    proof["timestamp_utc"] = (now + timedelta(seconds=1)).isoformat()
    assert not leads()
    proof["timestamp_utc"] = now.isoformat()
    proof["primary_credit"] = True
    assert not leads()
    proof["primary_credit"] = False
    assert not leads(hashes=dict(fingerprint, crypto_trading="b" * 64))
    row["primary_index_rows"] = 1
    assert not leads()
    row["primary_index_rows"] = 0
    claims["crypto_governance"]["observed_lines"] = 2
    assert not leads()
    claims["crypto_governance"]["observed_lines"] = 1
    states["crypto_governance"].clear()
    assert not leads()


def sample(count, minutes):
    return dict(
        timestamp_utc=(
            datetime(2026, 12, 27, tzinfo=timezone.utc) + timedelta(minutes=minutes)
        ).isoformat(),
        measurement_scope="forward_paper_current_backlog_v1",
        paper_generation_id="one",
        paper_log_identity=[1, 2],
        excluded_legacy_checkpoint_sources=["old"],
        discovery_revision="d",
        count_revision="v",
        global_backlog_complete=False,
        available_file_selection_complete=True,
        historical_trade_backlog_count=None,
        pending_lines_total=count,
        pending_lines=count,
        pending_lines_deferred=0,
        paper_entry_authority=False,
    )


def test_target_rate_includes_new_arrivals_and_never_credits_stale_zero():
    from core.backlog_recovery import pace

    item = sample(1000, 60)
    now = datetime.fromisoformat(item["timestamp_utc"])
    deadline = now + timedelta(hours=2)
    for before, state in [(1500, "on_pace"), (1499, "behind_pace"), (900, "behind_pace")]:
        item["net_progress"] = probe.net_progress(sample(before, 0), item)
        result = pace(item, now, deadline)
        assert result["planning_net_lines_per_hour"] == 500
        assert result["status"] == state and result["measured_net_lines_per_hour"] == before - 1000
    item["net_progress"]["net_lines_removed"] = 88000
    assert pace(item, now, deadline)["status"] == "pace_unverified"
    stale = pace(item, now + timedelta(hours=1), deadline)
    assert stale["current_pending_lines"] is None
    assert stale["last_pending_lines"] == stale["planning_net_lines_per_hour"] == 1000
    assert pace(sample(0, 60), now, deadline)["status"] == "available_zero_history_unverified"
    assert pace(sample(0, 60), deadline, deadline)["status"] == "deadline_unverified"
    assert pace(sample(10, 180), deadline, deadline)["status"] == "deadline_pending"
    for bad in (sample(10, 61), dict(item, pending_lines=12), None, {}):
        report = pace(bad, now, deadline)
        assert report["current_pending_lines"] is None
        assert not report["completion_credit"] and not report["paper_entry_authority"]


@pytest.mark.parametrize("bad", [0, -1, True, 5 * 1024**3 + 1])
def test_invalid_boundary_rejected_before_read(bad):
    stream = Stream(b"log\n")
    with pytest.raises(ValueError, match="invalid_prefix_offset"):
        probe.compare(stream, {"owner": dict(claim(b"x", 1), offset=bad)}, lambda: None)
    assert stream.tell() == 0


def test_resource_stop_preserves_claim():
    owners = {"owner": claim(b"x\n", 1)}

    def stop():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        probe.compare(Stream(b"x\n"), owners, stop)
    assert owners["owner"]["status"] == "pending"


@pytest.mark.parametrize(
    "field",
    [
        "paper_generation_id",
        "paper_log_identity",
        "count_revision",
        "discovery_revision",
        "excluded_legacy_checkpoint_sources",
    ],
)
def test_net_progress_rejects_changed_scope(field):
    assert probe.net_progress(sample(500, 0), dict(sample(20, 60), **{field: "changed"})) is None


def test_command_excludes_local_details():
    record = sample(150, 0)
    record.update(paper_generation_id="private-record", count_coverage={"sensitive": "private-record"})
    result = subprocess.run(
        [sys.executable, "-B", "-m", "core.backlog_recovery", "--deadline", "2040-01-01T00:00:00+00:00"],
        input=json.dumps(record),
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode in (0, 2)
    assert "private-record" not in result.stdout
    report = json.loads(result.stdout)
    assert report["global_backlog_complete"] is False
    assert report["paper_entry_authority"] is False
