import subprocess
import sys
from types import SimpleNamespace

import pytest
from RNS.vendor import umsgpack

from lc.config import DEFAULT_CONFIG
from lc.session import SessionManager


@pytest.fixture
def session_config(tmp_path):
    (tmp_path / "config").write_text(DEFAULT_CONFIG.strip())
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    session = sessions / "test-id.msgpack"
    session.write_bytes(umsgpack.packb({"session_id": "test-id", "name": "test-name"}))
    return tmp_path, session


def run_lc(config, *args):
    return subprocess.run(
        [sys.executable, "-m", "lc", "-c", str(config), *args],
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("reference", ["test-id", "test-name"])
def test_delete_session_by_reference(session_config, reference):
    config, session = session_config

    result = run_lc(config, "-x", reference)

    assert result.returncode == 0, result.stderr
    assert not session.exists()
    assert "Deleted" in result.stdout


def test_delete_rejects_file_path(session_config, tmp_path):
    config, session = session_config
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("keep")

    result = run_lc(config, "-x", str(unrelated))

    assert result.returncode != 0
    assert unrelated.read_text() == "keep"
    assert session.exists()


def test_delete_rejects_session_symlink(session_config, tmp_path):
    config, session = session_config
    outside = tmp_path / "outside.msgpack"
    outside.write_bytes(umsgpack.packb({"session_id": "outside", "name": "outside"}))
    link = session.parent / "outside.msgpack"
    link.symlink_to(outside)

    result = run_lc(config, "-x", "outside")

    assert result.returncode != 0
    assert link.is_symlink()
    assert outside.exists()


def test_delete_missing_session_reports_error(session_config):
    config, session = session_config

    result = run_lc(config, "-x", "missing")

    assert result.returncode != 0
    assert "Session not found" in result.stderr
    assert session.exists()


def test_deleting_active_session_removes_active_link(session_config):
    config, session = session_config
    active = session.parent / "active"
    active.symlink_to(session.name)

    result = run_lc(config, "-x", "test-id")

    assert result.returncode == 0, result.stderr
    assert not session.exists()
    assert not active.is_symlink()


def test_deleting_other_session_keeps_active_link(session_config):
    config, session = session_config
    other = session.parent / "other.msgpack"
    other.write_bytes(b"other")
    active = session.parent / "active"
    active.symlink_to(other.name)

    result = run_lc(config, "--delete-session", "test-id")

    assert result.returncode == 0, result.stderr
    assert not session.exists()
    assert active.resolve() == other


def test_locked_session_is_not_deleted(session_config):
    config, session = session_config
    lockfile = session.with_name(session.name + ".lock")
    backup = session.parent / "test-id.msgpack.1"
    history = session.parent / "test-id.history"
    lockfile.write_bytes(b"lock")
    backup.write_bytes(b"backup")
    history.write_bytes(b"history")
    active = session.parent / "active"
    active.symlink_to(session.name)

    with pytest.raises(ValueError, match="Session is locked"):
        SessionManager.delete_session(SimpleNamespace(path=config), session)

    assert session.exists()
    assert lockfile.exists()
    assert backup.exists()
    assert history.exists()
    assert active.resolve() == session


def test_deletion_removes_only_session_backups_and_history(session_config):
    config, session = session_config
    sessions = session.parent
    backups = [sessions / "test-id.msgpack.1", sessions / "test-id.msgpack.23"]
    history = sessions / "test-id.history"
    unrelated = [
        sessions / "test-id.msgpack.notes",
        sessions / "other.msgpack.1",
        sessions / "other.history",
        config / "editor_history",
    ]
    for path in [*backups, history, *unrelated]:
        path.write_bytes(b"data")

    SessionManager.delete_session(SimpleNamespace(path=config), session)

    assert all(not path.exists() for path in [session, *backups, history])
    assert all(path.exists() for path in unrelated)
