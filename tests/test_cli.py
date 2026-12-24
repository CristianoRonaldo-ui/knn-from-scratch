"""Tests for cli.py."""

import pytest

import cli


def test_error_exits_with_code_1(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["cli.py", "--data", "missing.csv"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 1
    assert "file not found" in capsys.readouterr().out
