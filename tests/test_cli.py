"""Deterministic CLI tests for --help, --version, --list-modes, --list-themes, and errors."""

from __future__ import annotations

import shutil

import pytest

from visualizer import __version__
from visualizer.config import VisualMode
from visualizer.main import main
from visualizer.ui.themes import THEMES


def test_cli_help_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_help:
        main(["--help"])
    assert exc_help.value.code == 0
    out_help = capsys.readouterr().out
    assert "live keybindings:" in out_help
    assert "--list-modes" in out_help
    assert "--list-themes" in out_help

    with pytest.raises(SystemExit) as exc_ver:
        main(["--version"])
    assert exc_ver.value.code == 0
    out_ver = capsys.readouterr().out
    assert __version__ in out_ver


def test_cli_list_modes_and_list_themes(capsys: pytest.CaptureFixture[str]) -> None:
    rc_modes = main(["--list-modes"])
    assert rc_modes == 0
    out_modes = capsys.readouterr().out
    for m in VisualMode:
        assert m.value in out_modes

    rc_themes = main(["--list-themes"])
    assert rc_themes == 0
    out_themes = capsys.readouterr().out
    for t in THEMES:
        assert t.name in out_themes


def test_cli_invalid_mode_and_theme_exit_nonzero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_mode:
        main(["--mode", "invalid_mode_xyz"])
    assert exc_mode.value.code != 0
    err_mode = capsys.readouterr().err
    assert "invalid choice" in err_mode

    with pytest.raises(SystemExit) as exc_theme:
        main(["--theme", "invalid_theme_xyz"])
    assert exc_theme.value.code != 0
    err_theme = capsys.readouterr().err
    assert "invalid choice" in err_theme


def test_cli_missing_audio_backend_returns_clean_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    rc = main(["--backend", "auto"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "Error:" in err
