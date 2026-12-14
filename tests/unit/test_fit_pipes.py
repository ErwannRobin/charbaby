"""The two face-fit pipes (README, Pipes) select the fit's determinism through the environment."""

import pytest

from charbaby.pipeline import PIPES, set_fit_pipe


def test_pipes_set_and_clear_determinism(monkeypatch):
    monkeypatch.delenv("CHARBABY_DETERMINISTIC", raising=False)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    assert PIPES == ("standard", "deterministic")
    set_fit_pipe("deterministic")
    import os

    assert os.environ["CHARBABY_DETERMINISTIC"] == "1"
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"]
    set_fit_pipe("standard")
    assert "CHARBABY_DETERMINISTIC" not in os.environ


def test_unknown_pipe_rejected():
    with pytest.raises(ValueError):
        set_fit_pipe("fast")
