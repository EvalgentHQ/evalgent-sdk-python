"""The key's setting is EVALGENT_OBS_API_KEY. EVALGENT_API_KEY, the name Evalgent's
testing API uses for its own keys, is never read: in an agent that uses both, it holds the other
product's key."""

from __future__ import annotations

import pytest

from evalgent._config import ConfigError, load
from support import KEY

TESTING_NAME = "EVALGENT_" + "API_KEY"  # spelt in two parts: a rename of the old name skips it


def test_the_key_comes_from_evalgent_obs_api_key(
    settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(TESTING_NAME, "ev_" + "c" * 16 + "d" * 32)
    assert load().api_key == KEY  # EVALGENT_OBS_API_KEY's, never testing's


def test_testing_s_name_alone_is_not_read(settings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVALGENT_OBS_API_KEY")
    monkeypatch.setenv(TESTING_NAME, KEY)
    with pytest.raises(ConfigError, match=r"^EVALGENT_OBS_API_KEY isn't an Evalgent SDK key"):
        load()
