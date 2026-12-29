"""Shared test fixtures."""
import pytest


@pytest.fixture(autouse=True)
def no_config_sync(monkeypatch, tmp_path):
    """Entry points called inside a test must not start the test run again through a colosseum-sync on this computer."""
    monkeypatch.setattr("colosseum_client.config_lock.SYNC", tmp_path / "no-colosseum-sync")
    monkeypatch.setattr("colosseum_client.config_lock.SETTINGS", tmp_path / "no-sync.json")
