"""Configuration validation tests."""
import pytest

from latex_service.config import Settings


def test_production_requires_token():
    with pytest.raises(ValueError, match="PLOM_LATEX_TOKEN"):
        Settings(environment="production", token="  ")


def test_normalization():
    config = Settings(environment=" Development ", token=" secret ")
    assert (config.environment, config.token) == ("development", "secret")


@pytest.mark.parametrize("kwargs", [{"environment": "staging"}, {"max_request_bytes": 0}, {"max_concurrent_inference": 0}, {"request_timeout_seconds": float("nan")}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_production_blocked_even_with_token():
    with pytest.raises(ValueError, match="isolation"):
        Settings(environment="production", token="secret")


def test_new_settings_reads_current_environment(monkeypatch):
    monkeypatch.setenv("PLOM_API_MAX_CONCURRENT_INFERENCE", "3")
    assert Settings().max_concurrent_inference == 3
