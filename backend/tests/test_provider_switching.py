"""LLM_PROVIDER_TYPE / LLM_PROVIDER_MODEL drive which provider the agents request."""
import asyncio
from config import settings
from brain.providers.provider_registry import PROVIDER_CONFIGS
from plugins.echo_agent import EchoAgent
from brain.specs import AgentConfig, BrainRequest


def _spec_provider(monkeypatch, provider, model=None):
    monkeypatch.setattr(settings, "llm_provider_type", provider)
    monkeypatch.setattr(settings, "llm_provider_model", model)
    return settings.default_llm()


def test_default_is_openai(monkeypatch):
    assert _spec_provider(monkeypatch, "openai") == ("openai", settings.openai_model)


def test_other_provider_uses_registry_default(monkeypatch):
    assert _spec_provider(monkeypatch, "anthropic") == ("anthropic", PROVIDER_CONFIGS["anthropic"]["default_model"])


def test_explicit_model_wins(monkeypatch):
    assert _spec_provider(monkeypatch, "anthropic", "claude-x")[1] == "claude-x"


def test_startup_flags_missing_key_and_bad_model(monkeypatch):
    _spec_provider(monkeypatch, "anthropic")
    monkeypatch.setattr(settings, "anthropic_api_key", None)
    assert any("ANTHROPIC_API_KEY" in p for p in settings.validate_required_for_startup())
    monkeypatch.setattr(settings, "anthropic_api_key", "k")
    assert settings.validate_required_for_startup() == []
    monkeypatch.setattr(settings, "llm_provider_model", "gpt-4o-mini")  # openai model on anthropic
    assert any("invalid" in p for p in settings.validate_required_for_startup())


def test_agent_spec_follows_setting(monkeypatch):
    _spec_provider(monkeypatch, "anthropic")
    agent = EchoAgent(AgentConfig(agent_id="echo"))
    spec = asyncio.run(agent.create_execution_specs(None))
    assert spec.provider.provider_type == "anthropic"
