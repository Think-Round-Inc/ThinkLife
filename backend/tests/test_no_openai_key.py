"""Optional OpenAI-only features switch off quietly when OPENAI_API_KEY is unset."""
import asyncio
from config import settings
from brain.data_sources.vector_db import VectorDataSource
from brain.data_sources.base_data_source import DataSourceConfig
from brain.specs import DataSourceType


def test_vector_search_returns_empty_when_embeddings_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "openai_api_key", None)
    cfg = DataSourceConfig("v", DataSourceType.VECTOR_DB, {"collection_name": "c", "db_path": str(tmp_path / "x.sqlite3")})
    ds = VectorDataSource(cfg)
    asyncio.run(ds.initialize())
    assert asyncio.run(ds.query("hello")) == []


def test_tts_disabled_without_key(monkeypatch):
    from agents.zoe.tts_service import TTSService
    monkeypatch.setattr(settings, "openai_api_key", None)
    assert asyncio.run(TTSService().generate_speech("hi")) is None

