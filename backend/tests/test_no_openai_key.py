"""Optional OpenAI-only features switch off quietly when OPENAI_API_KEY is unset."""
import asyncio
from unittest.mock import Mock

import pytest
from config import settings
from brain.data_sources import vector_db as db
from brain.data_sources.vector_db import VectorDataSource
from brain.data_sources.base_data_source import DataSourceConfig
from brain.data_sources.embedding_config import write_manifest
from brain.specs import DataSourceType


@pytest.fixture
def isolated_source(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "embedding_provider", "openai")
    monkeypatch.setattr(settings, "embedding_model", "text-embedding-3-small")
    monkeypatch.setattr(settings, "zoe_index_version_file", str(tmp_path / "manifest"))
    cfg = DataSourceConfig("v", DataSourceType.VECTOR_DB, {
        "chroma_mode": "local", "db_path": str(tmp_path / "x.sqlite3")})
    ds = VectorDataSource(cfg)
    monkeypatch.setattr(ds, "_validate_config", lambda: True)
    return ds


def test_vector_search_returns_empty_when_embeddings_unavailable(monkeypatch, tmp_path, isolated_source):
    monkeypatch.setattr(settings, "openai_api_key", None)
    ds = isolated_source
    monkeypatch.setattr(ds, "_connect", lambda: None)
    write_manifest(ds._version_file, "a" * 32, "openai", "text-embedding-3-small", 2)

    async def run():
        try:
            assert not await ds.initialize()
            assert ds._unavailable
            assert await ds.query("hello") == []
        finally:
            await ds.close()

    asyncio.run(run())


def test_vector_search_returns_empty_when_index_missing(monkeypatch, isolated_source):
    ds = isolated_source
    factory = Mock(side_effect=AssertionError("Must not create embeddings"))
    monkeypatch.setattr(db, "create_embeddings", factory)

    async def run():
        try:
            assert not await ds.initialize()
            assert ds._unavailable
            assert await ds.query("hello") == []
            factory.assert_not_called()
        finally:
            await ds.close()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["model", "dimensions", "malformed"])
def test_incompatible_manifest_rejected(monkeypatch, isolated_source, failure):
    ds = isolated_source
    monkeypatch.setattr(ds, "_connect", lambda: None)
    if failure == "malformed":
        ds._version_file.write_text("invalid json", encoding="utf-8")
    else:
        write_manifest(ds._version_file, "a" * 32, "openai",
                       "wrong-model" if failure == "model" else "text-embedding-3-small", 3)
    embeddings = Mock()
    embeddings.embed_query.return_value = [0.1, 0.2]
    factory = Mock(return_value=embeddings)
    monkeypatch.setattr(db, "create_embeddings", factory)

    async def run():
        try:
            assert not await ds.initialize()
            assert not ds._unavailable
            with pytest.raises(RuntimeError, match="not initialized"):
                await ds.query("hello")
            if failure == "dimensions":
                embeddings.embed_query.assert_called_once()
            else:
                factory.assert_not_called()
        finally:
            await ds.close()

    asyncio.run(run())


def test_tts_disabled_without_key(monkeypatch):
    from agents.zoe.tts_service import TTSService
    monkeypatch.setattr(settings, "openai_api_key", None)
    assert asyncio.run(TTSService().generate_speech("hi")) is None
