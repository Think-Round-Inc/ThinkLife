"""Epic 3 regression tests for retrieval filtering, refresh and LRU caching."""
import asyncio
import os
import time
from unittest.mock import Mock

import pytest

from brain.data_sources import vector_db as db
from brain.data_sources.embedding_config import write_manifest


@pytest.fixture
def mocked_source(monkeypatch, tmp_path):
    monkeypatch.setenv('ZOE_RETRIEVAL_CACHE_ENABLED', 'true')
    monkeypatch.setenv('ZOE_RETRIEVAL_CACHE_SIZE', '2')
    source = db.create_vector_data_source()
    source._version_file = tmp_path / 'manifest.json'
    source._embedding_identity = ('openrouter', 'openai/text-embedding-3-small')
    source._dimensions = 2
    source._embeddings = Mock()
    source._embeddings.embed_query.return_value = [0.1, 0.2]
    client = Mock()
    source._clients = [client]
    source._client_ports = ['mock']
    source._initialized = True
    collections = {}

    def publish(version, context_text):
        for kind, text in [('context', context_text), ('knowledge', 'Zoe supports users'),
                           ('empathy', 'Empathy means understanding feelings')]:
            col = Mock()
            doc_id = f'{kind}-{version}'
            meta = {'source_type': kind, 'category': 'general'}
            col.count.return_value = 1
            col.get.side_effect = lambda offset, doc_id=doc_id, text=text, meta=meta, **kw: (
                {'ids': [doc_id], 'documents': [text], 'metadatas': [meta]}
                if offset == 0 else {'ids': []})
            col.query.return_value = {'ids': [[doc_id]], 'distances': [[0.1]]}
            collections[db.collection_name(db.COLLECTION_NAMES[kind], version)] = col
        write_manifest(source._version_file, version, *source._embedding_identity, 2)

    client.get_collection.side_effect = lambda name: collections[name]
    publish('a' * 32, 'ThinkLife provides guidance')
    yield source, collections, publish
    asyncio.run(source.close())


def test_cache_hit_and_miss(mocked_source):
    source, _, _ = mocked_source

    async def run():
        first = await source.query('ThinkLife')
        assert first
        second = await source.query('ThinkLife')
        assert second == first
        second[0]['content'] = 'modified by caller'
        assert await source.query('ThinkLife') == first
        assert source.cache_stats()['hits'] == 2
        assert source.cache_stats()['misses'] == 1
        assert source._embeddings.embed_query.call_count == 1

    asyncio.run(run())


def test_lru_eviction(mocked_source):
    source, _, _ = mocked_source

    async def run():
        for question in ['ThinkLife', 'Zoe', 'ThinkLife', 'Empathy', 'ThinkLife', 'Zoe']:
            await source.query(question)
        assert source.cache_stats()['hits'] == 2
        assert source.cache_stats()['misses'] == 4
        assert source.cache_stats()['entries'] == 2
        assert source._embeddings.embed_query.call_count == 4

    asyncio.run(run())


def test_native_filter_and_cache_isolation(mocked_source):
    source, collections, _ = mocked_source

    async def run():
        for kind in ['context', 'knowledge']:
            where = {'source_type': kind, 'category': 'general'}
            result = await source.query('ThinkLife', context={'filter': where})
            assert result and all(r['metadata']['source_type'] == kind for r in result)
            col = collections[db.collection_name(db.COLLECTION_NAMES[kind], 'a' * 32)]
            assert col.query.call_args.kwargs['where'] == {
                '$and': [{'source_type': kind}, {'category': 'general'}]}
        assert source.cache_stats()['misses'] == 2
        await source.query('ThinkLife', context={'filter': {'source_type': 'context', 'category': 'general'}})
        assert source.cache_stats()['hits'] == 1
        assert not collections[db.collection_name(db.COLLECTION_NAMES['empathy'], 'a' * 32)].query.called

    asyncio.run(run())


def test_cache_disabled(mocked_source):
    source, _, _ = mocked_source
    source._cache_enabled = False

    async def run():
        await source.query('ThinkLife')
        await source.query('ThinkLife')
        assert source._embeddings.embed_query.call_count == 2
        assert source.cache_stats()['entries'] == 0

    asyncio.run(run())


def test_reindex_refreshes_bm25_and_cache(mocked_source):
    source, _, publish = mocked_source

    async def run():
        before = await source.query('ThinkLife', mode='sparse')
        assert before and before[0]['content'] == 'ThinkLife provides guidance'
        await source.query('ThinkLife', mode='sparse')
        old_bm25 = source._bm25
        publish('b' * 32, 'ThinkLife provides updated guidance')
        after = await source.query('ThinkLife', mode='sparse')
        assert after and after[0]['content'] == 'ThinkLife provides updated guidance'
        assert source._bm25 is not old_bm25
        assert source._cache_version == 'b' * 32
        assert source.cache_stats()['misses'] == 2
        assert source.cache_stats()['entries'] == 1
        assert await source.query('ThinkLife', mode='sparse') == after
        assert source.cache_stats()['hits'] == 2

    asyncio.run(run())


def test_live_chroma_cache(monkeypatch):
    """Use an existing replica index; never create or delete live collections."""
    chromadb = pytest.importorskip('chromadb')
    host = os.getenv('ZOE_CHROMA_HOST', 'localhost')
    ports = os.getenv('ZOE_CHROMA_READ_PORTS') or ','.join([
        os.getenv('ZOE_CHROMA_READ1_PORT', '8022'), os.getenv('ZOE_CHROMA_READ2_PORT', '8023')])
    for port in ports.split(','):
        try:
            chromadb.HttpClient(host=host, port=int(port.strip())).heartbeat()
        except Exception as exc:
            pytest.skip(f'ChromaDB replica unavailable: {exc}')
    monkeypatch.setenv('ZOE_RETRIEVAL_CACHE_ENABLED', 'true')
    monkeypatch.setenv('ZOE_RETRIEVAL_CACHE_SIZE', '1000')
    source = db.create_vector_data_source()

    async def run():
        try:
            assert await source.initialize({'chroma_mode': 'replica'}), 'Build a compatible replica index and configure embeddings first'
            questions = ['What is ThinkLife?', 'How does Zoe work?', 'What is empathy?',
                         'What is ThinkLife?', 'How does Zoe work?']
            for i, question in enumerate(questions):
                before = source.cache_stats()
                start = time.perf_counter()
                results = await source.query(question, k=5, mode='hybrid')
                elapsed = (time.perf_counter() - start) * 1000
                after = source.cache_stats()
                counter = 'misses' if i < 3 else 'hits'
                assert after[counter] == before[counter] + 1
                assert results
                print(f'{counter}: {question} | {elapsed:.2f} ms | {len(results)} documents')
            assert source.cache_stats()['hits'] == 2
            assert source.cache_stats()['misses'] == 3
        finally:
            await source.close()

    asyncio.run(run())