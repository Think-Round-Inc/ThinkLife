"""Offline retention and failed-build cleanup regression tests (no API calls)."""
from unittest.mock import Mock
import pytest
from agents.zoe.utils import knowledge_index_builder as builder


def test_retention_keeps_latest_three(monkeypatch):
    versions = [str(i) * 32 for i in range(1, 6)]
    delete = Mock(return_value=True)
    monkeypatch.setattr(builder, '_delete_generation', delete)
    monkeypatch.setattr(builder, 'PRUNE_OFFLINE', True)
    builder._prune_history(versions)
    assert [call.args[0] for call in delete.call_args_list] == versions[:2]


def test_online_build_does_not_prune(monkeypatch):
    delete = Mock()
    monkeypatch.setattr(builder, '_delete_generation', delete)
    monkeypatch.setattr(builder, 'PRUNE_OFFLINE', False)
    builder._prune_history([str(i) * 32 for i in range(1, 5)])
    delete.assert_not_called()


def test_cleanup_protects_active_and_unrelated(monkeypatch):
    active, obsolete = 'a' * 32, 'b' * 32
    monkeypatch.setattr(builder, 'read_manifest', lambda path: {'version': active})
    names = [builder.collection_name(base, obsolete) for base in builder.COLLECTION_NAMES.values()]
    client = Mock()
    client.list_collections.return_value = names + ['unrelated', 'zoe_context_' + active]
    monkeypatch.setattr(builder, 'get_index_client', lambda: client)
    monkeypatch.setattr(builder, 'CHROMA_MODE', 'local')
    with pytest.raises(RuntimeError, match='active generation'):
        builder._delete_generation(active)
    assert builder._delete_generation(obsolete)
    assert [c.kwargs['name'] for c in client.delete_collection.call_args_list] == names


def test_existing_lock_is_not_removed(monkeypatch, tmp_path):
    path = tmp_path / 'index_version.txt.local'
    monkeypatch.setattr(builder, 'INDEX_VERSION_FILE', path)
    lock = path.with_name(path.name + '.lock')
    lock.touch()
    with pytest.raises(RuntimeError, match='Confirm no builder is running'):
        builder._rebuild(25)
    assert lock.exists()


def test_failed_build_cleans_unpublished_generation(monkeypatch, tmp_path):
    monkeypatch.setattr(builder, 'INDEX_VERSION_FILE', tmp_path / 'index_version.txt.local')
    monkeypatch.setattr(builder, 'CHROMA_MODE', 'local')
    docs = [builder.Document(page_content='test', metadata={'source_type': s, 'source_key': s})
            for s in builder.COLLECTION_NAMES]
    monkeypatch.setattr(builder, 'load_all_documents', lambda: docs)
    client = Mock()
    client.list_collections.return_value = []
    client.create_collection.side_effect = RuntimeError('build failed')
    monkeypatch.setattr(builder, 'get_index_client', lambda: client)
    embeddings = Mock()
    embeddings.embed_query.return_value = [0.1, 0.2]
    monkeypatch.setattr(builder, 'get_embeddings', lambda: embeddings)
    delete = Mock(return_value=True)
    monkeypatch.setattr(builder, '_delete_generation', delete)
    publish = Mock()
    monkeypatch.setattr(builder, 'publish_index_version', publish)
    with pytest.raises(RuntimeError, match='build failed'):
        builder._rebuild(25)
    delete.assert_called_once()
    publish.assert_not_called()
    assert not (tmp_path / 'index_version.txt.local.lock').exists()


@pytest.fixture
def isolated_build(monkeypatch, tmp_path):
    """Real temporary Chroma storage, deterministic embeddings, no network."""
    monkeypatch.setattr(builder, 'CHROMA_MODE', 'local')
    monkeypatch.setattr(builder, 'CHROMA_DB_DIR', tmp_path / 'chroma')
    monkeypatch.setattr(builder, 'INDEX_VERSION_FILE', tmp_path / 'manifest.local')
    monkeypatch.setattr(builder, 'PRUNE_OFFLINE', False)
    monkeypatch.setattr(builder, 'BATCH_SIZE', 2)
    docs = [builder.Document(page_content=f'Sample {s}', metadata={
        'source_type': s, 'source_key': f'{s}:0', 'parent_id': f'{s}:0'})
        for s in builder.COLLECTION_NAMES]
    monkeypatch.setattr(builder, 'load_all_documents', lambda: docs)
    embeddings = Mock()
    embeddings.embed_query.return_value = [0.1, 0.2, 0.3]
    embeddings.embed_documents.side_effect = lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    monkeypatch.setattr(builder, 'get_embeddings', lambda: embeddings)
    return docs, embeddings


def _names(client):
    return {x if isinstance(x, str) else x.name for x in client.list_collections()}


def test_successful_full_rebuild(isolated_build):
    docs, _ = isolated_build
    assert builder.full_rebuild() == len(docs)
    manifest = builder.read_manifest(builder.INDEX_VERSION_FILE)
    version = manifest['version']
    assert manifest['history'] == [version]
    assert manifest['embedding_dimensions'] == 3
    client = builder.get_index_client()
    assert _names(client) == {builder.collection_name(n, version) for n in builder.COLLECTION_NAMES.values()}
    for doc in docs:
        name = builder.collection_name(builder.COLLECTION_NAMES[doc.metadata['source_type']], version)
        data = client.get_collection(name=name).get(include=['documents', 'metadatas'])
        assert data['documents'] == [doc.page_content]
        assert data['metadatas'] == [doc.metadata]


def test_incremental_rebuild(isolated_build):
    docs, embeddings = isolated_build
    builder.full_rebuild()
    previous = builder.active_version()
    embeddings.embed_documents.reset_mock()
    docs[0].page_content = 'Updated passage'
    assert builder.incremental_indexing() == 1
    assert embeddings.embed_documents.call_count == 1
    embeddings.embed_documents.assert_called_once_with(['Updated passage'])
    version = builder.active_version()
    assert version != previous
    client = builder.get_index_client()
    for doc in docs:
        name = builder.collection_name(builder.COLLECTION_NAMES[doc.metadata['source_type']], version)
        assert client.get_collection(name=name).get(include=['documents'])['documents'] == [doc.page_content]


def test_replica_synchronization(isolated_build, monkeypatch, tmp_path):
    primary = builder.get_index_client()
    replicas = {8022: builder.chromadb.PersistentClient(path=str(tmp_path / 'read1')),
                8023: builder.chromadb.PersistentClient(path=str(tmp_path / 'read2'))}
    monkeypatch.setattr(builder, 'CHROMA_MODE', 'replica')
    monkeypatch.setattr(builder, 'PRIMARY_PORT', 8020)
    monkeypatch.setattr(builder, 'REPLICA_PORTS', (8022, 8023))
    monkeypatch.setattr(builder, 'get_index_client', lambda: primary)
    monkeypatch.setattr(builder, 'client_at', lambda port: replicas[port])
    publish = builder.publish_index_version
    def checked_publish(version, dimensions, history):
        assert builder.active_version() is None
        for base in builder.COLLECTION_NAMES.values():
            name = builder.collection_name(base, version)
            expected = builder._signature(builder._fetch_all(primary.get_collection(name=name), include=('documents', 'metadatas', 'embeddings')))
            for client in replicas.values():
                assert builder._signature(builder._fetch_all(client.get_collection(name=name), include=('documents', 'metadatas', 'embeddings'))) == expected
        return publish(version, dimensions, history)
    monkeypatch.setattr(builder, 'publish_index_version', checked_publish)
    assert builder.full_rebuild() == 3
    assert builder.active_version() is not None


def test_failed_validation_preserves_active_index(isolated_build, monkeypatch):
    builder.full_rebuild()
    active = builder.active_version()
    client = builder.get_index_client()
    before = _names(client)
    monkeypatch.setattr(builder, 'verify_index', Mock(side_effect=RuntimeError('validation failed')))
    with pytest.raises(RuntimeError, match='validation failed'):
        builder.full_rebuild()
    assert builder.active_version() == active
    assert _names(client) == before
    assert not builder.INDEX_VERSION_FILE.with_name(builder.INDEX_VERSION_FILE.name + '.lock').exists()


def test_live_index_build(isolated_build, monkeypatch):
    """Exercise real Chroma writes, vector retrieval and offline pruning."""
    monkeypatch.setattr(builder, 'PRUNE_OFFLINE', True)
    versions = []
    for _ in range(4):
        assert builder.full_rebuild() == 3
        versions.append(builder.active_version())
    client = builder.get_index_client()
    assert _names(client) == {builder.collection_name(base, version)
                              for base in builder.COLLECTION_NAMES.values() for version in versions[-3:]}
    for base in builder.COLLECTION_NAMES.values():
        col = client.get_collection(name=builder.collection_name(base, versions[-1]))
        result = col.query(query_embeddings=[[0.1, 0.2, 0.3]], n_results=1)
        assert len(result['ids'][0]) == 1
