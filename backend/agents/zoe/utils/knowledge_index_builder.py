#!/usr/bin/env python3
"""Zoe indexing: Configurable embeddings, 300/50, three logical collections, local or replica ChromaDB.
Run from backend: python -m agents.zoe.utils.knowledge_index_builder
"""
import argparse
import hashlib
import json
import re
import logging
import time
import uuid
from pathlib import Path
import chromadb
import pandas as pd
from langchain_core.documents import Document
from config import settings
from brain.data_sources.embedding_config import (
    resolve_embedding_config, create_embeddings, read_manifest, compatible, write_manifest,
)

BACKEND_DIR = Path(__file__).resolve().parents[3]
CONTEXT_PATH = BACKEND_DIR / Path(settings.context_txt_path).expanduser()
KNOWLEDGE_JSON_PATH = BACKEND_DIR / Path(settings.knowledge_json_path).expanduser()
EMPATHY_CSV_PATH = BACKEND_DIR / Path(settings.empathy_csv_path).expanduser()
CHROMA_MODE = settings.zoe_chroma_mode.strip().lower()
CHROMA_DB_DIR = Path(settings.zoe_vector_db_path_resolved)
CHROMA_COLLECTION_NAME = settings.chroma_collection_name  # legacy compatibility
MAX_EMPATHY_EXAMPLES = settings.max_empathy_examples
BATCH_SIZE = settings.batch_index_size
logger = logging.getLogger(__name__)
RETAIN_GENERATIONS = 3
PRUNE_OFFLINE = False
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
EMBEDDING_PROVIDER, EMBEDDING_MODEL = resolve_embedding_config()
COLLECTION_NAMES = {'context': 'zoe_context', 'knowledge': 'zoe_knowledge_shard', 'empathy': 'zoe_empathy'}
PRIMARY_PORT = None
REPLICA_PORTS = ()
if CHROMA_MODE == 'replica':
    PRIMARY_PORT = settings.zoe_chroma_primary_port
    port_setting = settings.zoe_chroma_read_ports
    REPLICA_PORTS = (tuple(int(p.strip()) for p in port_setting.split(',') if p.strip())
                     if port_setting else
                     (settings.zoe_chroma_read1_port,
                      settings.zoe_chroma_read2_port))
CHROMA_HOST = settings.zoe_chroma_host
INDEX_VERSION_FILE = BACKEND_DIR / Path(settings.zoe_index_version_file).expanduser()
INDEX_VERSION_FILE = INDEX_VERSION_FILE.with_name(INDEX_VERSION_FILE.name + '.' + CHROMA_MODE)
def collection_name(name, version):
    return f'{name}_{version}' if version else name
_embeddings = None
def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = create_embeddings(EMBEDDING_PROVIDER, EMBEDDING_MODEL)
    return _embeddings
def safe_text(value):
    return '' if pd.isna(value) else str(value).strip()
def generate_document_id(source_key):
    return hashlib.sha256(source_key.encode('utf-8')).hexdigest()
def print_header(title):
    print(f"\n{'=' * 65}\n{title}\n{'=' * 65}")
def split_text(text, chunk_size=CHUNK_SIZE):
    if not text or not text.strip():
        return []
    step = chunk_size - CHUNK_OVERLAP
    if step <= 0:
        raise ValueError('Chunk size must exceed overlap')
    return [text[i:i + chunk_size] for i in range(0, len(text), step)
            if text[i:i + chunk_size].strip()]
def load_context_txt(path=CONTEXT_PATH, chunk_size=CHUNK_SIZE):
    text = Path(path).read_text(encoding='utf-8')
    return [Document(page_content=chunk, metadata={
        'source': Path(path).name, 'source_type': 'context',
        'parent_id': 'context', 'source_key': f'context:{i}'})
        for i, chunk in enumerate(split_text(text, chunk_size))]
def load_knowledge_json(path=KNOWLEDGE_JSON_PATH, chunk_size=CHUNK_SIZE):
    with open(path, encoding='utf-8') as stream:
        records = json.load(stream)
    docs = []
    for i, record in enumerate(records):
        question = safe_text(record.get('question', ''))
        answer = safe_text(record.get('answer', ''))
        category = safe_text(record.get('category', 'general')) or 'general'
        if not question and not answer:
            continue
        for j, chunk in enumerate(split_text(answer, chunk_size)):
            docs.append(Document(page_content=f'{question}\n{chunk}', metadata={
                'source': 'knowledge_base', 'source_type': 'knowledge',
                'category': category, 'parent_id': f'knowledge:{i}',
                'source_key': f'knowledge:{i}:{j}'}))
    return docs
def load_empathy_docs(path=EMPATHY_CSV_PATH, max_examples=MAX_EMPATHY_EXAMPLES):
    frame = pd.read_csv(path)
    docs = []
    for i, (_, row) in enumerate(frame.head(max_examples).iterrows()):
        emotion = safe_text(row.get('emotion', ''))
        content = (f"Emotion: {emotion}\n"
                   f"Situation: {safe_text(row.get('situation', ''))}\n"
                   f"Dialogue: {safe_text(row.get('empathetic_dialogues', ''))}\n"
                   f"Agent Response: {safe_text(row.get('response', ''))}")
        docs.append(Document(page_content=content, metadata={
            'source': 'empathetic_dialogues', 'source_type': 'empathy',
            'emotion': emotion, 'parent_id': f'empathy:{i}',
            'source_key': f'empathy:{i}'}))
    return docs
def load_all_documents():
    context, knowledge, empathy = load_context_txt(), load_knowledge_json(), load_empathy_docs()
    print(f'Context: {len(context)} | Knowledge: {len(knowledge)} | Empathy: {len(empathy)}')
    return context + knowledge + empathy
def prepare_documents(documents):
    ids = [generate_document_id(d.metadata['source_key']) for d in documents]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate source_key values detected')
    return ids, [d.page_content for d in documents], [d.metadata for d in documents]
def client_at(port):
    client = chromadb.HttpClient(host=CHROMA_HOST, port=port)
    client.heartbeat()
    return client
def get_index_client():
    if CHROMA_MODE == 'local':
        client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        client.heartbeat()
        return client
    if CHROMA_MODE == 'replica':
        return client_at(PRIMARY_PORT)
    raise ValueError(f'Unsupported ChromaDB mode: {CHROMA_MODE}')


def get_collection(source_type='knowledge'):
    """Legacy two-value return, now points to the primary source-specific shard."""
    client = get_index_client()
    return client, client.get_collection(name=collection_name(COLLECTION_NAMES[source_type], active_version()))
def embed_documents(texts):
    return get_embeddings().embed_documents(texts)
def remove_existing_database():
    raise RuntimeError('Destructive removal disabled; use full_rebuild() to switch generations')
def _write_batches(collection, documents, batch_size, *, dimensions=None, upsert=False):
    if batch_size <= 0:
        raise ValueError('Batch size must be positive')
    total = 0
    for offset in range(0, len(documents), batch_size):
        group = documents[offset:offset + batch_size]
        ids, texts, metadata = prepare_documents(group)
        vectors = embed_documents(texts)
        if len(vectors) != len(texts) or any(not v or (dimensions is not None and len(v) != dimensions) for v in vectors):
            raise RuntimeError('Invalid embedding batch or dimensions')
        operation = collection.upsert if upsert else collection.add
        operation(ids=ids, documents=texts, metadatas=metadata, embeddings=vectors)
        total += len(group)
        print(f'{collection.name}: indexed {total}/{len(documents)}', end='\r')
    if documents:
        print()
    return total
def _group(documents):
    grouped = {source: [] for source in COLLECTION_NAMES}
    for doc in documents:
        source = doc.metadata['source_type']
        if source not in grouped:
            raise ValueError(f'Unknown source_type: {source}')
        grouped[source].append(doc)
    return grouped
def _fetch_all(collection, *, include):
    result = {'ids': [], **{key: [] for key in include}}
    offset = 0
    while True:
        page = collection.get(limit=200, offset=offset, include=list(include))
        ids = page['ids']
        if not ids:
            break
        result['ids'].extend(ids)
        for key in include:
            result[key].extend(list(page[key]))
        offset += len(ids)
    return result
def _signature(data):
    """Compare IDs, documents, metadata and embedding values, not just counts."""
    entries = []
    for i, doc_id in enumerate(data['ids']):
        entries.append((doc_id, data['documents'][i], data['metadatas'][i],
                        [float(v) for v in data['embeddings'][i]]))
    payload = json.dumps(sorted(entries, key=lambda x: x[0]), sort_keys=True,
                         ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()
def active_version():
    manifest = read_manifest(INDEX_VERSION_FILE)
    return manifest['version'] if manifest else None


def publication_history(manifest):
    if not manifest:
        return []
    history = manifest.get('history', [manifest['version']])
    if (not isinstance(history, list) or not history
            or any(not isinstance(v, str) or not re.fullmatch(r'[a-f0-9]{32}', v) for v in history)
            or len(set(history)) != len(history) or history[-1] != manifest['version']):
        raise RuntimeError('Invalid index publication history; refusing cleanup')
    return history


def publish_index_version(version, dimensions, history):
    return write_manifest(INDEX_VERSION_FILE, version, EMBEDDING_PROVIDER, EMBEDDING_MODEL,
                          dimensions, history=history)


def _delete_generation(version):
    """Delete only exact generation names; never delete the published version."""
    if not re.fullmatch(r'[a-f0-9]{32}', version):
        raise ValueError('Invalid generation for cleanup')
    manifest = read_manifest(INDEX_VERSION_FILE)
    if manifest and manifest['version'] == version:
        raise RuntimeError('Refusing to delete active generation')
    factories = [get_index_client]
    if CHROMA_MODE == 'replica':
        factories.extend(lambda port=port: client_at(port) for port in REPLICA_PORTS)
    complete = True
    for factory in factories:
        try:
            client = factory()
            names = {x if isinstance(x, str) else x.name for x in client.list_collections()}
            for base in COLLECTION_NAMES.values():
                name = collection_name(base, version)
                if name in names:
                    try:
                        client.delete_collection(name=name)
                    except Exception:
                        complete = False
                        logger.exception('Could not delete %s; cleanup requires retry', name)
        except Exception:
            complete = False
            logger.exception('Could not access index instance for cleanup')
    return complete


def _prune_history(history):
    # Readers must be stopped across all instances before this maintenance operation.
    obsolete = history[:-RETAIN_GENERATIONS]
    if obsolete and not PRUNE_OFFLINE:
        logger.warning('Old generations retained: stop all retrieval readers and rebuild with --prune-offline')
        return
    for version in obsolete:
        _delete_generation(version)


def _copy_records(target, data):
    for offset in range(0, len(data['ids']), BATCH_SIZE):
        end = offset + BATCH_SIZE
        target.add(ids=data['ids'][offset:end], documents=data['documents'][offset:end],
                   metadatas=data['metadatas'][offset:end], embeddings=data['embeddings'][offset:end])
    actual = _fetch_all(target, include=('documents', 'metadatas', 'embeddings'))
    if _signature(actual) != _signature(data):
        raise RuntimeError(f'Copy validation failed: {target.name}')

def sync_replicas(benchmark=False, version=None):
    if CHROMA_MODE != 'replica' or not version:
        raise RuntimeError('Replica synchronization requires an unpublished generation')
    primary = get_index_client()
    for name in COLLECTION_NAMES.values():
        name = collection_name(name, version)
        data = _fetch_all(primary.get_collection(name=name), include=('documents', 'metadatas', 'embeddings'))
        for port in REPLICA_PORTS:
            start = time.perf_counter()
            target = client_at(port).create_collection(name=name)
            _copy_records(target, data)
            print(f'Replica {port} | {name}: {target.count()} | content check PASS')
            if benchmark:
                print(f'Sync + validation: {time.perf_counter()-start:.2f}s')

def verify_index(collection=None, version=None):
    if collection is not None:
        collections = [collection]
    else:
        client = get_index_client()
        collections = [client.get_collection(name=collection_name(n, version or active_version())) for n in COLLECTION_NAMES.values()]
    total = 0
    for col in collections:
        count = col.count()
        if count == 0:
            raise RuntimeError(f'Empty index: {col.name}')
        page = col.get(limit=min(10, count), include=['metadatas'])
        for metadata in page['metadatas']:
            missing = {'source_key', 'source_type', 'parent_id'} - set(metadata or {})
            if missing:
                raise RuntimeError(f'Missing metadata: {sorted(missing)}')
        print(f'Index verification passed: {col.name}: {count}')
        total += count
    return total
def validate_configuration():
    if BATCH_SIZE <= 0 or MAX_EMPATHY_EXAMPLES < 0:
        raise ValueError('Invalid batch size or empathy limit')
    if len(set(COLLECTION_NAMES.values())) != 3:
        raise ValueError('Collection names must be unique')
    if CHROMA_MODE not in ('local', 'replica'):
        raise ValueError(f'Unsupported ChromaDB mode: {CHROMA_MODE}')
    if CHROMA_MODE == 'replica':
        ports = (PRIMARY_PORT, *REPLICA_PORTS)
        if not REPLICA_PORTS or len(set(ports)) != len(ports) or any(not 1 <= p <= 65535 for p in ports):
            raise ValueError('Primary and replica ports must be unique and valid')
    return True
def _rebuild(batch_size, benchmark=False, incremental=False):
    INDEX_VERSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    lock = INDEX_VERSION_FILE.with_name(INDEX_VERSION_FILE.name + '.lock')
    try:
        with lock.open('x'):
            pass
    except FileExistsError as exc:
        raise RuntimeError(f'Index build lock exists: {lock}. Confirm no builder is running before manually removing a stale lock.') from exc
    try:
        return _build_generation(batch_size, benchmark, incremental)
    finally:
        lock.unlink()

def _build_generation(batch_size, benchmark=False, incremental=False):
    validate_configuration()
    start = time.perf_counter()
    docs = load_all_documents()
    grouped = _group(docs)
    if any(not group for group in grouped.values()):
        raise ValueError('Each source must have documents; refusing rebuild')
    prepare_documents(docs)
    primary = get_index_client()
    manifest = read_manifest(INDEX_VERSION_FILE)
    history = publication_history(manifest)
    previous = manifest['version'] if manifest else None
    dimensions = len(get_embeddings().embed_query('embedding dimension check'))
    if not dimensions:
        raise RuntimeError('Embedding provider returned an empty vector')
    if incremental and not compatible(manifest, EMBEDDING_PROVIDER, EMBEDDING_MODEL, dimensions):
        print('No compatible previous generation; performing full rebuild')
        incremental = False
    version = uuid.uuid4().hex
    try:
        existing_names = {x if isinstance(x, str) else x.name for x in primary.list_collections()}
        changed_total = 0
        for source, group in grouped.items():
            base = COLLECTION_NAMES[source]
            old_name = collection_name(base, previous)
            target = primary.create_collection(name=collection_name(base, version))
            changed = group
            if incremental and old_name in existing_names:
                old = _fetch_all(primary.get_collection(name=old_name), include=('documents', 'metadatas', 'embeddings'))
                deleted, changed = _changed_documents(group, old)
                excluded = set(deleted) | {generate_document_id(d.metadata['source_key']) for d in changed}
                keep = [i for i, doc_id in enumerate(old['ids']) if doc_id not in excluded]
                _copy_records(target, {key: [values[i] for i in keep] for key, values in old.items()})
            _write_batches(target, changed, batch_size, dimensions=dimensions)
            ids, texts, metadata = prepare_documents(group)
            actual = _fetch_all(target, include=('documents', 'metadatas'))
            if dict(zip(actual['ids'], zip(actual['documents'], actual['metadatas']))) != dict(zip(ids, zip(texts, metadata))):
                raise RuntimeError(f'Index validation failed: {target.name}')
            changed_total += len(changed)
        verify_index(version=version)
        if CHROMA_MODE == 'replica':
            sync_replicas(benchmark=benchmark, version=version)
        publish_index_version(version, dimensions, history + [version])
    except BaseException:
        # Publication is atomic. If publication status cannot be read, do not delete.
        try:
            _delete_generation(version)
        except Exception:
            logger.exception('Failed-generation cleanup could not be completed safely')
        raise
    # Never roll back or delete a published generation on a pruning failure.
    try:
        _prune_history(history + [version])
    except Exception:
        logger.exception('Index published successfully; retention cleanup failed')
    print(f'Published {version}; indexed {len(docs)} chunks in {time.perf_counter()-start:.2f}s')
    return changed_total if incremental else len(docs)
def full_rebuild(benchmark=False):
    print_header('FULL REBUILD: THREE COLLECTIONS')
    return _rebuild(BATCH_SIZE, benchmark=benchmark)
def get_batch_size():
    raw = input(f'Enter batch size [{BATCH_SIZE}]: ').strip()
    try:
        return int(raw) if raw and int(raw) > 0 else BATCH_SIZE
    except ValueError:
        return BATCH_SIZE
def batch_indexing(benchmark=False, batch_size=None):
    print_header('BATCH INDEXING: THREE COLLECTIONS')

    if batch_size is None:
        batch_size = get_batch_size()
    if batch_size <= 0:
        raise ValueError('Batch size must be greater than zero')

    return _rebuild(batch_size, benchmark=benchmark)
def _changed_documents(documents, existing):
    old = {doc_id: (text, metadata) for doc_id, text, metadata in zip(
        existing['ids'], existing['documents'], existing['metadatas'])}
    current = {generate_document_id(doc.metadata['source_key']): doc for doc in documents}
    deleted = sorted(set(old) - set(current))
    changed = [doc for doc_id, doc in current.items()
               if doc_id not in old or old[doc_id] != (doc.page_content, doc.metadata)]
    return deleted, changed
def incremental_indexing(benchmark=False):
    return _rebuild(BATCH_SIZE, benchmark=benchmark, incremental=True)
def print_configuration():
    print(f'Embedding: {EMBEDDING_PROVIDER}/{EMBEDDING_MODEL}')
    print(f'Chunking: fixed {CHUNK_SIZE} characters / {CHUNK_OVERLAP} overlap')
    print(f'Chroma mode: {CHROMA_MODE}')
    if CHROMA_MODE == 'local':
        print(f'Local directory: {CHROMA_DB_DIR}')
    else:
        print(f'Primary: {CHROMA_HOST}:{PRIMARY_PORT}')
        print(f'Replicas: {REPLICA_PORTS}')
    print(f'Collections: {COLLECTION_NAMES}')
    print(f'Retention: {RETAIN_GENERATIONS} published generations (offline pruning: {PRUNE_OFFLINE})')
def build_chroma_index():
    return full_rebuild()
def choose_indexing_mode(benchmark=False):
    print_header('ZOE KNOWLEDGE INDEX BUILDER')
    print_configuration()
    print('1. Full rebuild\n2. Batch indexing\n3. Incremental indexing')
    choice = input('Enter choice (1/2/3): ').strip()
    choices = {'1': full_rebuild, '2': batch_indexing, '3': incremental_indexing}
    if choice not in choices:
        print('Invalid choice')
        return None
    return choices[choice](benchmark=benchmark)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Zoe Knowledge Index Builder')
    parser.add_argument('--mode', choices=['full', 'batch', 'incremental'],
                        help='Indexing mode for non-interactive execution')
    parser.add_argument('--batch-size', type=int, help='Batch size for batch indexing')
    parser.add_argument('--benchmark', action='store_true', help='Print indexing timings')
    parser.add_argument('--prune-offline', action='store_true',
                        help='Prune old published generations only after all retrieval readers are stopped')
    args = parser.parse_args()
    PRUNE_OFFLINE = args.prune_offline
    if args.batch_size is not None:
        if args.batch_size <= 0:
            parser.error('--batch-size must be greater than zero')
        if args.mode != 'batch':
            parser.error('--batch-size requires --mode batch')
    if args.mode is None:
        choose_indexing_mode(benchmark=args.benchmark)
    else:
        print_configuration()
        if args.mode == 'batch':
            batch_indexing(benchmark=args.benchmark, batch_size=args.batch_size or BATCH_SIZE)
        else:
            modes = {'full': full_rebuild, 'incremental': incremental_indexing}
            modes[args.mode](benchmark=args.benchmark)
