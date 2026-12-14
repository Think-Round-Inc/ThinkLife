"""Zoe vector data source: local or replica ChromaDB + BM25 + RRF."""
import argparse
import asyncio
import copy
import json
import logging
import math
import re
import statistics
import threading
import time
from cachetools import LRUCache
from pathlib import Path
from collections import Counter
from typing import Any, Dict, List, Optional
from config import settings as app_settings
from ..specs import IDataSource, DataSourceType
from .base_data_source import DataSourceConfig
from .data_source_registry import get_data_source_registry
from .embedding_config import resolve_embedding_config, create_embeddings, read_manifest, compatible, RetrievalUnavailable
logger = logging.getLogger(__name__)
try:
    import chromadb
    from rank_bm25 import BM25Okapi
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    chromadb = BM25Okapi = None
TOKEN_PATTERN = re.compile("\\w+(?:['’-]\\w+)*", re.UNICODE)
COLLECTION_NAMES = {'context': 'zoe_context', 'knowledge': 'zoe_knowledge_shard', 'empathy': 'zoe_empathy'}
BACKEND_DIR = Path(__file__).resolve().parents[2]
def collection_name(name, version):
    return f'{name}_{version}' if version else name
def tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall((text or '').lower())
def metadata_matches(metadata: dict, where: Optional[dict]) -> bool:
    if not where:
        return True
    if '$and' in where:
        return all((metadata_matches(metadata, item) for item in where['$and']))
    if '$or' in where:
        return any((metadata_matches(metadata, item) for item in where['$or']))
    for key, expected in where.items():
        if key.startswith('$'):
            raise ValueError(f'Unsupported filter operator: {key}')
        actual = metadata.get(key)
        if isinstance(expected, dict):
            if len(expected) != 1:
                raise ValueError('Expected one operator per field')
            operator, value = next(iter(expected.items()))
            if operator == '$eq' and actual != value:
                return False
            if operator == '$ne' and actual == value:
                return False
            if operator == '$in' and actual not in value:
                return False
            if operator == '$nin' and actual in value:
                return False
            if operator not in ('$eq', '$ne', '$in', '$nin'):
                raise ValueError(f'Unsupported filter: {operator}')
        elif actual != expected:
            return False
    return True
def _source_constraint(where):
    """Prune collections when source_type is unambiguous."""
    if not where:
        return list(COLLECTION_NAMES)
    if 'source_type' in where:
        value = where['source_type']
        if isinstance(value, str):
            return [value] if value in COLLECTION_NAMES else []
        if isinstance(value, dict):
            if '$eq' in value:
                v = value['$eq']
                return [v] if v in COLLECTION_NAMES else []
            if '$in' in value:
                return [v for v in COLLECTION_NAMES if v in value['$in']]
    if '$and' in where:
        permitted = set(COLLECTION_NAMES)
        for clause in where['$and']:
            permitted.intersection_update(_source_constraint(clause))
        return [v for v in COLLECTION_NAMES if v in permitted]
    return list(COLLECTION_NAMES)
def _all_records(collection):
    ids, texts, metadatas = ([], [], [])
    offset = 0
    while True:
        page = collection.get(limit=500, offset=offset, include=['documents', 'metadatas'])
        batch = page.get('ids') or []
        if not batch:
            break
        ids.extend(batch)
        texts.extend(page.get('documents') or [])
        metadatas.extend(page.get('metadatas') or [])
        offset += len(batch)
    return (ids, texts, metadatas)
class VectorDataSource(IDataSource):
    """Queries local ChromaDB or a configured read replica across eligible collections."""
    def __init__(self, config: DataSourceConfig):
        self.config = config
        self.vectorstore = None
        self._initialized = False
        self._is_external = False
        self._clients, self._client_ports = [], []
        self._chroma_mode = None
        self._rr_index = 0
        self._route_counts = Counter()
        self._rr_lock = threading.Lock()
        self._embeddings = None
        self._ids, self._texts, self._metadatas = [], [], []
        self._bm25 = None
        self._index_count = 0
        self._embedding_identity = None
        self._dimensions = None
        self._refresh_lock = asyncio.Lock()
        self._cache = LRUCache(maxsize=app_settings.zoe_retrieval_cache_size)
        self._cache_lock = threading.RLock()
        self._cache_hits = self._cache_misses = 0
        self._cache_version = None
        self._version_file = BACKEND_DIR / Path(app_settings.zoe_index_version_file).expanduser()
        self._cache_enabled = app_settings.zoe_retrieval_cache_enabled
        self._unavailable = False
        self._manifest_lock = threading.Lock()
        self._manifest_stamp = None
        self._manifest = None
        self._verified_clients = None
    def _validate_config(self) -> bool:
        return bool(get_data_source_registry().check_data_source_available('vector_db'))
    def _connect(self):
        settings = self.config.config or {}
        self._chroma_mode = (settings.get('chroma_mode') or app_settings.zoe_chroma_mode).strip().lower()
        base = BACKEND_DIR / Path(app_settings.zoe_index_version_file).expanduser()
        self._version_file = base.with_name(base.name + '.' + self._chroma_mode)
        self._clients, self._client_ports = [], []
        if self._chroma_mode == 'local':
            directory = (BACKEND_DIR / Path(
                settings.get('persist_directory')
                or settings.get('db_path')
                or app_settings.zoe_vector_db_path_resolved
            ).expanduser()).resolve()

            if directory.suffix.lower() == '.sqlite3':
                directory = directory.parent
            if not (directory / 'chroma.sqlite3').is_file():
                raise RetrievalUnavailable(f'Local index not found at {directory}; run the local index builder first')
            client = chromadb.PersistentClient(path=str(directory))
            client.heartbeat()
            self._clients.append(client)
            self._client_ports.append('local')
            logger.info('Connected to local ChromaDB at %s', directory)
            return
        if self._chroma_mode != 'replica':
            raise ValueError(f'Unsupported ChromaDB mode: {self._chroma_mode}')
        host = settings.get('chroma_host') or app_settings.zoe_chroma_host
        port_setting = app_settings.zoe_chroma_read_ports
        if port_setting:
            ports = tuple((int(p.strip()) for p in port_setting.split(',') if p.strip()))
        else:
            ports = (
                int(settings.get('read1_port') or app_settings.zoe_chroma_read1_port),
                int(settings.get('read2_port') or app_settings.zoe_chroma_read2_port),
            )
        if not ports or len(set(ports)) != len(ports) or any(not 1 <= p <= 65535 for p in ports):
            raise ValueError('Specify one or more unique replica ports')
        self._clients, self._client_ports = ([], [])
        for port in ports:
            try:
                client = chromadb.HttpClient(host=host, port=port)
                client.heartbeat()
                self._clients.append(client)
                self._client_ports.append(port)
            except Exception:
                logger.exception('Replica %s unavailable at initialization', port)
        if not self._clients:
            raise RuntimeError('Replica mode enabled but no read replicas available; start servers and run the index builder')
    def _snapshot(self, client, version):
        records = {}
        for source, name in COLLECTION_NAMES.items():
            col = client.get_collection(name=collection_name(name, version))
            ids, texts, metas = _all_records(col)
            for doc_id, text, metadata in zip(ids, texts, metas):
                if doc_id in records:
                    raise RuntimeError(f'Duplicate ID across collections: {doc_id}')
                records[doc_id] = (text, metadata)
        return records
    def _reload_sparse(self, version):
        records = None
        verified = []
        for index, client in enumerate(self._clients):
            try:
                candidate = self._snapshot(client, version)
            except Exception:
                if self._chroma_mode != 'replica':
                    raise
                try:
                    client.heartbeat()
                except Exception:
                    logger.warning(
                        'Replica %s unavailable during refresh',
                        self._client_ports[index],
                        exc_info=True
                    )
                    continue
                raise
            if not candidate or (records is not None and candidate != records):
                raise RuntimeError('Empty or inconsistent generation')
            records = candidate
            verified.append(index)
        if not records:
            raise RuntimeError('No readable index generation')
        ids = sorted(records)
        texts = [records[i][0] for i in ids]
        metas = [records[i][1] for i in ids]
        return ids, texts, metas, BM25Okapi([tokenize(t) or ['__empty__'] for t in texts]), tuple(verified)
    def _read_current_manifest(self):
        with self._manifest_lock:
            try:
                stat = self._version_file.stat()
            except FileNotFoundError:
                self._manifest_stamp = self._manifest = None
                raise RetrievalUnavailable('Index manifest not found; run the index builder')
            stamp = (self._version_file, stat.st_mtime_ns, stat.st_size, stat.st_ino)
            if stamp != self._manifest_stamp:
                manifest = read_manifest(self._version_file)
                if manifest is None:
                    raise RuntimeError('Missing or legacy index manifest; rebuild the index')
                self._manifest = manifest
                self._manifest_stamp = stamp
            return self._manifest
    def _current_version(self):
        manifest = self._read_current_manifest()
        if not compatible(manifest, *self._embedding_identity, self._dimensions):
            raise RuntimeError('Incompatible index manifest; run the index builder with the configured embedding provider/model')
        return manifest['version']
    def cache_stats(self):
        with self._cache_lock:
            total = self._cache_hits + self._cache_misses
            return {'hits': self._cache_hits, 'misses': self._cache_misses,
                    'hit_rate': self._cache_hits / total if total else 0.0, 'entries': len(self._cache)}
    async def refresh_sparse_index(self):
        async with self._refresh_lock:
            version = await asyncio.to_thread(self._current_version)
            if self._bm25 is not None and version == self._cache_version:
                return self._index_count
            snapshot = await asyncio.to_thread(self._reload_sparse, version)
            with self._cache_lock:
                self._ids, self._texts, self._metadatas, self._bm25, self._verified_clients = snapshot
                self._index_count = len(self._ids)
                self._cache.clear()
                self._cache_version = version
            return self._index_count
    async def initialize(self, init_config: Dict[str, Any]=None) -> bool:
        self._unavailable = False
        if not CHROMA_AVAILABLE or not self._validate_config():
            logger.error('Missing dependency or vector source not registered')
            return False
        try:
            init_config = init_config or {}
            if init_config.get('vectorstore') is not None:
                raise ValueError('External vectorstore is not supported')
            settings = dict(self.config.config or {})
            settings.update(init_config)
            self.config.config = settings
            self._embedding_identity = resolve_embedding_config(settings.get('embedding_provider'), settings.get('embedding_model'))
            await asyncio.to_thread(self._connect)
            manifest = await asyncio.to_thread(self._read_current_manifest)
            if (manifest.get('embedding_provider'), manifest.get('embedding_model')) != self._embedding_identity:
                raise RuntimeError('Incompatible index embedding provider/model')
            self._embeddings = await asyncio.to_thread(create_embeddings, *self._embedding_identity)
            probe = await asyncio.to_thread(self._embeddings.embed_query, 'embedding dimension check')
            self._dimensions = len(probe)
            await self.refresh_sparse_index()
            if self._index_count == 0:
                raise RuntimeError('No documents in ChromaDB collections')
            self._initialized = True
            logger.info('Vector source ready: %d docs, mode=%s, clients=%d', self._index_count, self._chroma_mode, len(self._clients))
            return True
        except RetrievalUnavailable as exc:
            self._initialized = False
            self._unavailable = True
            logger.info('Vector retrieval unavailable: %s', exc)
            return False
        except Exception:
            self._initialized = False
            logger.exception('Vector source initialization failed')
            return False
    def _client_order(self, verified):
        with self._rr_lock:
            indices = tuple(range(len(self._clients))) if verified is None else verified
            start = self._rr_index % len(indices)
            self._rr_index += 1
            return indices[start:] + indices[:start]
    def _dense_search(self, vector, shards, version, candidates, where, lookup, metadatas, verified):
        for index in self._client_order(verified):
            client = self._clients[index]
            with self._rr_lock:
                self._route_counts[self._client_ports[index]] += 1
            try:
                dense_hits = []
                for source in shards:
                    col = client.get_collection(name=collection_name(COLLECTION_NAMES[source], version))
                    count = col.count()
                    if count == 0:
                        continue
                    result = col.query(query_embeddings=[vector], n_results=min(count, candidates), include=['distances'], **({'where': where} if where else {}))
                    for doc_id, distance in zip(result['ids'][0], result['distances'][0]):
                        if doc_id in lookup and metadata_matches(metadatas[lookup[doc_id]], where):
                            dense_hits.append((float(distance), doc_id))
                return dense_hits
            except Exception as exc:
                if self._chroma_mode != 'replica':
                    raise
                last_error = exc
                logger.warning('Replica %s query failed; trying remaining replicas', self._client_ports[index])
        raise RuntimeError('All verified read replicas failed') from last_error
    def _hybrid_search(self, question: str, k: int, where: Optional[dict], candidates: int, mode: str='hybrid', snapshot=None):
        version, ids, texts, metadatas, bm25, verified = snapshot
        if mode not in ('dense', 'sparse', 'hybrid'):
            raise ValueError(f'Unsupported retrieval mode: {mode}')
        if bm25 is None:
            raise RuntimeError('BM25 index is empty')
        query_tokens = tokenize(question)
        if not query_tokens:
            return []
        shards = _source_constraint(where)
        eligible = [i for i, meta in enumerate(metadatas) if meta.get('source_type') in shards and metadata_matches(meta, where)]
        lookup = {doc_id: i for i, doc_id in enumerate(ids)}
        dense_ids, sparse_ids = [], []
        if mode in ('dense', 'hybrid') and eligible:
            vector = self._embeddings.embed_query(question)
            if len(vector) != self._dimensions:
                raise RuntimeError('Query embedding dimensions changed')
            dense_hits = self._dense_search(vector, shards, version, candidates, where, lookup, metadatas, verified)
            dense_hits.sort(key=lambda x: (x[0], x[1]))
            dense_ids = list(dict.fromkeys((doc_id for _, doc_id in dense_hits)))[:candidates]
        scores = None
        if mode in ('sparse', 'hybrid'):
            scores = bm25.get_scores(query_tokens)
            ranked = sorted(eligible, key=lambda i: (-float(scores[i]), ids[i]))
            sparse_ids = [ids[i] for i in ranked if scores[i] > 0][:candidates]
        if mode == 'dense':
            selected = dense_ids[:k]
            ranking_scores = {doc_id: 1 / rank for rank, doc_id in enumerate(selected, 1)}
        elif mode == 'sparse':
            selected = sparse_ids[:k]
            ranking_scores = {doc_id: float(scores[lookup[doc_id]]) for doc_id in selected}
        else:
            ranking_scores = {}
            for ranking in (dense_ids, sparse_ids):
                for rank, doc_id in enumerate(ranking, 1):
                    ranking_scores[doc_id] = ranking_scores.get(doc_id, 0.0) + 1 / (60 + rank)
            selected = sorted(ranking_scores, key=lambda doc_id: (-ranking_scores[doc_id], doc_id))[:k]
        return [{'content': texts[lookup[doc_id]], 'metadata': metadatas[lookup[doc_id]], 'source': 'vector_db', 'score': ranking_scores[doc_id], 'id': doc_id} for doc_id in selected]
    async def query(self, query: str, context: Dict[str, Any]=None, **kwargs) -> List[Dict[str, Any]]:
        if not self._initialized:
            if self._unavailable:
                return []
            raise RuntimeError('Vectorstore not initialized')
        try:
            settings = self.config.config or {}
            k = int(kwargs.get('k', settings.get('k', 5)))
            if k <= 0:
                return []
            where = kwargs.get('filter')
            if where is None and context:
                where = context.get('filter')
            candidates = max(k, int(settings.get('hybrid_candidates', 20)))
            mode = kwargs.get('mode', 'hybrid')
            if where and len(where) > 1:
                where = {'$and': [{key: value} for key, value in where.items()]}
            if await asyncio.to_thread(self._current_version) != self._cache_version:
                await self.refresh_sparse_index()
            key = (query.strip(), k, candidates, mode, json.dumps(where, sort_keys=True, default=str))
            with self._cache_lock:
                version = self._cache_version
                snapshot = (version, self._ids, self._texts, self._metadatas, self._bm25, self._verified_clients)
                if self._cache_enabled and key in self._cache:
                    self._cache_hits += 1
                    return copy.deepcopy(self._cache[key])
                if self._cache_enabled:
                    self._cache_misses += 1
            results = await asyncio.to_thread(self._hybrid_search, query, k, where, candidates, mode, snapshot)
            current = await asyncio.to_thread(self._current_version) if self._cache_enabled else None
            with self._cache_lock:
                if self._cache_enabled and self._cache_version == version and current == version:
                    self._cache[key] = copy.deepcopy(results)
            return results
        except RetrievalUnavailable:
            return []
        except Exception:
            logger.exception('Vector query failed')
            raise
    async def health_check(self) -> Dict[str, Any]:
        if not self._initialized:
            return {'status': 'not_initialized', 'initialized': False}
        try:
            counts = {}
            for port, client in zip(self._client_ports, self._clients):
                counts[port] = sum((client.get_collection(name=collection_name(name, self._cache_version)).count() for name in COLLECTION_NAMES.values()))
            healthy = bool(counts) and all((v == self._index_count and v > 0 for v in counts.values()))
            return {'status': 'healthy' if healthy else 'stale_or_empty', 'document_count': self._index_count, 'bm25_document_count': self._index_count, 'chroma_mode': self._chroma_mode, 'client_counts': counts, 'replica_counts': counts if self._chroma_mode == 'replica' else {}, 'initialized': True, 'is_external': self._is_external}
        except Exception as error:
            return {'status': 'unhealthy', 'error': str(error)}
    async def close(self) -> None:
        self._initialized = False
        self._clients = []
        self._client_ports = []
        self._bm25 = None
        with self._cache_lock:
            self._cache.clear()
        self._embeddings = None
        self._cache_version = None
        self._verified_clients = None
        with self._manifest_lock:
            self._manifest_stamp = self._manifest = None
        self._ids, self._texts, self._metadatas = ([], [], [])
        logger.info('Vector source closed')
    @property
    def source_type(self) -> DataSourceType:
        return DataSourceType.VECTOR_DB
def create_vector_data_source(config: Optional[DataSourceConfig]=None) -> VectorDataSource:
    if config is None:
        config = DataSourceConfig(source_id='vector_db', source_type=DataSourceType.VECTOR_DB, priority=10)
    return VectorDataSource(config)
def evaluation_rank(test, results):
    field = 'source_key' if 'expected_source_keys' in test else 'parent_id'
    key = 'expected_source_keys' if field == 'source_key' else 'expected_parent_keys'
    if test.get('expected_source_type') == 'context' and field != 'source_key':
        raise ValueError('Context evaluation requires passage-level source keys')
    expected = test[key]
    expected = {expected} if isinstance(expected, str) else set(expected)
    if not expected:
        raise ValueError('Evaluation expected keys cannot be empty')
    return next((i for i, item in enumerate(results, 1)
                 if item['metadata'].get(field) in expected), None)


if __name__ == '__main__':
    async def main(benchmark=False, concurrency=5):
        path = Path(__file__).resolve().parent / 'evaluation_queries.json'
        with path.open(encoding='utf-8') as file:
            data = json.load(file)
        tests = data if isinstance(data, list) else data['queries']
        if not tests:
            raise ValueError('Evaluation dataset is empty')
        source = create_vector_data_source()
        if not await source.initialize():
            raise RuntimeError('Vector source initialization failed')
        async def evaluate(label, mode, filtered):
            hits = [0, 0, 0]
            mrr, latencies, compliant = (0.0, [], 0)
            for number, test in enumerate(tests, 1):
                category = test.get('expected_source_type')
                if filtered and (not category):
                    raise ValueError(f'Question {number}: missing expected_source_type')
                where = {'source_type': category} if filtered else None
                start = time.perf_counter()
                results = await source.query(test['query'], k=5, filter=where, mode=mode)
                latencies.append((time.perf_counter() - start) * 1000)
                if filtered and results and all((item['metadata'].get('source_type') == category for item in results)):
                    compliant += 1
                rank = evaluation_rank(test, results)
                if rank is not None:
                    hits[0] += rank <= 1
                    hits[1] += rank <= 3
                    hits[2] += rank <= 5
                    mrr += 1 / rank
            n = len(tests)
            p95 = sorted(latencies)[math.ceil(0.95 * n) - 1]
            print(f"\n{'=' * 48}\n{label}\n{'=' * 48}")
            print(f'Questions           : {n}')
            for kk, count in zip((1, 3, 5), hits):
                print(f'Hit@{kk}               : {count / n:.1%}')
            print(f'MRR@5               : {mrr / n:.3f}')
            print(f'Average latency     : {statistics.mean(latencies):.2f} ms')
            print(f'P95 latency         : {p95:.2f} ms')
            if filtered:
                print(f'Metadata compliance : {compliant}/{n} ({compliant / n:.1%})')
        try:
            cache_enabled = source._cache_enabled
            source._cache_enabled = False
            print('Embedding:', source._embedding_identity, 'dimensions:', source._dimensions)
            await evaluate('0. DENSE BASELINE', 'dense', False)
            await evaluate('1. UNFILTERED HYBRID (DENSE + BM25 + RRF)', 'hybrid', False)
            await evaluate('2. FILTERED HYBRID (DENSE + BM25 + RRF)', 'hybrid', True)
            print('\nHealth:', await source.health_check())
            if benchmark:
                questions = [item['query'] for item in tests]
                for active in dict.fromkeys((1, concurrency)):
                    source._route_counts.clear()
                    durations, errors = ([], 0)
                    sem = asyncio.Semaphore(active)
                    async def run_one(question):
                        nonlocal errors
                        async with sem:
                            begin = time.perf_counter()
                            results = await source.query(question, k=5, mode='hybrid')
                            durations.append((time.perf_counter() - begin) * 1000)
                            if not results:
                                errors += 1
                    begin = time.perf_counter()
                    await asyncio.gather(*(run_one(q) for q in questions))
                    elapsed = time.perf_counter() - begin
                    ordered = sorted(durations)
                    def pct(p):
                        return ordered[max(0, math.ceil(p * len(ordered)) - 1)]
                    print(f'\nUNCACHED BENCHMARK concurrency={active} | queries={len(questions)} | QPS={len(questions) / elapsed:.2f} | avg={statistics.mean(durations):.2f}ms | P95={pct(0.95):.2f}ms | P99={pct(0.99):.2f}ms | empty/failed={errors} | client routing={dict(source._route_counts)}')
                if cache_enabled:
                    source._cache_enabled = True
                    question = questions[0]
                    await source.query(question, k=5)
                    before = source.cache_stats()
                    start = time.perf_counter()
                    for _ in range(100):
                        await source.query(question, k=5)
                    print(f'Warm cache average: {(time.perf_counter()-start)*10:.3f} ms; before={before}; after={source.cache_stats()}')
        finally:
            await source.close()
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--concurrency', type=int, default=5)
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error('--concurrency must be positive')
    asyncio.run(main(benchmark=args.benchmark, concurrency=args.concurrency))
