"""Shared embedding configuration and atomic index manifests."""
import json
import os
import re
import uuid
from pathlib import Path

from config import settings

DEFAULT_MODELS = {
    'openrouter': 'openai/text-embedding-3-small',
    'openai': 'text-embedding-3-small',
    'huggingface': 'sentence-transformers/all-MiniLM-L6-v2',
}


class RetrievalUnavailable(RuntimeError):
    """Expected absence of retrieval prerequisites."""


def resolve_embedding_config(provider=None, model=None):
    provider = (provider or settings.embedding_provider or 'openrouter').strip().lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f'Unsupported embedding provider: {provider}')
    model = (model or settings.embedding_model or DEFAULT_MODELS[provider]).strip()
    if not model:
        raise ValueError('Embedding model cannot be empty')
    return provider, model


def create_embeddings(provider=None, model=None):
    provider, model = resolve_embedding_config(provider, model)
    if provider == 'huggingface':
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise RuntimeError('Install requirements-local.txt for local embeddings') from exc
        return HuggingFaceEmbeddings(model_name=model)
    from langchain_openai import OpenAIEmbeddings
    key_name = 'OPENROUTER_API_KEY' if provider == 'openrouter' else 'OPENAI_API_KEY'
    key = (settings.provider_api_key(provider) or '').strip()
    if not key:
        raise RetrievalUnavailable(f'{key_name} is required for {provider} embeddings')
    options = {'base_url': 'https://openrouter.ai/api/v1', 'check_embedding_ctx_length': False} if provider == 'openrouter' else {}
    return OpenAIEmbeddings(model=model, api_key=key, **options)


def read_manifest(path):
    if not path.exists():
        return None
    raw = path.read_text(encoding='utf-8').strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Old plaintext generation markers cannot establish embedding identity.
        if re.fullmatch(r'[a-f0-9]{32}', raw):
            return None
        raise RuntimeError(f'Invalid index manifest: {path}')
    if not isinstance(data, dict) or not re.fullmatch(r'[a-f0-9]{32}', str(data.get('version', ''))):
        raise RuntimeError(f'Invalid index generation: {path}')
    if not isinstance(data.get('embedding_dimensions'), int) or data['embedding_dimensions'] <= 0:
        raise RuntimeError(f'Invalid embedding dimensions: {path}')
    return data


def compatible(manifest, provider, model, dimensions):
    return bool(manifest and (manifest.get('embedding_provider'), manifest.get('embedding_model'),
                              manifest.get('embedding_dimensions')) == (provider, model, dimensions))


def write_manifest(path, version, provider, model, dimensions, *, history=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{uuid.uuid4().hex}.tmp')
    data = dict(version=version, embedding_provider=provider, embedding_model=model,
                embedding_dimensions=dimensions)
    if history is not None:
        data['history'] = history
    try:
        temporary.write_text(json.dumps(data, sort_keys=True), encoding='utf-8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return version
