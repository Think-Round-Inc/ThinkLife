"""Passage-level context evaluation regression tests."""
import json
from pathlib import Path
import pytest
from brain.data_sources.vector_db import evaluation_rank
from agents.zoe.utils.knowledge_index_builder import load_context_txt


def test_unrelated_context_does_not_count_as_hit():
    test = {'expected_source_type': 'context', 'expected_parent_keys': ['context'],
            'expected_source_keys': ['context:44']}
    unrelated = {'metadata': {'parent_id': 'context', 'source_key': 'context:19'}}
    relevant = {'metadata': {'parent_id': 'context', 'source_key': 'context:44'}}
    assert evaluation_rank(test, [unrelated]) is None
    assert evaluation_rank(test, [unrelated, unrelated, relevant]) == 3


def test_parent_matching_preserved():
    assert evaluation_rank({'expected_parent_keys': ['knowledge:0']},
                           [{'metadata': {'parent_id': 'knowledge:0'}}]) == 1


def test_context_requires_passage_keys():
    with pytest.raises(ValueError, match='passage-level'):
        evaluation_rank({'expected_source_type': 'context', 'expected_parent_keys': ['context']}, [])


def test_context_mappings_exist():
    path = Path(__file__).resolve().parents[1] / 'brain/data_sources/evaluation_queries.json'
    questions = json.loads(path.read_text(encoding='utf-8'))
    keys = {doc.metadata['source_key'] for doc in load_context_txt()}
    assert len(questions) == 65
    context = [q for q in questions if q['expected_source_type'] == 'context']
    assert len(context) == 10
    for q in context:
        assert q['expected_source_keys']
        assert set(q['expected_source_keys']) <= keys
