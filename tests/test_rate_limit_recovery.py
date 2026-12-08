import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.agents.research_intelligence import AnalysisAgent, FactCheckerAgent, source_payload, select_analysis_sources
from app.core.exceptions import LLMRateLimitError, LLMServiceError
from app.schemas.evidence import Source, TaskFinding, Analysis
from app.services.llm_retry import RetryingLLMService


def limited(headers=None):
    error = LLMRateLimitError('Rate limit exceeded.')
    if headers is not None:
        original = RuntimeError('Provider rejected the request.')
        original.response = SimpleNamespace(headers=headers)
        error.__context__ = original
    return error


def test_retry_after_and_success():
    service = MagicMock()
    service.generate.side_effect = [limited({'retry-after':'2.5'}), 'ok']
    sleep = MagicMock()
    result = RetryingLLMService(service, sleep=sleep).generate('query')
    assert result == 'ok'
    assert service.generate.call_count == 2
    sleep.assert_called_once_with(3.5)


def test_exhausted_retries_are_bounded():
    service = MagicMock()
    service.generate.side_effect = limited()
    sleep = MagicMock()
    with pytest.raises(LLMRateLimitError):
        RetryingLLMService(service, sleep=sleep).generate('query')
    assert service.generate.call_count == 3
    assert [c.args[0] for c in sleep.call_args_list] == [30.0, 60.0]


def test_long_provider_cooldown_is_not_ignored():
    service = MagicMock()
    service.generate.side_effect = limited({'retry-after':'3600'})
    sleep = MagicMock()
    with pytest.raises(LLMRateLimitError):
        RetryingLLMService(service, sleep=sleep).generate('query')
    sleep.assert_not_called()
    service.generate.assert_called_once()


def test_permanent_error_is_not_retried():
    service = MagicMock()
    service.generate.side_effect = LLMServiceError('Bad request')
    sleep = MagicMock()
    with pytest.raises(LLMServiceError):
        RetryingLLMService(service, sleep=sleep).generate('query')
    sleep.assert_not_called()
    service.generate.assert_called_once()


def finding(i):
    return TaskFinding(task_id=f'T{i}', search_query='test', status='completed',
        sources=[Source(source_id=f'S{i}{j}', url=f'https://example.com/{i}/{j}', title='Test',
                        content='Useful evidence. ' * 100, retrieved_at='2026-12-07') for j in range(3)])


def llm_response(content):
    return SimpleNamespace(content=json.dumps(content), model='mock', latency_seconds=0.1,
                           token_usage=SimpleNamespace(model_dump=lambda: {}), finish_reason='stop')


def test_source_budget_preserves_original_evidence():
    findings = [finding(i) for i in range(6)]
    selected = select_analysis_sources(findings)
    payload = source_payload(selected)
    assert len(payload) == 12
    assert all(len(row['content']) <= 500 for row in payload)
    assert len(findings[0].sources) == 3
    assert len(findings[0].sources[0].content) > 500


def test_analysis_discloses_bounded_coverage():
    service = MagicMock()
    service.generate.return_value = llm_response({'claims':[], 'gaps':[]})
    result, _ = AnalysisAgent(service).analyze('test', [finding(1)])
    data = json.loads(service.generate.call_args.kwargs['prompt'])
    assert len(data['sources']) == 2
    assert 'bounded subset' in result.gaps[0]


def test_verifier_only_receives_cited_sources():
    service = MagicMock()
    service.generate.return_value = llm_response({'verdicts':[{'claim_id':'C1','status':'supported','reason':'Evidence','evidence':[{'source_id':'S10','quote':'Useful evidence.'}]}]})
    a = Analysis.model_validate({'claims':[{'claim_id':'C1','text':'Useful evidence.','source_ids':['S10']}]})
    result, _ = FactCheckerAgent(service).verify(a, [finding(1), finding(2)])
    data = json.loads(service.generate.call_args.kwargs['prompt'])
    assert [s['source_id'] for s in data['sources']] == ['S10']
    assert result.verdicts[0].status == 'supported'
