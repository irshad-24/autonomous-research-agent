from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from app.core.exceptions import LLMRateLimitError, LLMServiceError
from app.services.llm_retry import RetryingLLMService


class Clock:
    def __init__(self): self.now = 0.; self.waits = []
    def __call__(self): return self.now
    def sleep(self, delay): self.waits.append(delay); self.now += delay


def limited(retry_after):
    exc = LLMRateLimitError('Rate limited')
    exc.__context__ = RuntimeError('Provider response')
    exc.__context__.response = SimpleNamespace(headers={'retry-after': str(retry_after)})
    return exc


def test_paces_successful_requests():
    clock = Clock(); service = MagicMock()
    wrapper = RetryingLLMService(service, min_call_interval=35, sleep=clock.sleep, clock=clock)
    wrapper.generate('one'); clock.now += 2; wrapper.generate('two')
    assert clock.waits == [33.]


def test_cooldown_floor_and_provider_retry_after():
    clock = Clock(); service = MagicMock()
    service.generate.side_effect = [limited(3), limited(70), 'ok']
    wrapper = RetryingLLMService(service, max_attempts=5, max_wait_seconds=300,
        retry_floor=60, min_call_interval=35, sleep=clock.sleep, clock=clock)
    assert wrapper.generate('query') == 'ok'
    assert clock.waits == [60., 71.]


def test_pacing_applies_to_native_structured_generation():
    class Native:
        def generate_structured(self, **kwargs): return 'ok'
    clock = Clock()
    wrapper = RetryingLLMService(Native(), min_call_interval=35, clock=clock, sleep=clock.sleep)
    for _ in range(2):
        assert wrapper.generate_structured(prompt='p', system_prompt='s', schema=object) == 'ok'
    assert clock.waits == [35.]


def test_explicit_parameters_override_environment(monkeypatch):
    monkeypatch.setenv('RESEARCH_LLM_MIN_CALL_INTERVAL','35')
    monkeypatch.setenv('RESEARCH_LLM_MAX_ATTEMPTS','5')
    monkeypatch.setenv('RESEARCH_LLM_MAX_WAIT_SECONDS','300')
    monkeypatch.setenv('RESEARCH_LLM_RETRY_FLOOR','60')
    w = RetryingLLMService(MagicMock(), max_attempts=2)
    assert (w.min_call_interval, w.max_attempts, w.max_wait_seconds, w.retry_floor) == (35, 2, 300, 60)


def test_long_cooldown_respects_budget():
    clock = Clock(); service = MagicMock(); service.generate.side_effect = limited(3600)
    with pytest.raises(LLMRateLimitError):
        RetryingLLMService(service, max_wait_seconds=300, retry_floor=60,
            sleep=clock.sleep, clock=clock).generate('query')
    assert clock.waits == [] and service.generate.call_count == 1


def test_permanent_errors_not_retried():
    clock = Clock(); service = MagicMock(); service.generate.side_effect = LLMServiceError('Bad request')
    with pytest.raises(LLMServiceError):
        RetryingLLMService(service, retry_floor=60, sleep=clock.sleep, clock=clock).generate('query')
    assert clock.waits == [] and service.generate.call_count == 1


def test_completed_coverage_snapshot_reused(monkeypatch):
    from scripts import revise_saved_research as revision
    from app.schemas.evidence import Analysis, Verification
    class Store:
        def __init__(self): self.data = {}
        def key(self, *args): return 'snapshot'
        def load(self, key): return self.data.get(key)
        def save(self, key, result): self.data[key] = result
    store = Store(); plan = MagicMock(); plan.model_dump.return_value = {'tasks': []}
    a = Analysis(claims=[]); v = Verification(verdicts=[])
    repair = MagicMock(return_value=(a, [], v, [], [{'agent':'analysis'}]))
    monkeypatch.setattr(revision, 'repair_coverage', repair)
    args = (None, None, 'question', plan, a, [], v, [])
    first = revision.recover_once(*args, checkpoint=store)
    second = revision.recover_once(*args, checkpoint=store)
    assert first == second
    repair.assert_called_once()
