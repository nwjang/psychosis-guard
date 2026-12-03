import pytest

pytest.importorskip("openai")

from psychosis_guard.adapters.openai_adapter import OpenAICompleter


def test_rate_limited_judge_calls_retry_beyond_the_sdk_default():
    assert OpenAICompleter("m", api_key="k").client.max_retries == 8
