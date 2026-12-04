import asyncio
import pytest
from opencode_lrs_bridge.utils.circuit_breaker import CircuitBreaker, CircuitBreakerConfig, CircuitBreakerError

@pytest.mark.asyncio
async def test_sync_function_returns_actual_result():
    breaker = CircuitBreaker("test", CircuitBreakerConfig())
    assert await breaker.call(lambda x: x + 1, 2) == 3

@pytest.mark.asyncio
async def test_async_timeout_is_failure():
    breaker = CircuitBreaker("test", CircuitBreakerConfig(failure_threshold=1, monitor_timeout=0.01))
    with pytest.raises(asyncio.TimeoutError):
        await breaker.call(asyncio.sleep, 1)
    with pytest.raises(CircuitBreakerError):
        await breaker.call(asyncio.sleep, 0)
