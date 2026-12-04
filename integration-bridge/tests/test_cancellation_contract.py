import asyncio
import pytest
from opencode_lrs_bridge.utils.timeout_handler import CancellationManager, TimeoutError

@pytest.mark.asyncio
async def test_duplicate_name_preserves_original_task():
    manager = CancellationManager()
    blocker = asyncio.Event()
    first = asyncio.create_task(manager.execute_with_cancellation("same", blocker.wait()))
    await asyncio.sleep(0)
    with pytest.raises(ValueError, match="already active"):
        await manager.execute_with_cancellation("same", asyncio.sleep(0))
    assert manager.get_active_operations() == ["same"]
    blocker.set()
    await first
    assert manager.get_active_operations() == []

@pytest.mark.asyncio
async def test_zero_timeout_not_ignored():
    manager = CancellationManager()
    with pytest.raises(TimeoutError):
        await manager.execute_with_cancellation("zero", asyncio.sleep(1), timeout=0)
    assert manager.get_active_operations() == []
