"""Related domain regressions with shared imports and explicit fixtures."""

import pytest

from agent.operations.flags import CANDIDATE_FLAGS, FeatureFlags, Flag, MemoryFlagStore


@pytest.mark.asyncio
async def test_unconfigured_flags_default_off_and_candidates_are_unique():
    flags = FeatureFlags(MemoryFlagStore())

    assert len(CANDIDATE_FLAGS) == len(set(CANDIDATE_FLAGS)) == 6
    assert not await flags.is_on("responder_strict", tenant_id="tenant-1")
    assert not (await flags.get("responder_strict")).enabled


@pytest.mark.asyncio
async def test_rollout_is_stable_by_flag_and_tenant_then_can_be_rolled_back():
    store = MemoryFlagStore()
    flags = FeatureFlags(store)
    await flags.set(Flag("responder_strict", enabled=True, rollout_pct=37))
    before = {
        f"tenant-{index}": await flags.is_on(
            "responder_strict", tenant_id=f"tenant-{index}"
        )
        for index in range(100)
    }

    assert 0 < sum(before.values()) < 100
    assert before == {
        tenant: await FeatureFlags(store).is_on("responder_strict", tenant_id=tenant)
        for tenant in reversed(list(before))
    }
    await flags.set(Flag("responder_strict", enabled=True, rollout_pct=0))
    assert not any(
        [await flags.is_on("responder_strict", tenant_id=tenant) for tenant in before]
    )
    await flags.set(Flag("responder_strict", enabled=True, rollout_pct=100))
    assert all(
        [await flags.is_on("responder_strict", tenant_id=tenant) for tenant in before]
    )
    await flags.set(Flag("responder_strict", enabled=False, rollout_pct=100))
    assert not await flags.is_on("responder_strict", tenant_id="tenant-1")


@pytest.mark.parametrize("pct", [-1, 101, 5.5, True])
def test_invalid_rollout_is_rejected(pct):
    with pytest.raises(ValueError, match="rollout_pct"):
        Flag("test", enabled=True, rollout_pct=pct)


@pytest.mark.asyncio
async def test_tenant_id_and_flag_name_are_required():
    flags = FeatureFlags(MemoryFlagStore())
    with pytest.raises(ValueError, match="tenant_id"):
        await flags.is_on("test", tenant_id=" ")
    with pytest.raises(ValueError, match="flag name"):
        await flags.get(" ")


@pytest.mark.asyncio
async def test_offline_canary_ramp_kill_switch_and_cohort_recovery():
    flags = FeatureFlags(MemoryFlagStore())
    tenants = [f"synthetic-{i:03d}" for i in range(200)]
    async def cohort() -> set[str]:
        return {tenant for tenant in tenants if await flags.is_on("planner_v2", tenant_id=tenant)}

    await flags.set(Flag("planner_v2", enabled=True, rollout_pct=10))
    canary = await cohort()
    await flags.set(Flag("planner_v2", enabled=True, rollout_pct=30))
    ramp = await cohort()
    assert 0 < len(canary) < len(ramp) < len(tenants)
    assert canary <= ramp
    await flags.set(Flag("planner_v2", enabled=False, rollout_pct=30))
    assert await cohort() == set()
    await flags.set(Flag("planner_v2", enabled=True, rollout_pct=10))
    assert await cohort() == canary
