"""Challenge Hypervolt ownership recovery across outages, interventions and rediscovery."""

from tempfile import TemporaryDirectory
from unittest.mock import patch

from storage import StorageLocalFiles
from tests.test_hypervolt import SWITCH, V3_ID
from tests.test_hypervolt_authority import ChargerRun, DOCUMENT, exercise
from tests.test_infra import run_async

CONTROL = "switch.predbat_hypervolt_control"
NEUTRAL = {"control_enabled": True, "released": []}


async def _failed_read(run, second):
    """Fail one controller read while allowing independent inspection at the mock socket."""
    load = run.storage.load
    failed = False

    async def fail_once(*key):
        """Keep the underlying pair available to subsequent real reads."""
        nonlocal failed
        if key == DOCUMENT and not failed:
            failed = True
            raise OSError("ownership temporarily unavailable")
        return await load(*key)

    with patch.object(run.storage, "load", fail_once):
        await run.tick(second)
    assert failed
    attributes = run.api.charger_attributes(run.transport.chargers[V3_ID], "status")
    assert attributes["ownership_storage"] == "unverified" and attributes["automatic_release_blocked"]


async def _record_pause(run, retry=False):
    """Admit a real pause while the older ledger cannot be read, then interrupt delivery."""
    run.initial = "released"
    await _failed_read(run, 0)
    if retry:
        run.seconds = 5
        with patch.object(run.storage, "save", return_value=False):
            await run.api.switch_event(SWITCH, "turn_off")
        assert not (await run.storage.load(*DOCUMENT)).get("_veto")
        before = run.api.charger_attributes(run.transport.chargers[V3_ID], "status")
    run.seconds = 10
    await run.api.switch_event(SWITCH, "turn_off")
    assert (await run.storage.load(*DOCUMENT)).get("_veto", {}).get(V3_ID) == "pause"
    if retry:
        after = run.api.charger_attributes(run.transport.chargers[V3_ID], "status")
        assert before["ownership_restrictions_unsaved"] and not after["ownership_restrictions_unsaved"]
    assert not run.commands()


async def _restore_pause(run, drawing):
    """An unowned protective STOP must never replace a stronger user pause on disk."""
    await _failed_read(run, 0)
    run.seconds = 15
    run.plan()
    run.report("default", charging=drawing)
    await run.tick(30)
    assert (await run.storage.load(*DOCUMENT))["_veto"][V3_ID] == "pause"
    run.seconds = 55
    run.report("released")
    await run.tick(60)
    run.seconds = 75
    run.report("default")
    run.plan()
    await run.tick(90)
    run.seconds = 115
    run.report("released")
    await run.tick(120)
    run.seconds = 135
    run.plan(600)
    await run.tick(150)
    # The receipt now restores the pending pause before the first default permission, even at idle.
    assert run.commands() == [(0, "STOP"), (90, "STOP")], run.frames
    saved = await run.storage.load(*DOCUMENT)
    assert saved["manual_pauses"] == [V3_ID] and not saved["released"]


async def _disable(run, manual):
    """An explicit global disable still leaves the user's own STOP available."""
    run.initial = "released"
    await _failed_read(run, 0)
    run.seconds = 5
    await run.api.switch_event(CONTROL, "turn_off")
    if manual:
        await run.api.switch_event(SWITCH, "turn_off")
    run.seconds = 15
    run.plan()
    run.report("default", charging=True)
    await run.tick(30)
    await _failed_read(run, 60)
    assert run.commands() == ([(60, "STOP")] if manual else []), run.frames
    run.seconds = 75
    run.report("released" if manual else "default")
    run.plan(600)
    await run.tick(90)
    await run.tick(120)
    saved = await run.storage.load(*DOCUMENT)
    assert saved["control_enabled"] is False and not saved["released"]
    assert bool(saved.get("manual_pauses")) == manual
    assert run.commands() == ([(60, "STOP")] if manual else [])


async def _rediscover(run, omit):
    """An observed default cancels an older STOP even across a missing inventory entry."""
    run.omit = omit
    with patch.object(run.storage, "load", side_effect=OSError("unavailable")):
        await run.tick(0)
        assert run.transport.chargers[V3_ID].release_state == "default"
        run.seconds = 15
        run.plan(600)
        for second in range(30, 3600, 30):
            run.seconds = second - 5
            if V3_ID in run.transport.chargers:
                run.report("released")
            await run.tick(second)
    assert (V3_ID not in run.transport.chargers) == omit
    connect = run.transport._start_link

    def return_paused(link):
        """Supply fresh permission on the replacement socket."""
        connect(link)
        run.report("released")

    with patch.object(run.transport, "_start_link", return_paused):
        await run.tick(3600)
    run.seconds = 3615
    run.plan(600)
    await run.tick(3630)
    await run.tick(3660)
    assert not run.commands(), run.frames
    saved = await run.storage.load(*DOCUMENT)
    assert not saved["released"] or V3_ID in saved["uncertain_stops"]


async def _provider_swap(run):
    """A new provider with a neutral file cannot inherit a live claim from its predecessor."""
    await run.owned()
    with TemporaryDirectory() as root:
        replacement = StorageLocalFiles(root, print)
        assert await replacement.save(*DOCUMENT, NEUTRAL)
        run.api.base.components.components["storage"] = run.storage = replacement
        run.seconds = 75
        run.report("released")
        run.plan(600)
        for second in (90, 120):
            await run.tick(second)
            attributes = run.api.charger_attributes(run.transport.chargers[V3_ID], "status")
            assert attributes["ownership_storage"] == "unverified" and attributes["automatic_release_blocked"]
        assert run.commands() == [(30, "STOP")]
        assert await replacement.load(*DOCUMENT) == NEUTRAL


async def _provider_gap(run, housekeeping):
    """A pause during a storage outage must also survive a gap shorter than a read retry."""
    await run.owned()
    run.api.base.components.components["storage"] = None
    run.seconds = 75
    run.report("released")
    run.plan(600)
    await run.tick(90)
    if housekeeping:
        await run.tick(120)
    run.seconds += 5
    await run.api.switch_event(SWITCH, "turn_off")
    run.api.base.components.components["storage"] = run.storage
    if housekeeping:
        await run.tick(150)
    await run.tick(180 if housekeeping else 120)
    assert run.commands() == [(30, "STOP")], run.frames
    saved = await run.storage.load(*DOCUMENT)
    assert saved["manual_pauses"] == [V3_ID] and not saved["released"]


async def _permission_frames(run, changed):
    """Observe a distinct permission change between evaluations and interrupt recovery."""
    run.initial = "released"
    await _failed_read(run, 0)
    if changed:
        run.seconds = 5
        await run.frame(method="sync.apply", params=[{"release_state": "default"}])
    run.seconds = 10
    await run.frame(method="sync.apply", params=[{"release_state": "released"}])
    run.seconds = 15
    run.plan(600)
    await run.tick(30)
    assert not run.commands()


async def _after_frames(run, changed):
    """Only an uninterrupted confirmed pause can still authorise a release."""
    run.initial = "released"
    await run.tick(0)
    run.seconds = 15
    run.plan(600)
    await run.tick(30)
    await run.tick(60)
    assert run.commands() == ([] if changed else [(30, "ALLOW")]), run.frames


async def _contradictory_draw(run, change):
    """A pause never weakens STOP protection. Recheck fresh draw and eligibility after I/O."""
    run.initial = "released"
    await _failed_read(run, 0)
    if change == "manual":
        run.seconds = 5
        await run.api.switch_event(SWITCH, "turn_off")
    run.seconds = 15
    run.plan(600 if change == "manual" else 0)
    run.report("released", charging=True)
    save = run.storage.save
    changed = False

    async def intervene(module, filename, data):
        """Change the reason for stopping while a real receipt is being saved."""
        nonlocal changed
        saved = await save(module, filename, data)
        if filename == "control_veto" and change in ("eligible", "idle"):
            changed = True
            if change == "eligible":
                run.plan(600)
                run.api.charger_control_refresh_windows(run.now())
                assert run.api.charger_control_should_charge(1, run.now())
            else:
                run.report("released")
        return saved

    with patch.object(run.storage, "save", intervene):
        await run.tick(30)
    assert changed == (change in ("eligible", "idle"))
    assert run.commands() == ([] if changed else [(30, "STOP")]), run.frames
    assert not (await run.storage.load(*DOCUMENT))["released"]


def _case(case, *args, previous=None, interruption=None):
    """Restart with the same real files and a fresh component and transport."""
    with TemporaryDirectory() as root:
        storage = StorageLocalFiles(root, print)
        assert run_async(storage.save(*DOCUMENT, NEUTRAL))
        if previous:
            run_async(exercise(previous, storage=storage))
        if interruption:
            run_async(exercise(interruption, *args, storage=StorageLocalFiles(root, print)))
        run_async(exercise(case, *args, storage=StorageLocalFiles(root, print)))


async def _restrict(run, pause):
    """Accept a restriction with no readable ownership pair."""
    run.initial = "released"
    await run.tick(0)
    run.seconds = 5
    await run.api.switch_event(SWITCH if pause else CONTROL, "turn_off")
    await run.tick(60)
    assert not run.commands()


async def _still_unverified(run, pause):
    """Preserve the restriction through another restart without acquiring ownership."""
    run.initial = "released"
    await run.tick(0)
    run.seconds = 75
    run.plan(600 if pause else 0)
    run.report("default", charging=True)
    await run.tick(90)
    assert run.commands() == ([(90, "STOP")] if pause else []), run.frames
    assert not run.api.ownership_ready() and not run.api.released_by_predbat
    assert await run.storage.load("hypervolt", "control_veto") == ({V3_ID: "pause"} if pause else {"control": "disable", V3_ID: "stop"})


def run_hypervolt_outage_tests(my_predbat):
    """Run outage cases and paired controls without a live account."""
    for pause in (False, True):
        with TemporaryDirectory() as root:
            for case in (_restrict, _still_unverified):
                run_async(exercise(case, pause, storage=StorageLocalFiles(root, print)))
    _case(_record_pause, True)
    _case(_provider_swap)
    for active in (False, True):
        _case(_restore_pause, active, previous=_record_pause)
        _case(_disable, active)
        _case(_rediscover, active, previous=ChargerRun.owned)
        _case(_provider_gap, active)
        _case(_after_frames, active, previous=ChargerRun.owned, interruption=_permission_frames)
    for change in ("none", "manual", "eligible", "idle"):
        _case(_contradictory_draw, change)
    return False
