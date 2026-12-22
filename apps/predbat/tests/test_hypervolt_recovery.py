"""Prove recovery and commissioning at the Hypervolt controller, file and wire boundaries."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from car_charger_control import ChargerControlDeferred
from hypervolt import release_command
from storage import StorageLocalFiles
from tests.test_hypervolt import OTHER_ID, PLAN_INSIDE, SWITCH, V3_ID, _charger, _control_component, _requests, CONTROL_NOW
from tests.test_hypervolt_authority import DOCUMENT, exercise
from tests.test_hypervolt_integrity import CONTROL
from tests.test_infra import run_async

OFF = {"control_enabled": False, "released": []}
OWNED = {"control_enabled": True, "released": [V3_ID], "held_cars": {V3_ID: 1}}


async def _unverified(run):
    """Offer good permission and a fresh cheap plan to every release route without a trustworthy record."""
    run.initial = "released"
    await run.tick(0)
    run.seconds = 15
    run.plan(600)
    await run.tick(30)
    api = run.api
    attrs = api.charger_attributes(run.transport.chargers[V3_ID], "charging_switch")
    assert attrs["ownership_storage"] == "unverified" and attrs["recovery_required"]
    assert attrs["automatic_release_blocked"] and not attrs["automatic_stop_confirmed"]
    assert not api.control_state_loaded and not api.charger_control_enabled
    charger = run.transport.chargers[V3_ID]
    # Even a stale in-memory claim must fail at the transmission gate.
    api.released_by_predbat.add(V3_ID)
    api.held_cars[V3_ID] = 1
    for attempt in (api.charger_control_release_one(charger, True), api.send_command(charger, release_command(True)), api.charger_control_send(charger, True, 1)):
        try:
            await attempt
        except ChargerControlDeferred:
            continue
        raise AssertionError("release was not deferred")
    hold = {"car": 1, "saved": {"release_state": "default"}, "stopped": True, "end": run.now().isoformat()}
    api.charger_control_force_holds[V3_ID] = hold
    try:
        await api.charger_control_force_resume(charger, hold["saved"])
    except ChargerControlDeferred:
        pass
    else:
        raise AssertionError("export recovery was not deferred")
    await api.switch_event(SWITCH, "turn_on")
    await run.tick(60)
    assert not run.commands() and not await api.save_control_state(), run.frames


def _invalid_records():
    """Fail closed across two cold starts without ever filling in a missing file."""
    for kind in ("absent", "no_meta", "no_yaml", "empty", "syntax", "type", "incomplete", "bad_car", "bad_receipt", "pending"):
        with TemporaryDirectory() as root:
            cache = Path(root, "cache")
            store = StorageLocalFiles(root, print)
            data = cache / "hypervolt_control_state.yaml"
            if kind != "absent":
                assert run_async(store.save(*DOCUMENT, OWNED))
            if kind == "no_meta":
                data.with_suffix(".meta").unlink()
            elif kind == "no_yaml":
                data.unlink()
            elif kind == "empty":
                data.write_text("")
            elif kind == "syntax":
                data.write_text("control_enabled: [")
            elif kind == "type":
                data.write_text(yaml.safe_dump(dict(OWNED, manual_pauses=[None])))
            elif kind == "incomplete":
                data.write_text(yaml.safe_dump({"released": []}))
            elif kind == "bad_car":
                data.write_text(yaml.safe_dump(dict(OWNED, held_cars={V3_ID: True})))
            elif kind == "bad_receipt":
                data.with_suffix(".veto").write_text('{"control":"pause"}')
            elif kind == "pending":
                data.write_text(yaml.safe_dump(dict(OWNED, pending_stops=[OTHER_ID])))
            original = {p.name: p.read_bytes() for p in cache.iterdir()}
            for _ in range(2):
                run_async(exercise(_unverified, storage=StorageLocalFiles(root, print)))
                assert {p.name: p.read_bytes() for p in cache.iterdir()} == original, kind


async def _commission(run):
    """A deliberate neutral OFF record permits subsequent individual control and genuine automation."""
    await run.tick(0)
    assert run.api.base.get_state_wrapper(CONTROL) == "off"
    await run.api.switch_event(CONTROL, "turn_on")
    run.seconds = 15
    run.plan()
    await run.tick(60)
    await run.tick(120)
    run.seconds = 135
    run.report("released")
    run.plan(600)
    await run.tick(150)
    assert run.commands() == [(60, "STOP"), (150, "ALLOW")], run.frames
    assert run.at_send[0]["pending_stops"] == run.at_send[1]["pending_allows"] == [V3_ID]
    await run.tick(180)
    saved = await run.storage.load(*DOCUMENT)
    assert saved["control_enabled"] and not saved["released"] and not saved.get("pending_allows"), saved


async def _sync_error(run):
    """A pause published by rename must still veto a later ALLOW after failed directory sync."""
    run.initial = "released"
    await run.tick(0)
    run.seconds = 15
    run.plan(600)
    with patch("storage._sync_directory", side_effect=OSError("directory sync failed")):
        await run.api.switch_event(SWITCH, "turn_off")
    assert (await run.storage.load(*DOCUMENT))["manual_stop_due"] == [V3_ID]
    await run.tick(30)
    await run.tick(60)
    assert not run.commands()
    assert (await run.storage.load(*DOCUMENT))["manual_pauses"] == [V3_ID]
    assert run.api.charger_attributes(run.transport.chargers[V3_ID], "charging_switch")["automatic_release_blocked"]
    await run.api.switch_event(SWITCH, "turn_on")
    await run.tick(120)
    assert run.commands() == [(120, "ALLOW")]
    assert not (await run.storage.load(*DOCUMENT)).get("manual_pauses")


def _independent():
    """A pause added during storage recovery blocks only its own device after reconciliation."""
    with TemporaryDirectory() as root:
        store = StorageLocalFiles(root, print)
        assert run_async(store.save(*DOCUMENT, dict(OWNED, released=[V3_ID, OTHER_ID], held_cars={V3_ID: 0, OTHER_ID: 1})))
        assert run_async(store.save("hypervolt", "control_veto", {V3_ID: "pause"}))
        assert not run_async(store.save(*DOCUMENT, OFF)), "unread pause must not be erased"
        chargers = [_charger(key, release_state="released", pilot_status="B") for key in (V3_ID, OTHER_ID)]
        component = _control_component({0: PLAN_INSIDE, 1: PLAN_INSIDE}, chargers, storage=StorageLocalFiles(root, print))
        run_async(component.control_tick(CONTROL_NOW))
        assert _requests(component) == [(OTHER_ID, "sync.apply", {"release": False})], _requests(component)
        saved = run_async(store.load(*DOCUMENT))
        assert saved["manual_pauses"] == [V3_ID] and not saved.get("_veto") and not saved["released"]


def run_hypervolt_recovery_tests(my_predbat):
    """Rehearse cold starts and deliberate commissioning on real temporary storage."""
    _invalid_records()
    _independent()
    for scenario, seed in ((_commission, OFF), (_sync_error, OWNED)):
        with TemporaryDirectory() as root:
            assert run_async(StorageLocalFiles(root, print).save(*DOCUMENT, seed))
            run_async(exercise(scenario, storage=StorageLocalFiles(root, print)))
    return False
