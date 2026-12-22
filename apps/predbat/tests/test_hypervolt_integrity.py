"""Run the mapped Hypervolt controller across a failed ownership read and two tariff plans."""

from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timedelta
from tempfile import TemporaryDirectory
from unittest.mock import patch

import storage
from tests import test_hypervolt_authority as authority
from tests.test_hypervolt import CONTROL_TZ, SWITCH, V3_ID
from tests.test_hypervolt_authority import DOCUMENT, SLOT, exercise
from tests.test_infra import run_async
from tests.test_plan_execute_split import _patch_pipeline, _quiet_bookkeeping

CONTROL = "switch.predbat_hypervolt_control"
SUPPLIER = "binary_sensor.edf_dispatch"
BOOT = CONTROL_TZ.localize(datetime(2026, 12, 15, 20, 54, 12))
NO_DISPATCH = {"is_charger": False, "planned_dispatches": [], "completed_dispatches": []}


async def commission(run, scenario):
    """Persist the user's actual switch event, then restart before a queued STOP can be delivered."""
    if scenario == "owned":
        await run.owned()
        return
    await run.tick(0)
    run.seconds = 5
    if scenario == "pause":
        await run.api.switch_event(SWITCH, "turn_off")
        assert run.api.pause_queued(SWITCH)
        saved = await run.storage.load(*DOCUMENT)
        assert saved["manual_pauses"] == saved["manual_stop_due"] == [V3_ID]
    elif scenario == "disabled":
        await run.api.switch_event(CONTROL, "turn_off")
        await run.tick(60)
        assert (await run.storage.load(*DOCUMENT))["control_enabled"] is False
    assert not run.commands()


def schedule(run, base, stack):
    """Use the timer and real car planner with synthetic prices and a simulated battery inverter."""
    _quiet_bookkeeping(base)
    base.components = run.api.base.components
    run.api.base = base
    run.api.args = base.args
    base.local_tz = CONTROL_TZ
    base.args.update(num_cars=2, hypervolt_car_index=1, octopus_intelligent_slot=[SUPPLIER])
    base.args_from_apps_yaml = deepcopy(base.args)
    base.num_cars = 2
    base.set_read_only = base.set_read_only_axle = base.prediction_started = False
    base.car_charging_soc = [0, 10]
    base.car_charging_plan_max_price = [7, 7]
    base.car_charging_plan_smart = [False, False]
    base.car_charging_plan_time = ["07:00:00"] * 2
    base.car_charging_rate = [2.2, 6.9]
    base.car_charging_loss = 0.95
    base.car_charging_limit = [40, 75]
    base.set_state_wrapper(SUPPLIER, "off", NO_DISPATCH)
    base.rate_import = {1255: 32.16, 1260: 6.66}
    base.ha_interface.websocket_active = True
    base.run_list = []
    base.run_every(base.run_time_loop, BOOT + timedelta(seconds=48), 300)
    update = base.update_pred
    outcomes = []

    def predict(scheduled):
        """Pin the scheduler's wall clock without replacing its planning or acceptance checks."""
        assert scheduled and base.prediction_started
        outcomes.append(update(scheduled=True, plan_at=run.now()))

    def fetch():
        """Price this five-minute window alongside a cheaper overnight alternative."""
        base.read_car_dispatches(SUPPLIER, save=True)
        start = base.minutes_now
        rates = [{"start": start, "end": start + 5, "average": base.rate_import[start]}, {"start": 1470, "end": 1500, "average": 6.66}]
        base.car_charging_slots = [[], base.plan_car_charging(1, rates)]
        base.publish_car_plan()
        return True

    for method in ("check_entity_refresh", "_post_run_bookkeeping"):
        stack.enter_context(patch.object(base, method))
    stack.enter_context(patch.object(base, "update_pred", new=predict))
    mocks = _patch_pipeline(base, stack, real_time=True)
    mocks["fetch_sensor_data"].side_effect = fetch
    return outcomes


async def tariff_cycle(run, base, outcomes, second, price):
    """Plan one second after the five-minute boundary and run the controller eleven seconds later."""
    run.seconds = second - 11
    base.record_local_dispatch(SUPPLIER, NO_DISPATCH, run.now() - timedelta(seconds=1))
    base.update_pending = False
    before = len(outcomes)
    await base.timer_tick(run.now())
    assert len(outcomes) == before + 1 and outcomes[-1]["executed"], outcomes
    assert base.plan_valid and base.accepted_charger_plan and run.api.car_mapping.fresh()
    assert base.rate_import[base.minutes_now] == price
    assert base.get_state_wrapper(SLOT) == ("on" if price < 7 else "off")
    run.seconds = second
    assert run.api.charger_control_should_charge(1, run.now()) == (price < 7)
    run.report(run.transport.chargers[V3_ID].release_state)
    await run.tick(second)
    await run.tick(second + 30)
    await run.tick(second + 60)
    return base.get_state_wrapper(SWITCH, raw=True)


async def restart(run, base, scenario, fault, observer):
    """Observe the first read failure, a valid retry and the next eligible start."""
    failed = False
    original = storage.aiofiles.open

    def fail_once(path, mode, *args, **kwargs):
        """Inject one read error into the actual ownership pair."""
        nonlocal failed
        if fault and not failed and str(path).endswith("hypervolt_control_state." + fault) and mode == "r":
            failed = True
            raise OSError("Transient ownership read failure")
        return original(path, mode, *args, **kwargs)

    with ExitStack() as stack:
        if scenario == "owned":
            run.initial = "released"
        outcomes = schedule(run, base, stack)
        prior = await observer.load(*DOCUMENT)
        with patch.object(storage.aiofiles, "open", fail_once):
            await run.tick(0)
        assert failed == bool(fault)
        boot = base.get_state_wrapper(SWITCH, raw=True)
        enabled = base.get_state_wrapper(CONTROL)
        disk = await observer.load(*DOCUMENT)

        # Both plans execute even if storage protection prevents a command.
        stopped = await tariff_cycle(run, base, outcomes, 60, 32.16)
        settled = await observer.load(*DOCUMENT)
        status = await tariff_cycle(run, base, outcomes, 360, 6.66)
        saved = await observer.load(*DOCUMENT)
        commands = [((BOOT + timedelta(seconds=t)).strftime("%H:%M:%S"), action) for t, action in run.commands()]
        print("Hypervolt", scenario, fault or "intact", boot["ownership_storage"], commands)
        if scenario == "pause":
            assert run.commands() == [(60 if fault else 0, "STOP")], run.frames
            assert run.at_send[0]["manual_stop_due"] == [V3_ID]
            assert settled == saved and not saved["released"]
            assert saved["manual_pauses"] == [V3_ID] and not saved.get("manual_stop_due")
            assert stopped["manual_pause_active"] and not stopped["automatic_stop_confirmed"]
            assert status["manual_pause_active"] and status["automatic_release_blocked"] and not status["manual_stop_pending"]
        elif scenario == "disabled":
            assert not run.commands(), run.frames
            assert settled == saved == prior and saved["control_enabled"] is False
            assert enabled == "off"
        else:
            if scenario == "owned":
                assert run.commands() == [(360, "ALLOW")], run.frames
                assert settled == prior
            else:
                assert run.commands() == [(60, "STOP"), (360, "ALLOW")], run.frames
                assert run.at_send[0]["pending_stops"] == [V3_ID]
            assert run.at_send[-1]["pending_allows"] == [V3_ID]
            assert settled["released"] == [V3_ID] and settled["held_cars"] == {V3_ID: 1}
            assert stopped["automatic_stop_confirmed"] and not stopped["manual_pause_active"]
            assert not saved["released"] and not saved.get("pending_allows")
        assert stopped["release_state"] == ("default" if scenario == "disabled" else "released")
        assert status["release_state"] == ("released" if scenario == "pause" else "default")
        assert stopped["ownership_storage"] == status["ownership_storage"] == "ready"
        assert base.get_state_wrapper(CONTROL) == ("off" if scenario == "disabled" else "on")
        if fault:
            assert boot["ownership_storage"] == "unverified" and boot["automatic_release_blocked"]
            if scenario != "owned":
                # Permission observed while the ledger was unavailable can only remove authority.
                assert disk.pop("_veto") == {V3_ID: "stop"}
            assert enabled == "off" and disk == prior
        else:
            assert boot["ownership_storage"] == "ready"


def run_case(base, scenario, fault):
    """Open a fresh storage backend for each side of the restart boundary."""
    with TemporaryDirectory() as root:
        store = storage.StorageLocalFiles(root, print)
        assert run_async(store.save(*DOCUMENT, {"control_enabled": True, "released": []}))
        with patch.object(authority, "CONTROL_NOW", BOOT - timedelta(minutes=2)):
            run_async(exercise(commission, scenario, storage=store))
        with patch.object(authority, "CONTROL_NOW", BOOT):
            run_async(exercise(restart, base, scenario, fault, store, storage=storage.StorageLocalFiles(root, print)))


def run_hypervolt_integrity_tests(my_predbat):
    """Compare an accepted pause, disabled control and a genuinely owned automatic STOP."""
    from unit_test import create_predbat

    for scenario in ("pause", "disabled", "automatic", "owned"):
        for fault in ("yaml", "meta", None):
            run_case(create_predbat(), scenario, fault)
    return False
