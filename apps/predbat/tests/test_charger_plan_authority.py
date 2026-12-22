"""Exercise the mapped charger against the plan it accepted and a different HA mirror."""

import asyncio
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

from ha import HAInterface
from hypervolt import ChargerLink
from tests import test_hypervolt as hv
from tests.test_plan_execute_split import _patch_pipeline, _quiet_bookkeeping


def run_charger_plan_authority_tests(my_predbat):
    """An expensive replacement must supersede both accepted and provisional cheap windows."""
    base = my_predbat
    start = hv.CONTROL_TZ.localize(datetime(2026, 12, 15, 21))
    entity = "binary_sensor.predbat_car_charging_slot_1"
    supplier = "binary_sensor.edf_car_dispatch"
    store = hv._Storage()
    charger = hv._charger(release_state="default", pilot_status="B")
    component = hv._control_component({}, [charger], storage=store, hypervolt_car_index=1)
    transport = component.transport = hv._signed_in_transport()
    transport.chargers[hv.V3_ID] = charger
    link = transport.links[hv.V3_ID] = ChargerLink(hv.V3_ID, 3)
    link.authenticated = True
    sent = []

    async def acknowledge(text):
        """Inspect the serialized request, then acknowledge each command on the same socket."""
        message = json.loads(text)
        assert message["method"] == "sync.apply"
        stop = message["params"]["release"]
        sent.append("STOP" if stop else "ALLOW")
        result = {"release_state": "released" if stop else "default"}
        await transport._handle_sync_frame(link, json.dumps({"id": message["id"], "result": result}))

    link.sync = SimpleNamespace(send_str=acknowledge)
    component.base = base
    _quiet_bookkeeping(base)
    base.components = hv._Components(store)
    base.local_tz = hv.CONTROL_TZ
    base.args.update(num_cars=2, hypervolt_car_index=1, octopus_intelligent_slot=[supplier])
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
    base.set_state_wrapper(supplier, "off", {"is_charger": False, "planned_dispatches": []})
    hv._tick_at(component, start - timedelta(minutes=6))
    assert component.car_mapping.version and not sent

    def fetch():
        """Run the actual car planner and its provisional publication before the inverter check."""
        windows = [{"start": 1260, "end": 1265, "average": price}, {"start": 1470, "end": 1500, "average": 6.66}]
        base.car_charging_slots = [[], base.plan_car_charging(1, windows)]
        if zero_energy:
            base.car_charging_slots[1][0]["kwh"] = 0
        base.publish_car_plan()
        return False

    with ExitStack() as stack:
        mocks = _patch_pipeline(base, stack, real_time=True)
        mocks["fetch_sensor_data"].side_effect = fetch
        stack.enter_context(patch.object(base, "_post_run_bookkeeping"))
        zero_energy = False
        price = 6.66
        base.plan_once(scheduled=False, plan_at=start - timedelta(minutes=5))
        hv._tick_at(component, start - timedelta(minutes=4))
        hv._tick_at(component, start - timedelta(minutes=3))
        assert sent == ["STOP"]
        old = deepcopy(base.get_state_wrapper(entity, attribute="planned"))
        assert old[0]["start"] == "12-15 21:00:00"
        price = 32.16
        write = base.ha_interface.set_state
        mirror = HAInterface.__new__(HAInterface)
        mirror.db_enable = mirror.db_primary = False
        mirror.ha_key = "synthetic"
        mirror.db_mirror_list, mirror.shared_attribute_lists, mirror.state_data = {}, {}, {}
        mirror.api_call = Mock(side_effect=[None, {"state": "off", "attributes": {"planned": deepcopy(old)}}])

        def lost_post(entity_id, state, attributes=None):
            """The slot update fails and the readback still contains its old OFF schedule."""
            if entity_id == entity:
                assert state == "off" and attributes["planned"][0]["start"] == "12-16 00:30:00"
                mirror.set_state(entity_id, state, attributes)
                echoed = mirror.state_data[entity_id]
                return write(entity_id, echoed["state"], attributes=echoed["attributes"])
            return write(entity_id, state, attributes=attributes)

        with patch.object(base.ha_interface, "set_state", side_effect=lost_post):
            assert base.plan_once(plan_at=start)["plan_valid"]
        assert [call.kwargs.get("post", False) for call in mirror.api_call.call_args_list] == [True, False]
        assert base.car_charge_slot_kwh(1260, 1265, car_n=1) == 0 and base.get_state_wrapper(entity, attribute="planned") == old
        hv._tick_at(component, start)
        assert sent == ["STOP"], "Failed publication must not revive the cheap window"
        price = 6.66
        mocks["fetch_inverter_data"].return_value = False
        assert base.plan_once(plan_at=start) is None
        hv._tick_at(component, start)
        assert sent == ["STOP"]
        mocks["fetch_inverter_data"].return_value = True
        price = 32.16
        assert base.plan_once(plan_at=start)["plan_valid"]
        base.set_state_wrapper(entity, "on", {"planned": old})
        hv._tick_at(component, start)
        assert sent == ["STOP"], "Out-of-order echo after recovery must not start"
        price = 6.66
        base.plan_last_updated = start - timedelta(minutes=9)
        calculate = mocks["calculate_plan"].side_effect

        def late_failure(recompute):
            """Fail after the late optimiser has set the validity flag."""
            result = calculate(recompute=recompute)
            if recompute:
                raise asyncio.CancelledError()
            return result

        mocks["calculate_plan"].side_effect = late_failure
        try:
            base.update_pred(plan_at=start)
            raise AssertionError("The separate late calculation was not exercised")
        except asyncio.CancelledError:
            pass
        assert [call.kwargs["recompute"] for call in mocks["calculate_plan"].call_args_list[-2:]] == [False, True]
        hv._tick_at(component, start)
        assert sent == ["STOP"], "Failed late calculation must revoke start authority"
        mocks["calculate_plan"].side_effect = calculate
        mocks["fetch_inverter_data"].side_effect = [True, False]
        assert base.update_pred(scheduled=False, plan_at=start) == {"recomputed": True, "executed": False}
        hv._tick_at(component, start)
        assert sent == ["STOP"], "Failed inverter refetch must not authorise an automatic release"
        mocks["fetch_inverter_data"].side_effect = None
        with patch.object(base, "car_cancelled_for_export_windows", return_value={1: [(1260, 1265)]}):
            assert base.plan_once(plan_at=start)["plan_valid"]
        base.set_state_wrapper(entity, "on", {"planned": old, "cancelled_for_export": []})
        assert component.charger_control_cancelled_windows(1, start) == [(start, start + timedelta(minutes=5))]
        hv._tick_at(component, start)
        assert sent == ["STOP"], "An old sensor cannot undo a cancellation for export"
        zero_energy = True
        assert base.plan_once(plan_at=start)["plan_valid"]
        hv._tick_at(component, start)
        assert sent == ["STOP"], "A zero-energy row cannot start charging"
        zero_energy = False
        save = store.save
        attempts = []

        async def delayed(module, filename, data, **kwargs):
            """Change permission during the actual write-ahead save of the pending ALLOW."""
            nonlocal price
            result = await save(module, filename, data, **kwargs)
            if not data.get("pending_allows"):
                return result
            assert data["pending_allows"] == [hv.V3_ID]
            await asyncio.sleep(0)
            attempts.append(change)
            if change == "withdrawal":
                price = 32.16
                assert base.plan_once(plan_at=start)["plan_valid"]
            elif change == "missing":
                base.set_state_wrapper(entity, "unavailable", {"planned": old})
            elif change == "supplier":
                base.record_local_dispatch(supplier, {"is_charger": False, "planned_dispatches": []}, start)
            elif change == "rebind":
                base.args["car_charging_power"][1] = None
            elif change == "expiry":
                clock.return_value = start + timedelta(minutes=5)
            elif change == "replacement":
                earlier = base.accepted_charger_plan
                assert base.plan_once(plan_at=start)["plan_valid"]
                assert base.accepted_charger_plan == earlier and base.accepted_charger_plan is not earlier
            return result

        for change in ("withdrawal", "expiry", "missing", "supplier", "rebind", "replacement"):
            price = 6.66
            if change == "supplier":
                planned = [{"start": start.isoformat(), "end": (start + timedelta(minutes=30)).isoformat(), "source": "smart-charge", "location": "AT_HOME"}]
                base.record_local_dispatch(supplier, {"is_charger": False, "planned_dispatches": planned}, start)
                base.set_state_wrapper(supplier, "on", {"is_charger": False, "planned_dispatches": planned})
                assert component.charger_control_dispatch_active(0, start)
                assert not component.charger_control_dispatch_active(0, start + timedelta(minutes=5)), "Expired local poll cannot use the old HA list"
            base.read_car_dispatches(supplier, save=True)
            assert base.plan_once(plan_at=start)["plan_valid"]
            with patch.object(store, "save", new=delayed), patch.object(hv.HypervoltAPI, "now_utc_exact", new_callable=PropertyMock, return_value=start) as clock:
                hv.run_async(component.control_tick(start))
            assert sent == ["STOP"], change
            if change == "replacement":
                break
            hv._tick_at(component, start + timedelta(minutes=5) if change == "expiry" else start)
            assert sent == ["STOP"], "Retry must check the current plan"
            if change == "rebind":
                assert base.charger_binding_version > base.planned_charger_binding_version
        assert attempts == ["withdrawal", "expiry", "missing", "supplier", "rebind", "replacement"]
        base.car_charging_slots[1].clear()
        hv._tick_at(component, start)
        assert sent == ["STOP", "ALLOW"], "A healthy cheap plan releases the owned pause"
        mocks["fetch_inverter_data"].return_value = False
        assert base.plan_once(plan_at=start + timedelta(minutes=5)) is None
        hv._tick_at(component, start + timedelta(minutes=5))
        assert sent == ["STOP", "ALLOW", "STOP"], "Keep the previous accepted end for protective STOP"
        # The last STOP is acknowledged. A higher final forecast lengthens a small
        # charge under a site limit beyond the local supplier observation's lifetime.
        hv._tick_at(component, start + timedelta(minutes=5, seconds=1))
        mocks["fetch_inverter_data"].return_value = True
        stack.enter_context(patch.object(base, "site_import_limit", 6 / 60))
        base.car_charging_soc[1] = base.car_charging_limit[1] - 0.24
        base.low_rates_tariff = [{"start": 1265, "end": 1325, "average": 6.66}]
        base.car_planned_by_predbat = {1}
        base.rate_import_no_io = {minute: 6.66 for minute in range(1265, 1325)}
        base.io_adjusted = {}
        base.record_local_dispatch(supplier, {"is_charger": False, "planned_dispatches": []}, start + timedelta(minutes=5))

        def initial_slots():
            """Publish the early five-minute window before the heat pump enters the forecast."""
            base.read_car_dispatches(supplier, save=True)
            base.car_charging_slots = [[], base.plan_car_charging(1, base.low_rates_tariff, load_step={0: 1.26 / 12})]
            assert base.car_charging_slots[1][0]["end"] == 1270
            base._plan_grid_windows = base.independent_grid_windows()
            base.publish_car_plan()
            return False

        def final_slots(recompute):
            """Use the planner's final pass on the 6 kW site with a 4 kW heat pump."""
            base.recap_car_slots_for_site_import({minute: 5.26 / 12 for minute in range(0, 60, 5)})
            return calculate(recompute=recompute)

        mocks["fetch_sensor_data"].side_effect = initial_slots
        mocks["calculate_plan"].side_effect = final_slots
        later = start + timedelta(minutes=11)
        for rate in (32.16, 6.66):
            # A single expensive underlying minute in the extended part rules out a grid-only start.
            base.rate_import_no_io[1272] = rate
            assert base.plan_once(scheduled=False, plan_at=start + timedelta(minutes=5))["plan_valid"]
            assert component.charger_control_should_charge(1, later)
            assert base.local_dispatch_snapshot(supplier, later)["planned_dispatches"] is None
            hv._tick_at(component, later)
            assert sent == ["STOP", "ALLOW", "STOP"] + (["ALLOW"] if rate < 7 else []), (rate, sent)

        # Select by elapsed UTC minutes, including the two different 01:00 hours in October.
        for day in (datetime(2026, 3, 29), datetime(2026, 10, 25)):
            for hour in (0, 3):
                base.update_time(now=hv.CONTROL_TZ.localize(day.replace(hour=hour)), print=False)
                for minute in (60, 120):
                    instant = base.midnight_utc.astimezone(timezone.utc) + timedelta(minutes=minute)
                    base.car_charging_slots = [[], [{"start": minute, "end": minute + 30, "kwh": 2.2}]]
                    base.plan_valid = True
                    base.planned_charger_binding_version = base.charger_binding_version
                    base.accepted_charger_plan = base._charger_plan_snapshot()
                    assert component.charger_control_should_charge(1, instant), (day, hour, minute)
                    assert not component.charger_control_should_charge(1, instant - timedelta(hours=1))
                    assert not component.charger_control_should_charge(1, instant + timedelta(minutes=30))
                    assert not component.charger_control_should_charge(1, instant + timedelta(hours=1))
    return 0
