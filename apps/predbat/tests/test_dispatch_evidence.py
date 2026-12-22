"""Offline dispatch evidence fixture."""

import asyncio
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from const import EXPORT_MODE_TARGET
from ha import HAInterface
from utils import pack_export_limit

from tests.test_infra import reset_inverter, run_async
from tests.test_kraken import make_kraken_api, attach_fake_storage
from tests.test_execute import ActiveTestInverter
from octopus import OctopusAPI

FEED = "binary_sensor.test_supplier"
DAY = datetime(2026, 12, 15, tzinfo=timezone.utc)
PEAK, CHEAP = 32.16, 6.66


def at(minute):
    """Use a fixed winter clock for both supplier and planner."""
    return DAY + timedelta(minutes=minute)


def slot(start=720, end=750):
    """A valid supplier dispatch."""
    return {"start": at(start).isoformat(), "end": at(end).isoformat(), "type": "smart-charge", "energyAddedKwh": 1.1}


def response(rows):
    """The planned and metered fields are independent."""
    return {"flexPlannedDispatches": rows, "completedDispatches": []}


def prepare(base):
    """A supplier-managed first car drawing 2.2 kW and a second unplugged car."""
    reset_inverter(base)
    base.num_cars = 2
    settings = {
        "car_charging_planned": ["binary_sensor.plug", "binary_sensor.peer_plug"],
        "car_charging_now": ["binary_sensor.charging", "binary_sensor.peer_charging"],
        "car_charging_power": ["sensor.meter", "sensor.peer_meter"],
        "car_charging_rate": 2.2,
        "car_charging_rate_1": 6.9,
        "car_charging_plan_max_price": 7.0,
        "car_charging_battery_size": [60.0, 85.5],
        "car_charging_soc": [40.0, 40.0],
        "car_charging_limit": [80.0, 80.0],
        "car_charging_loss": 0.05,
        "octopus_intelligent_slot": [FEED],
    }
    base.args.update(settings)
    previous = base.get_ha_config
    base.get_ha_config = lambda key, default=None: (None, default) if key in settings else previous(key, default)
    for entity in ("plug", "charging", "peer_plug", "peer_charging"):
        base.set_state_wrapper("binary_sensor." + entity, "off" if entity.startswith("peer") else "on")
    for entity, watts in (("sensor.meter", 2200), ("sensor.peer_meter", 0)):
        base.set_state_wrapper(entity, watts, {"unit_of_measurement": "W"})
    base.car_charging_manual_soc = [False, False]
    base.octopus_intelligent_charging = base.octopus_intelligent_dynamic = base.octopus_intelligent_trust_slots = base.octopus_intelligent_ignore_unplugged = True
    base.octopus_intelligent_consider_full = False
    base.set_read_only = base.set_read_only_axle = base.car_charging_from_battery = base.car_charging_cancel_for_export = False
    base.set_charge_window = base.set_export_window = base.set_soc_enable = True
    base.soc_kw, base.soc_max, base.soc_percent = 10, 20, 50
    base.rate_min_base, base.rate_max_base = CHEAP, PEAK


def fetch(base, minute):
    """Use the planner's five-minute clock and its separate exact observation clock."""
    base.update_time(now=at(minute), print=False)
    base.octopus_slots, base.octopus_slots_planned = [[], []], {}
    base.io_adjusted = {}
    base.get_car_charging_planned()
    base.dynamic_load_car_check_config()
    base.update_car_charging_power()
    base.fetch_sensor_data_cars()
    base.dynamic_load_car_check(read_at=at(minute))
    base.octopus_held_update()
    rates = base.rate_add_io_slots(0, {m: PEAK for m in range(1440)}, base.octopus_slots[0])
    base.rate_import = rates
    base.reprice_charger_schedule_slots()
    return rates


def demand(base):
    """Isolate execute_plan's discharge decision with a simulated 5 kW inverter in demand."""
    inverter = ActiveTestInverter(0, base.soc_kw, base.soc_max, base.now_utc)
    inverter.inv_has_timed_pause = False
    inverter.battery_rate_max_charge = inverter.battery_rate_max_discharge = inverter.battery_rate_max_export = 5 / 60
    inverter.charge_rate = inverter.charge_rate_now = inverter.discharge_rate = inverter.discharge_rate_now = inverter.inverter_limit = inverter.export_limit = 5000
    inverter.load_power = base.car_charging_power + 500
    base.inverters = [inverter]
    base.charge_window_best, base.charge_limit_best = [], []
    base.export_window_best, base.export_limits_best = [], []
    status, _ = base.execute_plan()
    return status, inverter.discharge_rate


def supplier(base):
    """Run the actual Kraken query parser and publisher against synthetic data."""
    api = make_kraken_api()
    api.base = base
    api.get_entity_name = lambda *args, **kwargs: FEED
    api.intelligent_devices = {"device-1": {"is_charger": False}}
    return api


def publish(api, minute, data):
    """Poll the supplier at the fixture time."""

    class Clock(datetime):
        """Pin the supplier clock only."""

        @classmethod
        def now(cls, tz=None):
            """Return the current poll time."""
            return at(minute).astimezone(tz or timezone.utc)

    api.async_graphql_query = AsyncMock(return_value=data)
    with patch("kraken.datetime", Clock):
        run_async(api.async_fetch_dispatches())
        api._publish_dispatch_sensors()


def test_demand(base):
    """An unavailable charge state and failed query must not undo a working battery hold."""
    prepare(base)
    api = supplier(base)
    listed = response([slot(710, 750), slot(780, 810)])
    publish(api, 719, listed)
    assert fetch(base, 720)[790] == CHEAP
    assert demand(base) == ("Hold for car", 0)
    base.set_state_wrapper("binary_sensor.charging", "unavailable")
    for minute, failed in ((722, None), (725, None), (729, None), (730, {}), (735, response(None)), (740, response([slot(810, 840), {}]))):
        publish(api, minute, failed)
        rates = fetch(base, minute)
        assert base.car_charging_power == 2200 and base.car_charging_now_reading(0) is None
        assert not base.car_charging_planned[1] and not base.car_charging_slots[1]
        assert demand(base) == ("Hold for car", 0)
        assert [item["end"] for item in base.car_charging_slots[0]] == [750, 810]
        assert base.octopus_slots_planned[0] is None and rates[745] == CHEAP and rates[790] == rates[820] == PEAK
        assert not base.dispatch_plan_current()
        base.publish_car_plan()
        assert base.get_state_wrapper("binary_sensor." + base.prefix + "_car_charging_slot", attribute="planned") == []
    publish(api, 742, listed)
    fetch(base, 742)
    assert demand(base) == ("Hold for car", 0)
    publish(api, 745, listed)
    assert fetch(base, 745)[790] == CHEAP and base.dispatch_plan_current()
    publish(api, 750, None)
    rates = fetch(base, 750)
    assert [item["end"] for item in base.car_charging_slots[0]] == [810] and rates[790] == PEAK
    assert demand(base) == ("Demand", 5000)
    publish(api, 780, response([slot(780, 810)]))
    fetch(base, 780)
    assert demand(base) == ("Hold for car", 0)
    publish(api, 785, response([]))
    fetch(base, 785)
    assert not base.car_charging_slots[0] and demand(base) == ("Demand", 5000)
    publish(api, 790, None)
    fetch(base, 790)
    assert not base.car_charging_slots[0]
    publish(api, 800, response([slot(801, 804)]))
    publish(api, 800, None)
    fetch(base, 800)
    assert demand(base) == ("Demand", 5000)
    fetch(base, 802)
    assert demand(base) == ("Hold for car", 0)
    fetch(base, 804)
    assert demand(base) == ("Demand", 5000)


def test_independent_window(base):
    """Only a peer priced independently of a failed dispatch can start on an accepted plan."""
    prepare(base)
    api = supplier(base)
    publish(api, 720, None)
    base.set_state_wrapper("binary_sensor.peer_plug", "on")
    fetch(base, 720)
    base.low_rates_tariff = [{"start": 720, "end": 750, "average": CHEAP}, {"start": 1470, "end": 1500, "average": CHEAP}]
    base.fetch_sensor_data_car_planning()
    base.io_adjusted = {720: True}
    base.rate_import_no_io = {m: CHEAP for m in range(720, 1500)}
    base._plan_grid_windows = base.independent_grid_windows()
    assert not base.dispatch_plan_current(1, at(720))
    assert base.dispatch_plan_current(1, at(1470))
    assert not base.dispatch_plan_current(1, at(1500))
    assert not base.dispatch_plan_current(0, at(1470))
    base.rate_import_no_io[1471] = PEAK
    assert not base.independent_grid_windows()
    base.rate_import_no_io.clear()
    assert base.dispatch_plan_current(1, at(1470))
    publish(api, 722, response([]))
    assert not base.dispatch_plan_current(1, at(1470))


def test_supplier_authority(base):
    """A failed mirror write and a delayed old echo cannot override a local withdrawal."""
    prepare(base)
    api = supplier(base)
    base.set_state_wrapper("binary_sensor.charging", "off")
    publish(api, 715, response([slot()]))
    old = deepcopy(base.get_state_wrapper(FEED, attribute="planned_dispatches"))
    assert old and fetch(base, 715)[725] == CHEAP
    mirror = HAInterface.__new__(HAInterface)
    mirror.ha_key, mirror.db_enable, mirror.db_primary = "test", False, False
    mirror.state_data, mirror.db_mirror_list, mirror.shared_attribute_lists = {}, {}, {}
    mirror.api_call = Mock(side_effect=[None, {"state": "off", "attributes": {"planned_dispatches": old}}])
    with patch.object(base.ha_interface, "set_state", mirror.set_state):
        publish(api, 719, response([]))
    post, read = mirror.api_call.call_args_list
    assert post.kwargs["post"] and post.args[1]["attributes"]["planned_dispatches"] == []
    assert read.args == ("/api/states/" + FEED,)
    assert mirror.get_state(FEED, attribute="planned_dispatches") == base.get_state_wrapper(FEED, attribute="planned_dispatches") == old
    unchanged = base.dispatch_plan_current()
    assert fetch(base, 720)[725] == PEAK and base.octopus_slots_planned[0] == []
    assert not unchanged
    publish(api, 722, response([]))
    base.set_state_wrapper(FEED, "on", {"planned_dispatches": old})
    assert fetch(base, 725)[725] == PEAK and not base.car_charging_slots[0]
    publish(api, 730, response([slot()]))
    assert fetch(base, 730)[735] == CHEAP


def test_stalled_supplier(base):
    """Silence and malformed HTTP success envelopes cannot make a cached future period cheap."""
    prepare(base)
    api = supplier(base)
    listed = response([slot()])
    publish(api, 660, listed)
    assert fetch(base, 660)[725] == CHEAP
    assert base.dispatch_plan_current(1, at(664))
    assert not base.dispatch_plan_current(1, at(665))
    assert fetch(base, 715)[725] == PEAK and base.car_charging_slots[0]
    publish(api, 719, listed)
    assert fetch(base, 719)[725] == CHEAP
    del api.async_graphql_query
    api.check_and_refresh_oauth_token = AsyncMock(return_value=True)
    api.access_token = "test"
    api.http_session = MagicMock()
    session = MagicMock()
    api.http_session.return_value.__aenter__.return_value = session
    reply = session.post.return_value.__aenter__.return_value
    reply.status = 200
    for bad in ([{"wrong": "envelope"}], {"errors": None}, {"errors": [None]}, {"errors": [{"extensions": None}]}, {"errors": [{"extensions": {"errorCode": []}}]}):
        reply.json = AsyncMock(return_value=bad)
        assert not run_async(api.async_fetch_dispatches())
        assert reply.json.await_count == 1
        api._publish_dispatch_sensors()
        assert fetch(base, 719)[725] == PEAK and not base.dispatch_plan_current()
        # Restore a fresh future listing before testing the next failure.
        publish(api, 719, listed)
        del api.async_graphql_query
        assert fetch(base, 719)[725] == CHEAP


def test_delayed_reply(base):
    """A poll finishing late must not undo a newer successful withdrawal."""
    api = supplier(base)

    async def race():
        """Hold the first query until the second has committed the empty list."""
        old_reply = asyncio.get_running_loop().create_future()

        async def delayed(*args):
            """Return the old plan only after a newer poll."""
            return await old_reply

        api.async_graphql_query = delayed
        older = asyncio.create_task(api.async_fetch_dispatches())
        await asyncio.sleep(0)
        api.async_graphql_query = AsyncMock(return_value=response([]))
        assert await api.async_fetch_dispatches()
        old_reply.set_result(response([slot()]))
        await older
        assert api.intelligent_devices["device-1"]["planned_dispatches"] == []

    run_async(race())


def test_octopus_forecast(base):
    """The native dispatch signature follows the forecast, while only fresh rows can grant a discount."""
    prepare(base)
    api = OctopusAPI(base, key="test-key", account_id="test-account", automatic=False)
    api.tariffs = {"import": {"tariffCode": "E-1R-IOG-SMB-VAR-24-10-29-L", "deviceID": "meter-1"}}
    api.async_get_vehicle_catalogue = AsyncMock(return_value={})
    entity = api.get_entity_name("binary_sensor", "intelligent_dispatch", index="1")
    base.args["octopus_intelligent_slot"] = [entity]

    def poll(minute, rows, state="SMART_CONTROL_IN_PROGRESS"):
        """Keep the real device update, sensor, cache and replan decisions."""
        device = {"id": "car-1", "deviceType": "ELECTRIC_VEHICLES", "status": {"current": "LIVE", "currentState": state, "isSuspended": False}}
        devices = {"devices": [device]}
        data = dict(response(rows), **devices)
        data["completedDispatches"] = [{"start": at(630).isoformat(), "end": at(660).isoformat(), "delta": 1.1, "meta": None}]
        api.async_graphql_query = AsyncMock(side_effect=[devices, data, devices])
        base.update_pending = False
        with patch.object(OctopusAPI, "now_utc_exact", at(minute)):
            api.tariff_fetched_at = api.device_fetched_at = datetime.now()
            api.sensor_updated_at = None
            run_async(api.run(0, first=False))
        return base.get_state_wrapper(entity, attribute="planned_dispatches")

    storage = attach_fake_storage(api)
    base.components.get_component.side_effect = lambda name: storage if name == "storage" else None
    listed = [slot(), slot(780, 810)]
    assert len(poll(720, listed)) == 2
    assert fetch(base, 720)[790] == CHEAP
    for minute, rows in ((722, None), (724, [slot(840, 870), {}])):
        forecast = poll(minute, rows)
        assert len(forecast) == 2 and not base.update_pending
        assert datetime.fromisoformat(forecast[0]["start"]) == at(minute)
        assert base.get_state_wrapper(entity) == "on"
        rates = fetch(base, minute)
        assert [item["end"] for item in base.car_charging_slots[0]] == [750, 810]
        assert rates[640] == rates[735] == CHEAP and rates[790] == rates[850] == PEAK
        assert base.octopus_slots_planned[0] is None
    assert len(poll(726, listed)) == 2 and not base.update_pending
    assert fetch(base, 726)[790] == CHEAP
    run_async(api.save_octopus_cache())
    assert storage.data[("octopus_user", "account")]["intelligent_devices"]["car-1"]["planned_dispatches"]
    assert len(poll(728, [])) == 2 and fetch(base, 728)[790] == PEAK
    assert poll(730, [], "SMART_CONTROL_CAPABLE") == [] and base.update_pending
    assert storage.data[("octopus_user", "account")]["intelligent_devices"]["car-1"]["planned_dispatches"] == []
    tariffs = api.tariffs
    api = OctopusAPI(base, key="test-key", account_id="test-account", automatic=False)
    run_async(api.load_octopus_cache())
    api.tariffs = tariffs
    api.async_get_vehicle_catalogue = AsyncMock(return_value={})
    assert poll(732, [slot(840, 870), {}]) == []
    assert poll(734, []) == []
    assert fetch(base, 734)[850] == PEAK


def test_supplier_poll(base, case):
    """A 15-second poll between fetches must not establish a discount from a superseded future row."""
    prepare(base)
    api = supplier(base)
    listed = response([slot(723, 750)])
    if case != "charging":
        base.set_state_wrapper("binary_sensor.charging", "unavailable")
    if case == "peer":
        peer = supplier(base)
        api.set_arg = peer.set_arg = Mock()  # Two feeds, wired together explicitly.
        peer.get_entity_name = lambda *args, **kwargs: "binary_sensor.second_supplier"
        base.args["octopus_intelligent_slot"] = [FEED, peer.get_entity_name()]
        base.set_state_wrapper("binary_sensor.peer_plug", "on")
        publish(peer, 720, listed)
    publish(api, 716 if case == "expired" else 720, listed)
    assert fetch(base, 720)[726] == CHEAP and not base.octopus_slots_held[0]
    if case != "expired":
        publish(api, 722, {"healthy": listed, "withdrawn": response([])}.get(case))
    base.dynamic_load_car_poll(at(723))
    assert bool(base.octopus_slots_held[0]) == (case == "healthy")
    assert not base.dynamic_load_car_confirmed_periods.get(0)
    if case == "peer":
        assert base.octopus_slots_held[1]
    if case == "healthy":
        publish(api, 724, None)
        base.dynamic_load_car_poll(at(724))
    assert fetch(base, 725)[726] == (CHEAP if case == "healthy" else PEAK)


def test_zero_dispatch(base):
    """The supplier can trim an active zero-energy dispatch beyond the rounded prediction step."""
    prepare(base)
    api = supplier(base)
    base.set_state_wrapper("binary_sensor.charging", "unavailable")
    listed = response([dict(slot(710, 750), energyAddedKwh=0), dict(slot(780, 810), energyAddedKwh=0)])
    for minute, data in ((719, listed), (722, None), (724, listed)):
        publish(api, minute, data)
        fetch(base, max(720, minute))
        assert demand(base) == ("Hold for car", 0)
        assert [item["end"] for item in base.car_charging_slots[0]] == [750]
    publish(api, 750, None)
    fetch(base, 750)
    assert not base.car_charging_slots[0] and demand(base) == ("Demand", 5000)


def test_forecast_trust(base):
    """A missing poll cannot reset the trust-off decision just before a listed start."""
    prepare(base)
    base.octopus_intelligent_trust_slots = False
    base.set_state_wrapper("binary_sensor.charging", "off")
    base.set_state_wrapper("sensor.meter", 0, {"unit_of_measurement": "W"})
    api = supplier(base)
    listed = response([slot()])
    for minute, data in ((710, listed), (715, None), (720, listed)):
        publish(api, minute, data)
        rates = fetch(base, minute)
        if data is None:
            assert base.car_charging_slots[0][0]["kwh"] > 0
    assert rates[730] == PEAK and base.dynamic_load_car_cancelled[0]


def test_forecast_export(base):
    """An unexpired forecast counts as demand but cannot ask a charger to pause for export."""
    prepare(base)
    base.set_state_wrapper("binary_sensor.charging", "unavailable")
    api = supplier(base)
    original = base.get_arg

    def with_export(name, *args, **kwargs):
        """Exercise the optional cancellation route."""
        return True if name == "car_charging_cancel_for_export" else original(name, *args, **kwargs)

    for minute, data in ((710, response([slot()])), (715, None)):
        publish(api, minute, data)
        fetch(base, minute)
        base.export_window_best = [dict(start=720, end=730)]
        base.export_limits_best = [pack_export_limit(EXPORT_MODE_TARGET, 0)]
        with patch.object(base, "get_arg", with_export):
            base.car_cancelled_for_export = base.car_cancelled_for_export_windows()
        base.plan_valid = True
        base.planned_charger_binding_version = 1
        assert base.car_charging_slots[0][0]["kwh"] > 0
        assert bool(base._charger_plan_snapshot().cancelled[0]) == (data is not None)


def run_dispatch_evidence_tests(my_predbat):
    """Use independent clocks and household records for the regression scenarios."""
    from unit_test import create_predbat

    test_demand(my_predbat)
    for case in ("failed", "withdrawn", "expired", "charging", "healthy", "peer"):
        test_supplier_poll(create_predbat(), case)
    for check in (
        test_supplier_authority,
        test_independent_window,
        test_stalled_supplier,
        test_delayed_reply,
        test_octopus_forecast,
        test_zero_dispatch,
        test_forecast_trust,
        test_forecast_export,
    ):
        check(create_predbat())
    return False
