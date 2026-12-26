"""Exercise car_charger through Discovery and the production component controllers."""

from unittest import mock
from hypervolt import apply_snapshot
import time
from datetime import timedelta

from tests import test_discovery_cars as discovery
from tests.test_infra import run_async


def test_supplier_position():
    """The supplier's car keeps its own meters, SoC and dispatch. Only the other car gets a charger."""
    args = {
        "num_cars": 2,
        "car_charger": ["none", "hypervolt"],
        "octopus_intelligent_slot": ["binary_sensor.dispatch"],
        "car_charging_battery_size": [58, 94.9],
        "car_charging_soc": ["sensor.first_soc", "sensor.second_soc"],
        "car_charging_plan_max_price": [0, 7],
        "car_charging_power": ["sensor.first_power", "sensor.second_power"],
        "car_charging_energy": ["sensor.first_energy", "sensor.second_energy"],
        "car_charging_now": ["binary_sensor.first_now", "binary_sensor.second_now"],
    }
    base, coordinator = discovery._setup(args)
    discovery._join(coordinator, "hypervolt")
    assert coordinator.charger_car("hypervolt", "hypervolt:1")[0] == 1, base.args
    for key, value in args.items():
        assert base.args[key] == value, (key, base.args)
    assert base.args["car_charging_plugged"] == [None, "binary_sensor.hypervolt_plugged"]
    assert base.args["car_charging_planned"] == [None, "binary_sensor.hypervolt_connected"]
    assert coordinator.assemble()["chargers"][0]["car"] == 1
    print("PASS: car_charger reserves the supplier position and preserves independent meters")
    return 0


def run_car_charger_tests(my_predbat=None):
    """Run the explicit assignment tests."""
    tests = (
        test_supplier_position,
        test_manual_pause,
        test_physical_identity,
        test_fallback,
        test_components,
        test_changed_while_planning,
        test_pause_restart,
        test_supplier_price,
        test_separate_plan_sensor,
        test_hub_rechecks,
        test_other_chargers,
        test_export_recovery,
        test_independent_retry,
        test_unplugged,
        test_stale_stop,
    )
    return sum(test() for test in tests) + test_scheduler(my_predbat)


def _begin(base, eligible=(), cancelled=(), discounted=False):
    """Start one calculation at the simulated clock. Publish its outcome separately."""
    base.plan_valid = True
    base.num_cars = base.args["num_cars"]
    base.car_charging_slots = [[{"start": 0, "end": 30, "kwh": 1}] if car in eligible or car in cancelled else [] for car in range(base.num_cars)]
    base.plan_local_stamp = lambda minute: base.now_utc + timedelta(minutes=minute - 2)
    base.car_cancelled_for_export = {car: [(0, 30)] for car in cancelled}
    base.io_adjusted = {0: True} if discounted else {}
    base.octopus_slots_planned = {}
    return base.components.coordinator.begin_car_plan()


def _plan(base, eligible=(), cancelled=()):
    """Finish a calculation without publishing any slot sensors."""
    base.components.coordinator.accept_car_plan(_begin(base, eligible, cancelled))


def _hypervolt():
    """One directly controlled charger behind a reserved car."""
    base = discovery._charger_base({"num_cars": 2, "car_charger": ["none", "hypervolt"]})
    api = discovery._make_hypervolt(base)
    assert run_async(api.run(0, True))
    api.ordered_chargers()[0].permission_at = time.time()
    return base, api, api.ordered_chargers()[0]


def _tick(api):
    """Return the requests sent to the sync socket, not log messages or controller intentions."""
    api.transport.calls.clear()
    run_async(api.control_tick(api.now_utc_exact))
    return [(call[1], call[3]["release"]) for call in api.transport.calls if call[0] == "request"]


def test_manual_pause():
    """A charger already stopped by hand cannot be released merely because the plan is cheap."""
    base, api, charger = _hypervolt()
    _plan(base, [0, 1])
    assert _tick(api) == [], "unowned pause released"
    charger.release_state = "default"
    _plan(base, [0])
    assert _tick(api) == [(charger.charger_id, True)]
    charger.release_state = "released"
    _plan(base, [0, 1])
    assert _tick(api) == [(charger.charger_id, False)]
    print("PASS: only an owned Hypervolt stop can be resumed")
    return 0


def _wallbox_report(*serials):
    """One report in an arbitrary discovery order."""
    records = [discovery.charger_with_stub_car("wallbox:" + serial, hardware_ids={"serial": serial}, entities=discovery._entities("unit" + serial)) for serial in serials]
    return {"automatic": True, "chargers": [pair[0] for pair in records], "cars": [pair[1] for pair in records]}


def test_physical_identity():
    """Never borrow another charger when the requested one is missing, duplicated or ambiguous."""
    for order in (("12345", "67890"), ("67890", "12345")):
        base, coordinator = discovery._setup({"car_charger": ["wallbox:67890", "wallbox:12345"]})
        discovery._join(coordinator, "wallbox", _wallbox_report(*order))
        assert base.args["num_cars"] == 2
        assert base.args["car_charging_power"] == ["sensor.unit67890_power", "sensor.unit12345_power"]
        coordinator.report("wallbox", _wallbox_report("12345"))
        assert base.args["car_charging_power"] == [None, "sensor.unit12345_power"]
        assert coordinator.charger_car("wallbox", "wallbox:12345")[0] == 1
        coordinator.report("wallbox", _wallbox_report())
        assert "car_charging_energy" not in base.args
        coordinator.report("wallbox", _wallbox_report(*order))
        assert coordinator.charger_car("wallbox", "wallbox:67890")[0] == 0
    for choices in (["wallbox"], ["wallbox:12345", "wallbox:12345"], ["missing"], ["wallbox:"], ["wallbox:123"], [42], ["none"] * 9, "wallbox"):
        base, coordinator = discovery._setup({"num_cars": 2, "car_charger": choices})
        discovery._join(coordinator, "wallbox", _wallbox_report("12345", "67890"))
        assert not coordinator.car_answers and coordinator.warned, (choices, base.args)
        assert "car_charging_planned" not in base.args
    base, coordinator = discovery._setup({"car_charger": ["wallbox"]})
    discovery._join(coordinator, "wallbox", _wallbox_report("12345"))
    coordinator.report("wallbox", _wallbox_report("67890"))
    assert not coordinator.car_answers
    coordinator.report("wallbox", _wallbox_report("12345"))
    assert coordinator.charger_car("wallbox", "wallbox:12345")[0] == 0
    print("PASS: serial order, omission, replacement, duplicate and invalid choices")
    return 0


def test_fallback():
    """Leave gaps for hand-wired and supplier cars. Only the other positions are free."""
    for choices in (["none", "", "myenergi"], [None, "hypervolt"], []):
        base, coordinator = discovery._setup({"num_cars": 2, "car_charger": choices, "octopus_intelligent_slot": "binary_sensor.dispatch"})
        discovery._join(coordinator, "myenergi")
        discovery._join(coordinator, "hypervolt")
        assert base.args["car_charging_energy"] == [None, "sensor.hypervolt_energy", "sensor.myenergi_energy"], base.args
        assert base.args["num_cars"] == 3
        coordinator.report("hypervolt", {"automatic": True})
        if "hypervolt" in choices:
            assert not coordinator.car_answers
    base, coordinator = discovery._setup({"car_charger": [None], "car_charging_power": "sensor.independent"})
    discovery._join(coordinator, "hypervolt")
    assert base.args["car_charging_power"] == ["sensor.independent", "sensor.hypervolt_power"]
    base, coordinator = discovery._setup({"car_charger": ["none", "hypervolt"], "car_charging_power": ["sensor.hypervolt_power", None]})
    discovery._join(coordinator, "hypervolt")
    assert base.args["car_charging_power"] == [None, "sensor.hypervolt_power"]
    discovery._join(coordinator, "alphaess", discovery._energy_report("alphaess"))
    discovery._join(coordinator, "sigenergy", discovery._energy_report("sigenergy"))
    assert base.args["car_charging_energy"] == [None, "sensor.hypervolt_energy", "sensor.alphaess_energy", "sensor.sigenergy_energy"]
    assert base.args["num_cars"] == 2
    base, coordinator = discovery._setup({"car_charger": ["none", "gateway"]})
    discovery._join(coordinator, "gecloud", discovery._charger_report("gecloud", serial="ABC123", connection="cloud"))
    discovery._join(coordinator, "gateway", discovery._charger_report("gateway", serial="abc123", connection="local"))
    assert coordinator.charger_car("gecloud", "gecloud:1") is None
    assert base.args["car_charging_power"] == [None, "sensor.gateway_power"]
    print("PASS: spare cars, serial deduplication and energy-only tail")
    return 0


def test_components():
    """Use the real reports, names and publication conventions of all eight integrations."""
    for name, expected in discovery._every_integration().items():
        choices = ["ohme", "none"] if name == "ohme" else ["none", name]
        if name in ("alphaess", "sigenergy"):
            choices = ["none"]
        base = discovery._charger_base({"car_charger": choices, "num_cars": len(choices)})
        if name == "alphaess":
            discovery._start_alphaess(base)
        elif name == "sigenergy":
            discovery._start_sigenergy(base)
        else:
            discovery._start_charger(base, name)
        for key, values in expected.items():
            assert base.args[key] == (values + [None] if name == "ohme" else [None] + values), (name, key, base.args[key])
    base = discovery._charger_base({"num_cars": 2, "car_charger": ["none", "ohme"], "octopus_intelligent_slot": "binary_sensor.supplier"})
    actions = discovery._start_charger(base, "ohme")
    assert not base.components.coordinator.car_answers and not actions()
    assert base.args["octopus_intelligent_slot"] == "binary_sensor.supplier"
    print("PASS: six control routes, two energy reporters and Ohme's fixed position")
    return 0


def test_changed_while_planning():
    """A new report while calculating or saving a STOP cannot give the new charger an old command."""
    base, api, charger = _hypervolt()
    coordinator = base.components.coordinator
    generation = _begin(base, [1])
    discovery._publish_plans(base, 1)
    base.car_plan_published = base.now_utc + timedelta(minutes=1)
    report = coordinator.reports["hypervolt"]
    coordinator.report("hypervolt", {"automatic": True})
    assert not _tick(api)
    coordinator.report("hypervolt", report)
    coordinator.accept_car_plan(generation)
    assert coordinator.car_plan is None
    charger.release_state = "default"
    _plan(base, [0])

    async def withdraw():
        """Change Discovery's answer during the awaited persistence step."""
        coordinator.report("hypervolt", {"automatic": True})

    with mock.patch.object(api, "charger_control_save", withdraw):
        assert not _tick(api)
    assert not api.released_by_predbat
    coordinator.report("hypervolt", report)
    _plan(base, [0])
    assert _tick(api) == [(charger.charger_id, True)]
    charger.release_state = "released"
    assert not _tick(api)
    _plan(base, [1])
    charger.permission_at = time.time() - 300
    assert not _tick(api)
    assert api.transport.count("probe") == 1
    apply_snapshot(charger, {"release_state": "released"})
    assert _tick(api) == [(charger.charger_id, False)]
    print("PASS: stale HA, change during planning and persistence, stale permission and recovery")
    return 0


def test_pause_restart():
    """A manual switch decision supersedes the persisted automatic stop for this physical id."""
    base, api, charger = _hypervolt()
    storage = discovery.hypervolt_stubs._Storage()
    base.components.register("storage", storage)
    charger.release_state = "default"
    _plan(base)
    assert _tick(api) == [(charger.charger_id, True)]
    charger.release_state = "released"
    switch = "switch." + api.entity_prefix(charger.charger_id) + "_charging"
    run_async(api.switch_event(switch, "turn_off"))
    _plan(base, [1])
    assert not _tick(api)
    run_async(api.process_events())
    record = next(iter(storage.data.values()))
    assert not record["released"] and record["manual_pauses"] == [charger.charger_id]
    base, api, charger = _hypervolt()
    base.components.register("storage", storage)
    run_async(api.load_control_state())
    assert api.manual_pauses == {charger.charger_id}
    _plan(base, [1])
    assert not _tick(api)
    run_async(api.switch_event_handler(switch, "turn_on"))
    assert ("request", charger.charger_id, "sync.apply", {"release": False}) in api.transport.calls
    assert not api.manual_pauses
    print("PASS: individual STOP, saved pause across restart and deliberate resume")
    return 0


def test_supplier_price():
    """Use Kraken's real dispatch fetch, the price/target planner and the Hypervolt transport."""
    from fetch import Fetch
    from plan import Plan
    from tests.test_kraken import make_kraken_api

    base, api, charger = _hypervolt()
    coordinator = base.components.coordinator
    kraken = make_kraken_api()
    kraken.base, kraken.args = base, base.args
    kraken.local_tz = base.local_tz
    kraken.intelligent_devices = {"ev-1": {"device_id": "ev-1", "completed_dispatches": []}}
    entity = kraken.get_entity_name("binary_sensor", "intelligent_dispatch_1")
    base.args["octopus_intelligent_slot"] = [entity]
    now = base.now_utc
    rows = [{"start": (now - timedelta(minutes=1)).isoformat(), "end": (now + timedelta(minutes=30)).isoformat(), "type": "SMART", "energyAddedKwh": 1.1}]

    def reply(data):
        """Do not republish to HA. A stale mirror must not defeat the latest actual observation."""
        kraken.async_graphql_query = mock.AsyncMock(return_value=data)
        run_async(kraken.async_fetch_dispatches())

    valid = {"flexPlannedDispatches": rows}
    reply(valid)
    planned = kraken.intelligent_devices["ev-1"]["planned_dispatches"]
    base.set_state_wrapper(entity, "on", {"planned_dispatches": planned})
    planner = Plan()
    planner.minutes_now, planner.site_import_limit = 0, 0
    planner.car_charging_plan_smart = [False, False]
    planner.car_charging_rate = [2.25, 7]
    planner.car_charging_plan_time = ["07:00:00", "07:00:00"]
    planner.car_charging_plan_max_price = [0, 7]
    planner.car_charging_loss = 0.95
    planner.car_charging_limit = [58, 56.94]
    planner.get_arg, planner.log = base.get_arg, base.log
    planner.num_cars = 2
    planner.car_charging_planned = [True, True]
    planner.car_charging_now = [True, False]
    planner.car_charging_plan_enable = [True, True]
    planner.car_charging_exclusive = [False, False]
    planner.car_charging_battery_size = [58, 94.9]
    planner.octopus_intelligent_charging = True

    def plan(price, soc, discounted=True):
        """Run the normal per-car planner, with an independent supplier window on car zero."""
        planner.car_charging_soc = [40, soc]
        generation = _begin(base, [0], discounted=discounted)
        planner.low_rates_tariff = [{"start": 0, "end": 30, "average": price}]
        planner.car_charging_slots = base.car_charging_slots
        Fetch.fetch_sensor_data_car_planning(planner)
        assert planner.car_planned_by_predbat == {1}
        base.octopus_slots_planned = {0: planned}
        coordinator.accept_car_plan(generation)

    charger.release_state = "default"
    plan(32.16, 40)
    assert _tick(api) == [(charger.charger_id, True)]
    charger.release_state = "released"
    plan(6.66, 56.94)
    assert not _tick(api)
    plan(6.66, 40)
    assert all(base.car_charging_slots)
    base.args["octopus_intelligent_slot"] = []
    assert not _tick(api)
    base.args["octopus_intelligent_slot"] = [entity]
    for answer in (None, {"flexPlannedDispatches": []}, {"flexPlannedDispatches": None}):
        reply(answer)
        assert not _tick(api), answer
    reply(valid)
    coordinator.observe_dispatch(entity, planned, now - timedelta(minutes=6))
    assert not _tick(api)
    reply(valid)
    plan(6.66, 40)
    assert _tick(api) == [(charger.charger_id, False)]
    charger.release_state = "default"
    reply({"flexPlannedDispatches": []})
    assert _tick(api) == [(charger.charger_id, True)]
    charger.release_state = "released"
    reply(None)
    plan(6.66, 40, discounted=False)
    assert _tick(api) == [(charger.charger_id, False)]
    print("PASS: supplier and direct charging, price, target, outage, expiry, withdrawal and independent tariff")
    return 0


def test_separate_plan_sensor():
    """Only the configured planned feed can validate a discount. History can lag in either direction."""
    from fetch import Fetch

    base, api, charger = _hypervolt()
    coordinator = base.components.coordinator
    history, forecast = "binary_sensor.history", "binary_sensor.forecast"
    base.args["octopus_intelligent_slot"] = [history]
    base.args["octopus_intelligent_planned_slot"] = forecast
    base.car_dispatch_plan = Fetch.car_dispatch_plan.__get__(base)
    base.car_planned_slot_entity = Fetch.car_planned_slot_entity.__get__(base)
    now = base.now_utc
    slots = [{"start": (now - timedelta(minutes=1)).isoformat(), "end": (now + timedelta(minutes=30)).isoformat()}]
    base.set_state_wrapper(history, "on", {"planned_dispatches": slots})
    base.set_state_wrapper(forecast, "on", {"planned_dispatches": slots})
    charger.release_state = "default"
    _plan(base)
    assert _tick(api) == [(charger.charger_id, True)]
    charger.release_state = "released"

    def accept():
        """Accept the original discount before rechecking the latest observations."""
        generation = _begin(base, [1], discounted=True)
        base.octopus_slots_planned = {0: slots}
        coordinator.accept_car_plan(generation)

    accept()
    base.set_state_wrapper(forecast, "off", {"planned_dispatches": []})
    assert not _tick(api), "history must not resurrect a withdrawn dispatch"
    base.args["octopus_intelligent_slot_action_config"] = "test"
    accept()
    assert not _tick(api), "an action cannot be rechecked from a cached sensor"
    del base.args["octopus_intelligent_slot_action_config"]
    base.set_state_wrapper(history, "off", {"planned_dispatches": []})
    base.set_state_wrapper(forecast, "on", {"planned_dispatches": slots})
    accept()
    assert _tick(api) == [(charger.charger_id, False)]
    print("PASS: dispatch checks follow the planned sensor independently of completed history")
    return 0


def test_hub_rechecks():
    """Do not send RemoteStartTransaction if authority changes while the profile goes out."""
    args = {"num_cars": 2, "car_charger": ["none", "gateway"]}
    base, coordinator, hub, sent = discovery._hub_home(args=args)
    assert not discovery._hub_actions(hub, sent)
    _plan(base, [1])
    assert discovery._hub_actions(hub, sent) == discovery.HUB_START
    assert all(item["charge_point_id"] == "CP0001" for item in sent)
    point = discovery.hub_stubs.ev_charger
    base, coordinator, hub, sent = discovery._hub_home(point(), point("CP0002"), args=args)
    _plan(base, [1])
    assert not discovery._hub_actions(hub, sent)
    base, coordinator, hub, sent = discovery._hub_home(args=args)
    _plan(base, [1])
    publish = hub._publish_raw

    async def interrupt(*args, **kwargs):
        """Let the profile through, then remove this plan."""
        result = await publish(*args, **kwargs)
        if sent:
            coordinator.begin_car_plan()
        return result

    hub._publish_raw = interrupt
    assert discovery._hub_actions(hub, sent) == ["SetChargingProfile"]
    print("PASS: Hub start rechecks the accepted plan after the profile")
    return 0


def test_other_chargers():
    """Explicit ordering over real adapters, including an already paused Wallbox."""
    base = discovery._charger_base({"num_cars": 2, "car_charger": ["myenergi", "gecloud"]})
    ge = discovery._start_charger(base, "gecloud")
    zappi = discovery._start_charger(base, "myenergi")
    cloud = base.components.get_component("gecloud")
    del cloud.async_send_evc_command
    sent = []

    async def record(url, **kwargs):
        """Record the targeted Cloud command."""
        sent.append((kwargs["uuid"], kwargs["command"]))
        return {"success": True}

    cloud.async_get_inverter_data = record
    _plan(base, [1])
    ge()
    assert sent == [("evc-1", "start-charge")], sent
    _plan(base, [0])
    assert zappi() == ["start"]
    ge()
    assert sent[-1] == ("evc-1", "stop-charge")
    base = discovery._charger_base({"num_cars": 2, "car_charger": ["wallbox", "hypervolt"]})
    wallbox = discovery._make_wallbox(base)
    hypervolt = discovery._make_hypervolt(base)
    for component in (wallbox, hypervolt):
        assert run_async(component.run(0, True))
    _plan(base, [0, 1])
    assert discovery._commands(wallbox, hypervolt) == ([], [])
    charger = wallbox.ordered_chargers()[0]
    wallbox.paused_by_predbat.add(charger.charger_id)
    assert discovery._commands(wallbox, hypervolt) == (["resume"], [])
    print("PASS: explicit manufacturer order, Cloud UUID, Zappi and Wallbox control")
    return 0


def test_scheduler(my_predbat):
    """The production update hand-off occurs after execution, never after a refused or failed calculation."""
    from contextlib import ExitStack
    from tests import test_plan_execute_split as pipeline

    base, api, charger = _hypervolt()
    coordinator = base.components.coordinator
    _plan(base, [1])
    saved = pipeline._save_state(my_predbat)
    try:
        pipeline._quiet_bookkeeping(my_predbat)
        my_predbat.components = base.components
        with mock.patch.dict(my_predbat.args, {"car_charger": ["none", "hypervolt"]}), ExitStack() as stack:
            pipeline._patch_pipeline(my_predbat, stack)
            stack.enter_context(mock.patch.object(my_predbat, "record_final_run_status"))
            with mock.patch.object(my_predbat, "fetch_inverter_data", return_value=False):
                assert my_predbat.update_pred(scheduled=False) is None
            assert coordinator.car_plan is None and not _tick(api)
            assert my_predbat.update_pred(scheduled=False)["executed"]
            assert coordinator.car_plan is not None
            with mock.patch.object(my_predbat, "calculate_plan", side_effect=RuntimeError("aborted")):
                try:
                    my_predbat.update_pred(scheduled=False)
                    assert False, "expected the calculation to fail"
                except RuntimeError as exc:
                    assert str(exc) == "aborted"
            assert coordinator.car_plan is None
    finally:
        pipeline._restore_state(my_predbat, saved)
    print("PASS: production update rejects failed calculations and accepts recovery")
    return 0


def test_export_recovery():
    """A hold is tied to one vehicle and cannot be released during recalculation."""
    base, api, charger = _hypervolt()
    coordinator = base.components.coordinator
    charger.release_state = "default"
    key = charger.charger_id
    _plan(base, [0], [1])

    def step(wanted):
        """One production hold step for the assigned charger."""
        api.transport.calls.clear()
        run_async(api.charger_control_force_hold_one(1, key, charger, api.now_utc_exact, wanted))
        return [call[3]["release"] for call in api.transport.calls if call[0] == "request"]

    assert not step(True)
    assert step(True) == [True]
    assert api.charger_control_force_holds[key]["car"] == 1
    charger.release_state = "released"
    assert not step(True)
    coordinator.begin_car_plan()
    assert not step(False)
    # A hold restored from a previous run can expire with cancellation switched off.
    api.charger_control_force_holds[key]["end"] = (api.now_utc_exact - timedelta(minutes=5)).isoformat()
    _plan(base, [0])
    assert not _tick(api)
    assert key in api.charger_control_force_holds
    _plan(base, [1])
    assert _tick(api) == [(key, False)]
    charger.release_state = "default"
    assert not step(False)
    assert key not in api.charger_control_force_holds
    print("PASS: only hand back a known charger after a fresh plan")
    return 0


def test_independent_retry():
    """During Cloud retry a replacement plan revokes the old command. An unrelated Zappi can progress."""
    base = discovery._charger_base({"num_cars": 2, "car_charger": ["gecloud", "myenergi"]})
    ge = discovery._start_charger(base, "gecloud")
    zappi = discovery._start_charger(base, "myenergi")
    cloud = base.components.get_component("gecloud")
    del cloud.async_send_evc_command
    _plan(base, [0])
    attempts = []

    async def refuse(url, **kwargs):
        """A real command attempt, then loss of its window before the next attempt."""
        attempts.append(kwargs["command"])
        if len(attempts) > 1:
            return {"success": True}
        _plan(base, [1])
        return None

    cloud.async_get_inverter_data = refuse
    with mock.patch("gecloud.RETRY_FACTOR", 0):
        ge()
    assert attempts == ["start-charge"], attempts
    assert zappi() == ["start"]
    print("PASS: a retry cannot outlive the plan and another manufacturer can still charge")
    return 0


def test_unplugged():
    """The unplugged settlement step runs before the shared loop. It too must wait for acceptance."""
    base, api, charger = _hypervolt()
    charger.release_state = "default"
    _plan(base)
    assert _tick(api) == [(charger.charger_id, True)]
    charger.release_state = "released"
    charger.pilot_status = "A"
    _begin(base)
    assert not _tick(api)
    assert charger.charger_id in api.released_by_predbat
    _plan(base, [1])
    assert _tick(api) == [(charger.charger_id, False)]
    assert not api.released_by_predbat
    print("PASS: unplugging cannot release from a provisional plan")
    return 0


def test_stale_stop():
    """A stale permission reading is no basis for acquiring ownership over a possible user stop."""
    base, api, charger = _hypervolt()
    charger.release_state = "default"
    charger.permission_at = time.time() - 300
    charger.charging = False
    _plan(base)
    assert not _tick(api)
    assert api.transport.count("probe") == 1
    apply_snapshot(charger, {"release_state": "released"})
    _plan(base, [1])
    assert not _tick(api)
    assert not api.released_by_predbat
    charger.charging = True
    charger.release_state = "default"
    charger.permission_at = 0
    _plan(base)
    assert _tick(api) == [(charger.charger_id, True)]
    assert not api.released_by_predbat
    print("PASS: stale permission cannot earn release rights, protective stop remains available")
    return 0
