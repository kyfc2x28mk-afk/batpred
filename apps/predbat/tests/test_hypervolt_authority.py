"""Test Hypervolt ownership through the transport, event queue, storage and scheduler."""

import asyncio
import copy
import datetime
import json
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import hypervolt as hv
from car_charger_control import ChargerControlDeferred
from components import Components
from tests.test_hypervolt import CONTROL_NOW, CONTROL_TZ, NUMBER, OTHER_ID, SWITCH, V3_ID, _Storage, _commissioned_storage, _plan_window
from tests.test_infra import run_async
from mock_base import MockBase
from userinterface import UserInterface

DOCUMENT = (hv.HYPERVOLT_STORAGE_MODULE, hv.HYPERVOLT_CONTROL_STATE)
SLOT = "binary_sensor.predbat_car_charging_slot_1"


class ChargerRun:
    """Use production discovery, sync requests and frame parsing against a local charger."""

    def __init__(self, storage=None):
        """Keep the supplier on car zero and an independently identified charger on car one."""
        self.seconds = 0
        self.storage = storage or _Storage()
        base = MockBase()
        self.api = api = hv.HypervoltAPI(base, username="test", password="test", automatic=True, hypervolt_control=True, hypervolt_car_index=1)
        api.component_name = "hypervolt"
        api.local_tz = base.local_tz = CONTROL_TZ
        base.components = Components(base)
        base.components.components.update(storage=self.storage, hypervolt=api, kraken=SimpleNamespace(api_started=True))
        base.dashboard_item = base.set_state_wrapper
        base.CONFIG_ITEMS = []
        base.args.update(num_cars=2, octopus_intelligent_slot=["binary_sensor.edf_dispatch"], car_charging_cancel_for_export=False, hypervolt_car_index=1)
        base.args_from_apps_yaml.update(base.args)
        base.set_state_wrapper("binary_sensor.edf_dispatch", "on", {"is_charger": False})
        base.set_state_wrapper(SLOT, "off", {"planned": []})
        base.plan_valid = False
        base.plan_last_updated = None
        base.charger_binding_version = 0
        base.planned_charger_binding_version = -1
        self.transport = api.transport
        self.transport.authenticate = AsyncMock()
        self.transport.token_due = lambda: False
        self.transport._start_link = self.connect
        self.transport.list_chargers = self.listing
        self.omit = False
        self.initial = "default"
        self.reply = "ack"
        self.frames = []
        self.at_send = []

    def now(self):
        """Return the exact virtual time."""
        return CONTROL_NOW + datetime.timedelta(seconds=self.seconds)

    def plan(self, duration=0):
        """Complete a synthetic plan on the current mapping."""
        base = self.api.base
        base.plan_valid = True
        base.plan_last_updated = self.now()
        base.planned_charger_binding_version = base.charger_binding_version
        windows = [_plan_window(self.now(), self.now() + datetime.timedelta(seconds=duration))] if duration else []
        base.set_state_wrapper(SLOT, "on" if windows else "off", {"planned": windows})

    async def listing(self):
        """Omit the device for exactly one successful refresh when requested."""
        return [] if self.omit and self.seconds == 1800 else [{"id": V3_ID, "model": "Home 3 Pro"}]

    def connect(self, link):
        """Supply a new authenticated connection without starting a network reader."""
        link.authenticated = True
        link.sync = SimpleNamespace(send_str=self.send, close=AsyncMock())
        link.tasks = [asyncio.create_task(asyncio.Event().wait())]
        if self.seconds == 0:
            self.report(self.initial)

    def report(self, permission=None, charging=False):
        """Supply a permission snapshot or just a live session and pilot."""
        if permission is not None:
            self.transport.on_message(V3_ID, "sync.snapshot", {"release_state": permission})
        self.transport.on_message(V3_ID, "get.session", {"charging": charging, "ev_power": 7200 if charging else 0})
        self.transport.on_message(V3_ID, "get.pilot_status", {"pilot_status": "C" if charging else "B"})

    async def frame(self, **message):
        """Supply a reply or unsolicited state change through the socket parser."""
        await self.transport._handle_sync_frame(self.transport.links[V3_ID], json.dumps(message))

    async def send(self, text):
        """Read the durable ownership at each wire request, then deliver the selected outcome."""
        request = json.loads(text)
        params = request.get("params", {})
        if "release" not in params:
            self.frames.append((self.seconds, params.get("max_current", request["method"])))
            await self.frame(id=request["id"], result=[])
            return
        self.frames.append((self.seconds, "STOP" if params["release"] else "ALLOW"))
        self.at_send.append(copy.deepcopy(await self.storage.load(*DOCUMENT)))
        if self.reply == "timeout":
            self.late_id = request["id"]
            return
        if self.reply == "refused":
            await self.frame(id=request["id"], error={"message": "refused"})
            return
        result = [] if self.reply == "empty" else [{"release_state": "released" if params["release"] else "default"}]
        await self.frame(id=request["id"], result=result)

    def commands(self):
        """Keep probes and setting changes distinct from permission requests."""
        return [(t, action) for t, action in self.frames if action in ("ALLOW", "STOP")]

    async def tick(self, seconds):
        """Run one real component cycle at the given elapsed time."""
        self.seconds = seconds
        assert await self.api.run(seconds, seconds == 0)
        self.api.api_started = True

    async def owned(self):
        """Acquire a confirmed STOP using only ordinary component calls."""
        await self.tick(0)
        self.seconds = 15
        self.plan()
        await self.tick(30)
        await self.tick(60)
        assert self.commands() == [(30, "STOP")]
        assert self.at_send[0]["pending_stops"] == [V3_ID]
        assert (await self.storage.load(*DOCUMENT))["held_cars"] == {V3_ID: 1}
        assert not self.api.pending_stops


async def exercise(case, *args, storage=None):
    """Run an isolated scenario on one virtual clock and always close its links."""
    run = ChargerRun(storage)
    with patch.object(hv, "time", SimpleNamespace(time=lambda: run.now().timestamp())), patch.object(hv.HypervoltAPI, "now_utc_exact", property(lambda _: run.now())):
        try:
            await case(run, *args)
        finally:
            await run.api.final()


async def omission(run, manual):
    """Drive the real five-second sleeps across loss and return of the physical charger."""
    run.omit = True
    api = run.api
    old = None
    checks = []

    async def advance(seconds):
        """Inject events at their original offsets, outside the component tick."""
        nonlocal old
        run.seconds += seconds
        now = run.seconds
        if now in (15, 3615, 3800):
            run.plan(600 if now == 3800 else 0)
        if now % 60 == 5 and V3_ID in run.transport.chargers:
            run.report("released" if now == 3605 else None)
        if now == 1795:
            old = run.transport.chargers[V3_ID]
            assert run.commands() == [(30, "STOP")]
            if manual:
                await UserInterface.switch_event(api.base, None, {"service": "turn_off", "service_data": {"entity_id": SWITCH}}, None)
                saved = await run.storage.load(*DOCUMENT)
                assert saved["manual_pauses"] == saved["manual_stop_due"] == [V3_ID]
        if now == 1805:
            assert V3_ID not in run.transport.chargers and not api.queued_events
            if manual:
                saved = await run.storage.load(*DOCUMENT)
                checks.append(saved.get("manual_stop_due") == saved.get("manual_pauses") == [V3_ID] and V3_ID in api.manual_pauses)
        if now == 3610:
            assert run.transport.chargers[V3_ID] is not old
        if now in (3665, 3815) and manual:
            saved = await run.storage.load(*DOCUMENT)
            attrs = api.base.entities[SWITCH]["attributes"]
            checks.append(saved.get("manual_pauses") == [V3_ID] and attrs["manual_pause_active"] and attrs["automatic_release_blocked"])
        if now == 3820 and manual:
            await api.switch_event(SWITCH.replace(V3_ID, OTHER_ID), "turn_on")
        if now == 3850:
            if manual:
                assert run.commands() == [(30, "STOP")], run.frames
                assert checks == [True, True, True]
                await api.switch_event(SWITCH, "turn_on")
        if now >= 3910:
            api.api_stop = True

    with patch.object(asyncio, "sleep", advance):
        await api.start()
    assert run.commands() == [(30, "STOP"), (3900 if manual else 3810, "ALLOW")], run.frames
    assert not (await run.storage.load(*DOCUMENT)).get("manual_pauses")


def test_pause_during_inventory_loss():
    """A durable user veto survives rediscovery and only the same switch can lift it."""
    for manual in (True, False):
        with tempfile.TemporaryDirectory() as directory:
            run_async(exercise(omission, manual, storage=_commissioned_storage(directory)))


async def failed_delivery(run, fault):
    """Interrupt an admitted pause after the original STOP and before a new plan."""
    await run.owned()
    run.seconds = 100
    await run.api.switch_event(SWITCH, "turn_off")
    assert (await run.storage.load(*DOCUMENT))["manual_stop_due"] == [V3_ID]
    run.transport.links[V3_ID].authenticated = fault != "disconnect"
    run.api.base.args["set_read_only"] = fault == "read_only"
    run.reply = fault
    await run.tick(120)
    run.seconds = 145
    run.transport.links[V3_ID].authenticated = True
    run.api.base.args["set_read_only"] = False
    run.reply = "ack"
    run.report("released")
    run.plan(600)
    await run.tick(150)
    assert run.commands() == [(30, "STOP")] + ([(120, "STOP")] if fault == "refused" else [])
    assert (await run.storage.load(*DOCUMENT))["manual_pauses"] == [V3_ID]
    assert V3_ID in run.api.manual_command_errors
    await exercise(restart_paused, storage=run.storage)


def test_accepted_pause_survives_failed_delivery():
    """Transport refusal, disconnect and read-only cannot restore automatic release authority."""
    for fault in ("refused", "disconnect", "read_only"):
        run_async(exercise(failed_delivery, fault))


async def permission(run, history):
    """Separate permission freshness, observed intervention and repeated identical snapshots."""
    await run.owned()
    run.seconds = 65
    if history == "intervene":
        await run.frame(method="sync.apply", params=[{"release_state": "default"}])
        run.report(charging=True)
    run.seconds = 80
    if history != "stale":
        await run.frame(method="sync.apply", params=[{"release_state": "released"}])
        run.report()
    if history == "intervene":
        snapshot = copy.deepcopy(await run.storage.load(*DOCUMENT))
        assert snapshot["released"] == []
        store = _Storage()
        store.data[DOCUMENT] = snapshot
        await exercise(restart_paused, storage=store)
    if history == "missing":
        run.transport.chargers[V3_ID].permission_at = None
    if history == "stale":
        for seconds in range(90, 301, 30):
            run.seconds = seconds
            run.report()
            await run.tick(seconds)
        assert run.frames == [(30, "STOP")]
    run.plan(600)
    run.seconds = 330 if history == "stale" else 90
    run.report()
    await run.tick(run.seconds)
    if history == "duplicate":
        assert run.commands() == [(30, "STOP"), (90, "ALLOW")]
    else:
        assert run.commands() == [(30, "STOP")], (history, run.frames)
        if history in ("stale", "missing"):
            assert (await run.storage.load(*DOCUMENT))["released"] == [V3_ID]
            run.report("released")
            await run.tick(run.seconds + 30)
            assert run.commands()[-1][1] == "ALLOW"


def test_permission_is_independent_of_session():
    """Neither elapsed nor absent permission is renewed by fresh session readings."""
    for history in ("stale", "missing", "intervene", "duplicate"):
        run_async(exercise(permission, history))


async def stale_at_expiry(run):
    """A stale default on an idle charger cannot establish who owns the next observed pause."""
    await run.tick(0)
    run.seconds = 15
    run.plan(300)
    for seconds in range(30, 361, 30):
        run.seconds = seconds
        run.report()
        await run.tick(seconds)
    assert run.frames == [(330, "sync.snapshot")], run.frames
    run.report("released")
    run.plan(600)
    await run.tick(390)
    assert not run.commands() and not run.api.released_by_predbat


def test_stale_default_at_window_end():
    """Only probe when the next decision requires permission."""
    run_async(exercise(stale_at_expiry))


async def late_allow(run):
    """Time out a real request, then parse a late default followed by another pause."""
    await run.owned()
    run.seconds = 90
    run.plan(600)
    run.reply = "timeout"
    with patch.object(hv, "COMMAND_TIMEOUT_SECONDS", 0.001):
        await run.tick(90)
    assert run.commands()[-1] == (90, "ALLOW")
    run.reply = "ack"
    run.seconds = 101
    await run.frame(id=run.late_id, result=[{"release_state": "default"}])
    run.seconds = 102
    run.report(charging=True)
    run.seconds = 112
    await run.frame(method="sync.apply", params=[{"release_state": "released"}])
    run.seconds = 113
    run.report()
    snapshot = copy.deepcopy(await run.storage.load(*DOCUMENT))
    await run.tick(120)
    await run.tick(150)
    assert run.commands() == [(30, "STOP"), (90, "ALLOW")], run.frames
    assert V3_ID in run.at_send[-1]["uncertain_stops"]
    for document in (snapshot, run.at_send[-1]):
        store = _Storage()
        store.data[DOCUMENT] = document
        await exercise(restart_paused, storage=store)


async def restart_paused(run):
    """Recreate the process with a fresh cheap plan and an apparently paused charger."""
    run.initial = "released"
    await run.tick(0)
    run.seconds = 15
    run.plan(600)
    await run.tick(30)
    await run.tick(60)
    assert not run.commands(), run.frames


def test_late_allow_and_restart():
    """An unconfirmed ALLOW cannot lend ownership to a later external pause."""
    run_async(exercise(late_allow))


async def switch_over_stop(run, response):
    """Interrupt an individual resume of a still owned automatic STOP and reboot twice."""
    await run.owned()
    run.seconds = 100
    run.plan(600)
    await run.api.switch_event(SWITCH, "turn_on")
    run.reply = response
    with patch.object(hv, "COMMAND_TIMEOUT_SECONDS", 0.001):
        await run.tick(120)
    assert run.commands() == [(30, "STOP"), (120, "ALLOW")]
    assert run.at_send[-1]["pending_allows"] == [V3_ID]
    for saved in (run.at_send[-1], await run.storage.load(*DOCUMENT)):
        store = _Storage()
        store.data[DOCUMENT] = copy.deepcopy(saved)
        await exercise(restart_paused, storage=store)
    run.reply = "ack"
    run.seconds = 135
    run.report("released")
    await run.tick(150)
    await run.tick(180)
    assert len(run.commands()) == 2
    await run.api.switch_event(SWITCH, "turn_on")
    await run.tick(240)
    assert run.commands()[-1] == (240, "ALLOW")
    assert not (await run.storage.load(*DOCUMENT)).get("pending_allows")


def test_switch_over_automatic_stop():
    """Switch actions consume prior automatic ownership even on missing replies or snapshots."""
    for response in ("empty", "timeout"):
        run_async(exercise(switch_over_stop, response))


async def delayed_stop(run):
    """A permission change during delayed STOP confirmation revokes the earlier claim."""
    await run.tick(0)
    run.seconds = 15
    run.plan()
    run.reply = "empty"
    await run.tick(30)
    run.seconds = 35
    await run.frame(method="sync.apply", params=[{"release_state": "released"}])
    run.seconds = 40
    await run.frame(method="sync.apply", params=[{"release_state": "default"}])
    run.report(charging=True)
    run.seconds = 50
    await run.frame(method="sync.apply", params=[{"release_state": "released"}])
    run.report()
    run.plan(600)
    await run.tick(60)
    await run.tick(90)
    assert run.commands() == [(30, "STOP")]
    await exercise(restart_paused, storage=run.storage)


def test_intervention_before_settlement():
    """Even a positive STOP reply cannot identify a pause after another controller intervenes."""
    run_async(exercise(delayed_stop))


async def contradictory(run, invalid, failure=None, fresh=False):
    """An empty ALLOW acknowledgement and continuing draw must not defeat a window end."""
    await run.owned()
    run.seconds = 90
    run.plan(300)
    run.reply = "empty"
    await run.tick(90)
    run.reply = "ack"
    for t in range(120, 451 if failure else 421, 30):
        run.seconds = t
        run.transport.links[V3_ID].authenticated = not (failure == "disconnect" and t == 390)
        run.reply = "refused" if failure == "refused" and t == 390 else "ack"
        if fresh:
            run.report("default", True)
        elif t == 120 or not invalid:
            run.report(charging=True)
        else:
            run.transport.on_message(V3_ID, "get.session", {"ev_power": 7200, "watt_hours": t})
            run.transport.on_message(V3_ID, "get.pilot_status", {"pilot_status": "C"})
        if t == 360 and invalid:
            run.api.base.plan_valid = False
        await run.tick(t)
    expected = [(30, "STOP"), (90, "ALLOW"), (420 if failure == "disconnect" else 390, "STOP")]
    if failure == "refused":
        expected.append((450, "STOP"))
    assert run.commands() == expected, run.frames
    probes = sum(action == "sync.snapshot" for _, action in run.frames)
    assert probes == 0 if fresh else 1 <= probes <= 3


async def contradictory_after_stop(run, outcome):
    """A protective STOP cannot inherit a prior confirmation, even across a reboot."""
    await run.owned()
    run.seconds = 85
    run.report(charging=True)
    run.reply = outcome
    with patch.object(hv, "COMMAND_TIMEOUT_SECONDS", 0.001):
        await run.tick(90)
    run.seconds = 107
    run.reply = "ack"
    await run.frame(method="sync.apply", params=[{"release_state": "released"}])
    run.report()
    run.plan(600)
    await run.tick(120)
    assert run.commands() == [(30, "STOP"), (90, "STOP")], run.frames
    for document in (run.at_send[1], await run.storage.load(*DOCUMENT)):
        assert document["uncertain_stops"] == [V3_ID]
        storage = _Storage()
        storage.data[DOCUMENT] = copy.deepcopy(document)
        await exercise(restart_paused, storage=storage)
    await run.api.switch_event(SWITCH, "turn_on")
    await run.tick(180)
    assert run.commands()[-1] == (180, "ALLOW")


def test_protective_stop_on_conflicting_power():
    """Recheck the permission and retain accepted STOP protection even on plan failure."""
    for outcome in ("timeout", "ack"):
        run_async(exercise(contradictory_after_stop, outcome))
    for invalid in (False, True):
        run_async(exercise(contradictory, invalid))
    for failure in ("refused", "disconnect"):
        run_async(exercise(contradictory, True, failure))
        run_async(exercise(contradictory, True, failure, True))


async def export_reassertion(run, outcome):
    """Push a live default between a confirmed export pause and the next control tick."""
    api = run.api
    api.base.args["car_charging_cancel_for_export"] = True
    await run.tick(0)
    run.seconds = 15
    run.plan()
    end = run.now() + datetime.timedelta(seconds=225)
    api.base.set_state_wrapper(SLOT, "off", {"planned": [], "cancelled_for_export": [_plan_window(run.now(), end)]})
    await run.tick(30)
    if outcome == "delayed":
        run.reply = "empty"
    if outcome == "ack":
        save = run.storage.save

        async def with_session(module, name, document):
            """Unrelated telemetry arriving during a write cannot revoke its preparation."""
            await run.frame(method="get.session", params={"charging": False})
            return await save(module, name, document)

        with patch.object(run.storage, "save", side_effect=with_session):
            await run.tick(60)
    else:
        await run.tick(60)
    if outcome == "delayed":
        for seconds, permission in ((65, "released"), (75, "default"), (80, "released")):
            run.seconds = seconds
            await run.frame(method="sync.apply", params=[{"release_state": permission}])
        await run.tick(90)
        assert run.commands() == [(60, "STOP")]
        await exercise(restart_export, False, storage=run.storage)
        return
    await run.tick(90)
    assert run.commands() == [(60, "STOP")]
    assert (await run.storage.load(*DOCUMENT))["force_holds"][V3_ID]["stopped"]
    run.seconds = 105
    await run.frame(method="sync.apply", params=[{"release_state": "default"}])
    if outcome == "external":
        storage = _Storage()
        storage.data[DOCUMENT] = await run.storage.load(*DOCUMENT)
        await exercise(restart_export, False, storage=storage)
        run.seconds = 110
        await run.frame(method="sync.apply", params=[{"release_state": "released"}])
    run.reply = outcome
    with patch.object(hv, "COMMAND_TIMEOUT_SECONDS", 0.001):
        await run.tick(120)
    run.reply = "ack"
    if outcome in ("timeout", "refused"):
        run.seconds = 130
        await run.frame(method="sync.apply", params=[{"release_state": "released"}])
    for seconds in (150, 180, 210):
        await run.tick(seconds)
    run.seconds = 225
    run.plan(600)
    await run.tick(240)
    expected = [(60, "STOP")]
    if outcome != "external":
        expected.append((120, "STOP"))
    if outcome == "ack":
        expected.append((240, "ALLOW"))
    assert run.commands() == expected, (outcome, run.frames)
    if outcome in ("ack", "timeout"):
        provisional = run.at_send[1]["force_holds"][V3_ID]
        assert provisional["stopped"] is False and provisional["saved"] == {"release_state": "default"}
    if outcome == "timeout":
        assert (await run.storage.load(*DOCUMENT))["uncertain_stops"] == [V3_ID]
        # A crash just after sending leaves only the provisional record.
        storage = _Storage()
        storage.data[DOCUMENT] = run.at_send[1]
        await exercise(restart_export, True, storage=storage)


async def restart_export(run, uncertain):
    """Even with cancellation enabled, never hand back a STOP lost across a restart."""
    run.api.base.args["car_charging_cancel_for_export"] = True
    await restart_paused(run)
    run.seconds = 225
    run.plan(600)
    run.report("released")
    await run.tick(240)
    assert not run.commands() and (V3_ID in run.api.uncertain_stops) == uncertain, run.frames


def test_export_reassertion_after_resume():
    """A second successful STOP can earn a new hand-back, independent of the first."""
    for outcome in ("ack", "external", "refused", "timeout", "delayed"):
        with tempfile.TemporaryDirectory() as directory:
            run_async(exercise(export_reassertion, outcome, storage=_commissioned_storage(directory)))


async def disabled_export(run, stopped, expiry):
    """Keep the release obligation until a valid physical recovery switch is operated."""
    hold = {"car": 1, "stopped": stopped, "saved": {"release_state": "default"}, "end": (run.now() + datetime.timedelta(seconds=expiry)).isoformat()}
    await run.storage.save(*DOCUMENT, {"force_holds": {V3_ID: hold}, "released": [], "control_enabled": True})
    await restart_paused(run)
    saved = await run.storage.load(*DOCUMENT)
    if type(stopped) is not bool:
        assert not run.api.control_state_loaded and saved["force_holds"][V3_ID] == hold
        await run.api.switch_event(SWITCH, "turn_on")
        await run.tick(120)
        assert not run.commands() and await run.storage.load(*DOCUMENT) == saved
        return
    assert V3_ID in saved["force_holds"] and V3_ID in saved["uncertain_stops"]
    await run.api.switch_event(SWITCH, "turn_on")
    await run.tick(120)
    assert run.commands() == [(120, "ALLOW")]
    assert not (await run.storage.load(*DOCUMENT)).get("uncertain_stops")


def test_disabled_export_recovery():
    """A stale hold, even with a truthy string, cannot authorise an automatic release."""
    for stopped in (True, False, "false"):
        for expiry in (-300, 300):
            run_async(exercise(disabled_export, stopped, expiry))


async def hold_during_release(run, reason):
    """Change authority during the attempted release's save and inspect the actual request list."""
    await run.owned()
    api = run.api
    charger = run.transport.chargers[V3_ID]
    save = run.storage.save
    saved = []

    async def intervene(module, name, document):
        """Intervene only in the write that records an impending release."""
        if document.get("pending_allows") and not saved:
            saved.append(copy.deepcopy(document))
            if reason == "save":
                return False
            if reason == "stale":
                charger.permission_at -= 300
            elif reason == "shutdown":
                api.api_stop = True
            elif reason == "switch":
                await api.switch_event(SWITCH, "turn_off")
            else:
                getattr(api, reason).add(V3_ID)
        return await save(module, name, document)

    with patch.object(run.storage, "save", side_effect=intervene):
        try:
            await api.charger_control_release_one(charger, False)
            raise AssertionError("hand-back accepted after authority changed")
        except ChargerControlDeferred:
            pass
    assert len(saved) == 1 and saved[0]["pending_allows"] == [V3_ID]
    assert run.commands() == [(30, "STOP")] and not api.pending_allows
    if reason == "switch":
        assert (await run.storage.load(*DOCUMENT))["manual_stop_due"] == [V3_ID]
    try:
        await api.switch_resume(charger, SWITCH)
        raise AssertionError("no individual switch event was being handled")
    except ChargerControlDeferred:
        pass


def test_release_checks_after_storage():
    """Exercise both independent vetoes at the final boundary, even without a queued switch."""
    for reason in ("manual_pauses", "manual_stop_due", "stale", "save", "shutdown", "switch"):
        run_async(exercise(hold_during_release, reason))


async def congestion(run, manual):
    """Replenish a slider on the same device as a due STOP without delaying the real transport."""
    await run.tick(0)
    run.seconds = 15
    run.plan(100)
    await run.tick(30)
    await run.tick(60)
    for value in range(6, 26):
        await run.api.number_event(NUMBER, value)
    if manual:
        await run.api.switch_event(SWITCH, "turn_off")
    send = run.send

    async def slow(text):
        """Inject a fresh slider setting while the current setting is in flight."""
        await send(text)
        if "max_current" in text:
            run.seconds += 6
            await run.api.number_event(NUMBER, 17)

    run.transport.links[V3_ID].sync.send_str = slow
    await run.tick(120)
    assert run.frames == [(120, 25000), (126, "STOP")], run.frames
    assert bool(run.api.manual_pauses) == manual
    assert len(run.api.queued_events) == 1
    run.transport.links[V3_ID].sync.send_str = send
    await run.tick(180)
    assert run.frames[-1] == (180, 17000) and not run.api.queued_events


def test_stop_under_slider_pressure():
    """Superseded settings and continuous arrivals cannot starve a manual or planned STOP."""
    for manual in (False, True):
        run_async(exercise(congestion, manual))


def run_hypervolt_authority_tests(my_predbat=None):
    """Run the offline Hypervolt permission, ownership and intervention regressions."""
    test_pause_during_inventory_loss()
    test_accepted_pause_survives_failed_delivery()
    test_permission_is_independent_of_session()
    test_stale_default_at_window_end()
    test_late_allow_and_restart()
    test_switch_over_automatic_stop()
    test_intervention_before_settlement()
    test_protective_stop_on_conflicting_power()
    test_export_reassertion_after_resume()
    test_disabled_export_recovery()
    test_release_checks_after_storage()
    test_stop_under_slider_pressure()
    return False
