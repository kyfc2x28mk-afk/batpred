"""Regressions from the charger assignment safety review, using in-memory transports."""

import asyncio
import datetime as dt
import time
import traceback
from unittest.mock import AsyncMock, PropertyMock, patch

from charger_mapping import ChargerCarMapping
from gecloud import EVC_COMMAND_START, EVC_COMMAND_STOP, GECloudDirect
from tests import test_gateway as gateway
from tests import test_ge_cloud as ge_test
from tests import test_hypervolt as hv
from tests import test_myenergi as zappi
from tests import test_ohme as ohme
from tests import test_wallbox as wallbox
from tests.test_infra import run_async
from utils import mask_secret_args

BASE_TIME = dt.datetime(2026, 12, 12, 2, 0, tzinfo=dt.timezone.utc)
WINDOW = {"start": "12-12 02:00:00", "end": "12-12 02:05:00"}
UUID = "uuid-1"


def ge_setup(explicit):
    """Ge setup."""
    ge = ge_test.MockGECloudDirect()
    ge.component_name = "gecloud"
    ge.automatic_evc = ge.evc_control = True
    ge.evc_control_enable()
    state = {"clock": BASE_TIME, "actions": []}
    ge.evc_device_list = [UUID]
    ge.evc_device = {UUID: {"serial_number": "ABCDEF", "status": "Preparing"}}
    ge.evc_status_polled_at[UUID] = BASE_TIME

    async def send(uuid, command, params, **kwargs):
        """Record Cloud commands without changing charger telemetry."""
        state["actions"].append(command)
        ge.evc_command_at[uuid] = state["clock"]
        return {"success": True}

    ge.async_send_evc_command = send
    suffix = "_1" if explicit else ""
    ge.base.num_cars = 2 if explicit else 1
    ge.config_args["num_cars"] = ge.base.num_cars
    ge.entity_attributes = {"binary_sensor.predbat_car_charging_slot" + suffix: {"planned": [WINDOW]}}
    if explicit:
        ge.base.args_from_apps_yaml = {"ge_cloud_evc_car_index": 1}
        ge.car_mapping = ChargerCarMapping(ge, "ge_cloud_evc_car_index", 1)

    async def tick(now):
        """Advance the fake Cloud command clock before polling."""
        state["clock"] = ge._now_utc_exact = now
        if explicit:
            await ge.mapped_evc_tick(now)
        else:
            await ge.charger_control_tick(now)

    return ge, state, tick


async def cloud_stop_after_start(explicit):
    """Cloud stop after start."""
    ge, state, tick = ge_setup(explicit)
    if explicit:
        await tick(BASE_TIME - dt.timedelta(minutes=1))
    ge.base.plan_valid = True
    ge.base.plan_last_updated = BASE_TIME
    await tick(BASE_TIME)
    assert state["actions"] == [EVC_COMMAND_START], state
    await tick(BASE_TIME + dt.timedelta(minutes=5))
    return dict(actions=state["actions"], held=ge.charger_control_state)


async def cloud_supplier_takeover(explicit):
    """Cloud supplier takeover."""
    ge, state, tick = ge_setup(explicit)
    if explicit:
        await tick(BASE_TIME - dt.timedelta(minutes=2))
    ge.base.plan_valid = True
    ge.base.plan_last_updated = BASE_TIME - dt.timedelta(minutes=1)
    ge.evc_device[UUID]["status"] = "Charging"
    await tick(BASE_TIME - dt.timedelta(minutes=1))
    assert state["actions"] == [EVC_COMMAND_STOP], state
    slot = "binary_sensor.fake_supplier_dispatch"
    ge.config_args["octopus_intelligent_slot"] = [None, slot] if explicit else [slot]
    ge.entity_attributes[slot] = {"is_charger": True, "planned": [], "completed": []}
    ge.evc_device[UUID]["status"] = "Preparing"
    ge.entity_attributes["binary_sensor.predbat_car_charging_slot" + ("_1" if explicit else "")] = {"planned": []}
    await tick(BASE_TIME)
    return dict(actions=state["actions"], held=ge.charger_control_state)


async def cloud_inactive_gateway():
    """Only a configured and enabled Gateway can claim Cloud's EV write route."""
    ge = ge_test.MockGECloudDirect()
    ge.async_get_inverter_data = AsyncMock(return_value={"success": True})
    gateway_args = {"gateway_evc_automatic": True, "gateway_evc_control": True}
    ge.base.get_arg = ge.get_arg
    for additional_args, claimed in (
        ({}, False),
        ({"gateway_device_id": "fake", "gateway_mqtt_host": "fake.invalid", "gateway_mqtt_token": "fake"}, True),
        ({"gateway_evc_control": " true "}, False),
        ({"gateway_evc_control": True, "gateway_display_only": True}, False),
        ({"gateway_display_only": False, "gateway_mqtt_token": None}, False),
    ):
        gateway_args.update(additional_args)
        ge.config_args.update(gateway_args)
        ge.base.args_from_apps_yaml = mask_secret_args(gateway_args)
        ge.async_get_inverter_data.reset_mock()
        result = await ge.async_send_evc_command(UUID, EVC_COMMAND_START, {})
        assert (result is None) == claimed
        assert ge.async_get_inverter_data.await_count == int(not claimed)


def make_gateway(explicit=True):
    """Make gateway."""
    fixture = gateway.TestEvControl()
    gw = fixture._make_gateway()
    fixture._set_charger(gw)
    if explicit:
        gw.base.args_from_apps_yaml["gateway_evc_car_index"] = 1
        gw.charger_control_setup("GatewayMQTT", "OCPP charger")
        gw.car_mapping = ChargerCarMapping(gw, "gateway_evc_car_index", 1)
        gw._ev_control_car_index = 0
        gw._ev_mapping_ready = False
        args = {}
        gw.get_arg = lambda key, default=None, **kwargs: args.get(key, default)
        gw.set_arg = args.__setitem__
        now = dt.datetime.now(gw.local_tz)
        gw.base.now_utc_exact = now
        gw.base.plan_valid = True
        gw.base.prediction_started = False
        gw.base.plan_last_updated = now + dt.timedelta(seconds=1)
        # The adapter reads its own clock. Keep binding before the simulated plan even on a busy runner.
        with patch.object(type(gw), "now_utc_exact", new_callable=PropertyMock, return_value=now):
            gw.configure_mapped_ev_car(gw._last_ev_status)
        assert gw._ev_mapping_ready
    return fixture, gw


GW_ARGS = {"gateway_evc_automatic": True, "gateway_evc_control": True, "gateway_device_id": "fake", "gateway_mqtt_host": "fake.invalid", "gateway_mqtt_token": "fake"}


def cloud_route(storage, control, explicit, gateway_on=False):
    """Drive discovery, polling and ownership persistence with only the Cloud API mocked."""
    ge, api, _ = ge_test._make_rediscovery_ge_cloud(ge_test._gec_devices(battery=["inv001"]), evc_devices=[{"uuid": UUID}])
    ge.component_name = "gecloud"
    args = {"ge_cloud_automatic_evc": True, "ge_cloud_evc_control": control, "num_cars": 2}
    if explicit:
        args["ge_cloud_evc_car_index"] = 0
    if gateway_on:
        args.update(GW_ARGS)
    ge.base.args_from_apps_yaml = mask_secret_args(args)
    ge.config_args.update(args)
    ge.base.get_arg = ge.get_arg
    ge.base.num_cars = 2
    GECloudDirect.initialize(ge, False, "key", True, automatic_evc=True, evc_control=control, evc_direct=True, ge_cloud_evc_car_index=args.get("ge_cloud_evc_car_index"))
    ge._mock_storage = storage
    ge.base.prediction_started = False
    ge.base.plan_valid = True
    ge.base.plan_last_updated = BASE_TIME
    ge.entity_attributes = {"binary_sensor.predbat_car_charging_slot": {"planned": []}}
    api.update(commands=[], status="Charging" if control else "SuspendedEVSE")

    async def read(uuid, previous):
        """Provide a stable Cloud serial unrelated to the opaque MQTT name."""
        return {"uuid": uuid, "serial_number": "CLOUD-" + uuid, "status": api["status"]}

    async def command(url, **kwargs):
        """Capture actual addressed requests, including retries."""
        api["commands"].append((kwargs["uuid"], kwargs["command"]))
        return {"success": True}

    async def poll(minute, first=False):
        """Advance the normal five-minute EV clock."""
        ge._now_utc_exact = BASE_TIME + dt.timedelta(minutes=minute)
        await ge.run(seconds=0 if first else minute * 60, first=first)

    ge.async_get_evc_device = read
    ge.async_get_inverter_data = command
    return ge, api, poll


def gateway_route(storage, ge=None, explicit=True):
    """Poll the Gateway with a live slot and only the non-EV housekeeping stubbed."""
    fixture, gw = make_gateway(explicit)
    fixture._in_window(gw)
    start, end = gw._ev_windows[0]
    windows = [{"start": start.strftime("%m-%d %H:%M:%S"), "end": end.strftime("%m-%d %H:%M:%S")}]
    gw.get_state_wrapper = lambda entity, **kwargs: windows if "car_charging_slot" in entity else None
    gw.base.args_from_apps_yaml.update(GW_ARGS)
    gw.base.get_arg = lambda setting, default=None, **kwargs: gw.base.args_from_apps_yaml.get(setting, default)
    components = {"gecloud": ge, "storage": storage}
    gw.base.components.get_component.side_effect = components.get
    gw._mqtt_task = gw._pending_plan = None
    gw._auto_configured = True
    gw.gateway_device_id, gw.mqtt_host = "fake", "fake.invalid"
    gw.refresh_discovery = lambda: None
    for name in ("_publish_display_binding", "_check_read_only_state", "_check_inverter_resets", "_check_rate_caps", "_check_commanded_serials", "_publish_predbat_data", "_check_token_refresh", "_republish_plan_if_stale"):
        setattr(gw, name, AsyncMock())

    async def poll():
        """Return only this pass's writes and fail on swallowed housekeeping errors."""
        gw.published.clear()
        with patch("gateway.HAS_AIOMQTT", True):
            assert await gw.run(60, False)
        assert "housekeeping error" not in str(gw.log.call_args_list), gw.log.call_args_list
        return fixture._actions(gw)

    return gw, poll


async def stored_cloud_pause(explicit):
    """Acquire an actual stop through a plan, without injecting saved ownership."""
    storage = wallbox._Storage()
    ge, api, poll = cloud_route(storage, True, explicit)
    await poll(0, True)
    if explicit:
        ge.base.plan_last_updated += dt.timedelta(minutes=5)
        await poll(5)
    assert api["commands"] == [(UUID, EVC_COMMAND_STOP)], api
    assert storage.data[("gecloud", "evc_control_state")]["held"] == {UUID: False}
    return storage


async def givenergy_transfer(explicit, phase):
    """A Cloud pause excludes Gateway even before the Cloud account has been read or if it was removed."""
    storage = await stored_cloud_pause(explicit)
    ge, api, poll = cloud_route(storage, False, explicit, True)
    if phase != "loading":
        await poll(10, True)
        assert ge.charger_control_state == {UUID: False} and not api["commands"]
    gw, run = gateway_route(storage, None if phase == "removed" else ge, explicit)
    actions = await run()
    assert not actions and not gw._ev_attempts["start"], (phase, actions)
    if phase == "loading":
        await poll(10, True)
    ge.base.args_from_apps_yaml["gateway_evc_control"] = False
    await poll(15)
    assert api["commands"] == [(UUID, EVC_COMMAND_START)] and not ge.charger_control_state, api
    assert storage.data[("gecloud", "evc_control_state")]["held"] == {}
    assert await run() == ["SetChargingProfile", "RemoteStartTransaction"]


async def givenergy_rediscovery():
    """A replacement must never inherit the original UUID's hand-back, even if the original disappears."""
    storage = await stored_cloud_pause(True)
    ge, api, poll = cloud_route(storage, False, True, True)
    await poll(10, True)
    api["evc"] = [{"uuid": "replacement"}]
    await poll(360)
    assert ge.evc_device_list == ["replacement"]
    assert ge.charger_control_state == {UUID: False}, ge.charger_control_state
    ge.base.args_from_apps_yaml["gateway_evc_control"] = False
    await poll(365)
    assert not api["commands"] and ge.charger_control_state == {UUID: False}
    api["evc"] = [{"uuid": UUID}]
    await poll(720)
    assert api["commands"] == [(UUID, EVC_COMMAND_START)] and not ge.charger_control_state, api


async def givenergy_refusal(explicit):
    """An empty Cloud refusal must not discard ownership on a route change."""
    storage = await stored_cloud_pause(explicit)
    ge, api, poll = cloud_route(storage, False, explicit)
    accept = ge.async_get_inverter_data
    ge.async_get_inverter_data = AsyncMock(return_value={})
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock):
        await poll(10, True)
    assert ge.async_get_inverter_data.await_count and ge.charger_control_state == {UUID: False}
    assert storage.data[("gecloud", "evc_control_state")]["held"] == {UUID: False}
    ge.async_get_inverter_data = accept
    await poll(15)
    assert api["commands"] == [(UUID, EVC_COMMAND_START)] and not ge.charger_control_state


async def givenergy_competing(explicit):
    """Neither route may write, even with dissimilar identifiers and disjoint car indices."""
    storage = wallbox._Storage()
    ge, api, poll = cloud_route(storage, True, explicit, True)
    await poll(0, True)
    ge.base.plan_last_updated += dt.timedelta(minutes=5)
    await poll(5)
    gw, run = gateway_route(storage, ge, explicit)
    gw.base.args_from_apps_yaml.update(ge.base.args_from_apps_yaml)
    assert not await run() and not api["commands"]
    gateway.TestEvControl._set_charger(gw, session_active=True, status="Charging")
    gw.get_state_wrapper = lambda *args, **kwargs: []
    assert not await run() and gw._ev_attempts == {"start": 0, "stop": 0}


async def givenergy_race(change):
    """Revalidate Gateway control after the storage read and between the profile and transaction."""
    storage = wallbox._Storage()
    gw, run = gateway_route(storage)
    args = gw.base.args_from_apps_yaml
    if change == "profile":
        publish = gw._publish_raw

        async def disable(topic, payload):
            """Remove permission between the two publishes."""
            result = await publish(topic, payload)
            args["gateway_evc_control"] = False
            return result

        gw._publish_raw = disable
        actions = await run()
        assert actions == ["SetChargingProfile"], actions
    else:

        async def load(module, key):
            """Change the owner or permission while storage is being read."""
            assert (module, key) == ("gecloud", "evc_control_state")
            if change == "read only":
                gw.base.set_read_only = True
            elif change == "claim":
                args.update(ge_cloud_automatic_evc=True, ge_cloud_evc_control=True)
            elif change == "unreadable":
                raise OSError("no storage")
            elif change == "ownership":
                ge, _, poll = cloud_route(await stored_cloud_pause(True), False, True, True)
                await poll(10, True)
                gw.base.components.get_component.side_effect = {"gecloud": ge, "storage": storage}.get

        storage.load = AsyncMock(side_effect=load)
        actions = await run()
        assert not actions and storage.load.await_count, actions
    assert not gw._ev_attempts["start"]


async def givenergy_cloud_retry(change):
    """Withdraw Cloud's right to hand back while waiting to retry a refused request."""
    storage = await stored_cloud_pause(True)
    ge, api, poll = cloud_route(storage, False, True)

    async def refuse(url, **kw):
        """A changed owner or new Gateway claim must stop the retry."""
        api["commands"].append((kw["uuid"], kw["command"]))
        if change == "claim":
            ge.config_args.update(GW_ARGS)
            ge.base.args_from_apps_yaml.update(GW_ARGS)
        elif change == "ownership":
            await ge.charger_control_forget(UUID)
        elif change == "supplier":
            ge.config_args["octopus_intelligent_slot"] = ["binary_sensor.supplier"]
            ge.entity_attributes["binary_sensor.supplier"] = {"is_charger": True}
        return {"success": False}

    ge.async_get_inverter_data = refuse
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock):
        await poll(10, True)
    assert api["commands"] == [(UUID, EVC_COMMAND_START)], api
    if change != "ownership":
        assert ge.charger_control_state == {UUID: False}


async def givenergy_save_race(change):
    """Transfer permission or turn on Gateway while a Cloud stop is being saved."""
    storage = wallbox._Storage()
    ge, api, poll = cloud_route(storage, True, True)
    save = storage.save
    injected = []

    async def write(module, key, document, **kwargs):
        """Race the actual pending stop, leaving unrelated Cloud writes alone."""
        await save(module, key, document, **kwargs)
        if document.get("pending_stops") and not injected:
            injected.append(True)
            if change == "claim":
                ge.config_args.update(GW_ARGS)
                ge.base.args_from_apps_yaml.update(GW_ARGS)
            elif change == "car":
                # Isolate the car check without changing the physical key.
                ge.charger_control_held_cars[UUID] = 1
            else:
                await ge.charger_control_forget(UUID)

    storage.save = write
    ge.base.plan_valid = False
    await poll(-5, True)
    ge.base.plan_valid = True
    await poll(0)
    assert injected and not api["commands"], (injected, api)


async def givenergy_auth_race():
    """The OAuth refresh can yield between the last control check and HTTP POST."""
    storage = await stored_cloud_pause(True)
    ge, api, poll = cloud_route(storage, False, True)
    ge.async_get_inverter_data = GECloudDirect.async_get_inverter_data.__get__(ge)
    ge.auth_method = "oauth"
    ge.access_token = "synthetic"
    posted = []
    session = AsyncMock()
    session.__aenter__.return_value = session
    ge.http_session = lambda **kwargs: session

    def post(*args, **kwargs):
        """Record an attempted HTTP write without accessing a network."""
        posted.append(True)
        response = AsyncMock()
        response.__aenter__.return_value.status = 200
        response.__aenter__.return_value.headers = {}
        response.__aenter__.return_value.json.return_value = {"data": {"success": True}}
        return response

    async def refresh():
        """A competing controller appears during authentication."""
        ge.config_args.update(GW_ARGS)
        ge.base.args_from_apps_yaml.update(GW_ARGS)
        return True

    session.post = post
    ge.check_and_refresh_oauth_token = AsyncMock(side_effect=refresh)
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock):
        await poll(10, True)
    assert ge.check_and_refresh_oauth_token.await_count and not posted and ge.charger_control_state == {UUID: False}, posted


def cloud_http(ge, reply, refresh=None, *, oauth=True):
    """Use the production request and OAuth paths. Only the network and token provider are simulated."""
    ge.async_get_inverter_data = GECloudDirect.async_get_inverter_data.__get__(ge)
    ge.auth_method = "oauth" if oauth else "api"
    ge.access_token = "first"
    ge.token_expires_at = time.time() + 86400
    calls = []
    session = ge_test.create_aiohttp_mock_session()
    ge.http_session = lambda **kwargs: session

    def request(url, headers, **kwargs):
        """Count actual transport submissions, including a recursive 401 retry."""
        calls.append((url.split("/ev-charger/")[-1], headers["Authorization"]))
        result = reply(len(calls), url)
        if result == "timeout":
            raise asyncio.TimeoutError()
        status, data = result if isinstance(result, tuple) else (result, {"success": True} if result == 200 else {})
        response = ge_test.create_aiohttp_mock_response(status, {"data": data})
        response.headers = {"Retry-After": "600"} if status == 429 else {}
        return response

    async def provider(*args, **kwargs):
        """Change permission while the component is waiting for its new token."""
        if refresh and await refresh() is False:
            return {"success": False, "error": "denied"}
        return {"success": True, "access_token": "second", "expires_at": time.time() + 86400}

    session.post.side_effect = session.get.side_effect = request
    ge.base.oauth_refresh_provider = AsyncMock(side_effect=provider)
    return calls


async def cloud_unauthorised(phase, change, explicit=True):
    """Exercise real control decisions and HTTP 401 recursion including runtime switch persistence."""
    release = phase == "release"
    storage = await stored_cloud_pause(explicit) if release else wallbox._Storage()
    ge, api, poll = cloud_route(storage, not release, explicit)
    if phase == "start":
        api["status"] = "Preparing"
        ge.entity_attributes["binary_sensor.predbat_car_charging_slot"]["planned"] = [WINDOW]

    async def refresh():
        """Inject one transition at the refresh provider boundary."""
        if change == "gateway":
            ge.config_args.update(GW_ARGS)
            ge.base.args_from_apps_yaml.update(GW_ARGS)
        elif change == "forget":
            await ge.charger_control_forget(UUID)
        elif change == "owner":
            ge.charger_control_held_cars[UUID] = 1
        elif change == "supplier":
            ge.config_args["octopus_intelligent_slot"] = ["binary_sensor.supplier"]
            ge.entity_attributes["binary_sensor.supplier"] = {"is_charger": True}
        elif change == "read only":
            ge._read_only = True
        elif change == "shutdown":
            ge.api_stop = True
        elif change == "switch off":
            await ge.switch_event("switch.predbat_gecloud_evc_control", "turn_off")
        elif change == "failure":
            return False

    calls = cloud_http(ge, lambda n, url: 401 if n == 1 or change in ("second", "key", "failure") else 200, refresh, oauth=change != "key")
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock):
        if release:
            await poll(10, True)
        elif explicit:
            ge.base.plan_valid = False
            await poll(-5, True)
            ge.base.plan_valid = True
            await poll(0)
        else:
            await poll(0, True)
    accepted = change == "allowed" or (release and change == "switch off")
    retry = accepted or change == "second" or (release and not explicit and change == "read only")
    expected = ["Bearer key"] if change == "key" else ["Bearer first"] + (["Bearer second"] if retry else [])
    if phase == "stop" and change == "switch off":
        await poll(5)
    command = EVC_COMMAND_STOP if phase == "stop" else EVC_COMMAND_START
    assert calls == [(UUID + "/commands/" + command, auth) for auth in expected], (phase, change, calls)
    assert ge.base.oauth_refresh_provider.await_count == int(change != "key")
    state = storage.data.get(("gecloud", "evc_control_state"), {})
    if change == "switch off":
        assert state["evc_control_enabled"] is False
    if release:
        retained = change != "forget" and not accepted and not (not explicit and change == "read only")
        assert state["held"] == ({UUID: False} if retained else {}), state
    elif accepted:
        assert state["held"] == {UUID: phase == "start"}
    elif change != "owner":
        assert not state.get("held") and not state.get("pending_stops"), state


async def cloud_non_ev_auth(post):
    """The optional EV guard must not alter ordinary API requests."""
    ge, _, _ = cloud_route(wallbox._Storage(), False, True)
    calls = cloud_http(ge, lambda n, url: 401 if n == 1 else 200)
    result = await ge.async_get_inverter_data("inverter/test", post=post, datain={"test": 1} if post else None)
    assert result == {"success": True} and ge.base.oauth_refresh_provider.await_count == 1
    assert [auth for _, auth in calls] == ["Bearer first", "Bearer second"]


async def cloud_release_backoff(explicit, failure):
    """A refused or uncertain hand-back keeps ownership without a burst, then recovers."""
    storage = await stored_cloud_pause(explicit)
    ge, _, poll = cloud_route(storage, False, explicit)
    calls = cloud_http(ge, lambda n, url: failure if n <= 2 else 200)
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock) as sleep:
        for minute, expected in ((10, 1), (15, 2), (20, 2), (25, 3), (30, 3)):
            await poll(minute, minute == 10)
            assert len(calls) == expected, (minute, calls)
            assert storage.data[("gecloud", "evc_control_state")]["held"] == ({UUID: False} if expected < 3 else {})
        assert not sleep.await_count
    assert all(path == UUID + "/commands/start-charge" for path, _ in calls)


async def cloud_planned_start_in_backoff():
    """Hand-back cooldown must not throttle a fresh plan for the same charger."""
    ge, api, poll = cloud_route(await stored_cloud_pause(True), True, True)
    await ge.charger_control_load_enabled()
    switch = "switch.predbat_gecloud_evc_control"
    await ge.switch_event(switch, "turn_off")
    calls = cloud_http(ge, lambda n, url: 422 if n <= 2 else 200)
    await poll(10, True)
    await poll(15)
    assert len(calls) == 2 and ge.charger_control_state == {UUID: False}
    assert ge.evc_release_retry[UUID][0] == BASE_TIME + dt.timedelta(minutes=25)
    await ge.switch_event(switch, "turn_on")
    api["status"] = "Preparing"
    ge.entity_attributes["binary_sensor.predbat_car_charging_slot"]["planned"] = [{"start": "12-12 02:15:00", "end": "12-12 02:24:00"}]
    ge.base.plan_last_updated = BASE_TIME + dt.timedelta(minutes=19)
    await poll(20)
    assert [path for path, _ in calls] == [UUID + "/commands/start-charge"] * 3, calls
    assert ge.charger_control_state == {UUID: True} and UUID not in ge.evc_release_retry
    api["status"] = "Charging"
    await poll(25)
    assert len(calls) == 4 and calls[-1][0] == UUID + "/commands/stop-charge", calls
    assert ge.charger_control_state == {UUID: False}


async def cloud_accepted_release_clears_backoff():
    """Keep an uncertain release until a retry succeeds, then stop retrying."""
    ge, _, poll = cloud_route(await stored_cloud_pause(True), False, True)
    calls = cloud_http(ge, lambda n, url: "timeout" if n == 1 else 200)
    await poll(10, True)
    assert ge.charger_control_state == {UUID: False} and UUID in ge.evc_release_retry
    await poll(15)
    assert not ge.charger_control_state and UUID not in ge.evc_release_retry
    assert [path for path, _ in calls] == [UUID + "/commands/start-charge"] * 2
    await poll(20)
    assert len(calls) == 2


async def cloud_independent_release_cooldown():
    """Ending one real stop must not erase a second unit's longer wait or bypass a server hold."""
    storage = wallbox._Storage()
    ge, api, poll = cloud_route(storage, True, True)
    peer = "second"
    api["evc"].append({"uuid": peer})
    ge.car_mapping.value = ge.base.args_from_apps_yaml["ge_cloud_evc_car_index"] = {"CLOUD-" + UUID: 0, "CLOUD-" + peer: 1}
    ge.entity_attributes["binary_sensor.predbat_car_charging_slot_1"] = {"planned": []}
    await poll(0, True)
    ge.base.plan_last_updated = BASE_TIME + dt.timedelta(minutes=5)
    await poll(5)
    assert sorted(api["commands"]) == sorted([(UUID, EVC_COMMAND_STOP), (peer, EVC_COMMAND_STOP)])
    await ge.switch_event("switch.predbat_gecloud_evc_control", "turn_off")
    api["status"] = "SuspendedEVSE"
    calls = cloud_http(ge, lambda n, url: 422 if n <= 2 or (n <= 4 and peer in url) else 429 if n == 5 else 200)
    await poll(10)
    assert set(ge.evc_release_retry) == {UUID, peer}
    await poll(15)
    held = storage.data["gecloud", "evc_control_state"]
    assert held["held"] == {peer: False} and ge.charger_control_state == {peer: False}
    await poll(20)
    first, second = [key + "/commands/start-charge" for key in (UUID, peer)]
    assert sorted(path for path, _ in calls) == sorted([first, second] * 2), [path for path, _ in calls]
    assert ge.evc_release_retry == {peer: (BASE_TIME + dt.timedelta(minutes=25), 10)}, ge.evc_release_retry
    await poll(25)
    assert len(calls) == 5 and calls[-1][0] == second and ge.rate_limit_active()
    await poll(30)
    assert len(calls) == 5 and ge.charger_control_state == {peer: False}
    await poll(35)
    assert len(calls) == 6 and calls[-1][0] == second
    assert not ge.evc_release_retry and not ge.charger_control_state and not storage.data["gecloud", "evc_control_state"]["held"]


async def cloud_peer_stop():
    """An unassigned UUID owing hand-back must not sleep before its peer's normal stop."""
    storage = await stored_cloud_pause(True)
    ge, api, poll = cloud_route(storage, True, True)
    api["evc"].append({"uuid": "second"})
    ge.car_mapping.value = ge.base.args_from_apps_yaml["ge_cloud_evc_car_index"] = {"CLOUD-second": 1}
    ge.entity_attributes["binary_sensor.predbat_car_charging_slot_1"] = {"planned": []}
    calls = cloud_http(ge, lambda n, url: 422 if UUID in url else 200)
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock) as sleep:
        await poll(10, True)
        ge.base.plan_last_updated = BASE_TIME + dt.timedelta(minutes=15)
        await poll(15)
    assert [path for path, _ in calls] == [UUID + "/commands/start-charge"] * 2 + ["second/commands/stop-charge"], (calls, ge.log_messages[-5:])
    assert not sleep.await_count and ge.charger_control_state == {UUID: False, "second": False}


CLOUD_REFUSALS = {"empty": 422, "negative": (200, {"success": False}), "terminal": (200, {"success": False, "value": -7}), "timeout": "timeout"}


async def cloud_rate_limited_release():
    """A server hold supersedes the EV poll clock and does not drop ownership."""
    ge, _, poll = cloud_route(await stored_cloud_pause(True), False, True)
    calls = cloud_http(ge, lambda n, url: 429 if n == 1 else 200)
    await poll(10, True)
    await poll(15)
    assert len(calls) == 1 and ge.rate_limit_active() and ge.charger_control_state == {UUID: False}
    await poll(20)
    assert len(calls) == 2 and not ge.charger_control_state


async def cloud_runtime_release(explicit):
    """Disabling control with the live switch persists and hands back a prior confirmed stop once."""
    storage = await stored_cloud_pause(explicit)
    ge, _, poll = cloud_route(storage, True, explicit)
    await ge.charger_control_load_enabled()
    await ge.switch_event("switch.predbat_gecloud_evc_control", "turn_off")
    calls = cloud_http(ge, lambda n, url: 401 if n == 1 else 200)
    await poll(10, True)
    assert [path for path, _ in calls] == [UUID + "/commands/start-charge"] * 2
    record = storage.data[("gecloud", "evc_control_state")]
    assert not record["evc_control_enabled"] and not record["held"]
    restarted, api, again = cloud_route(storage, True, explicit)
    await again(15, True)
    assert not restarted.charger_control_enabled and not api["commands"]


async def cloud_missing_uuid(explicit, replacement):
    """A returned serial is insufficient authority to resume a different Cloud UUID."""
    storage = await stored_cloud_pause(explicit)
    ge, api, poll = cloud_route(storage, False, explicit, True)
    await poll(10, True)
    api["evc"] = [{"uuid": "other"}] if replacement else []
    await poll(360)
    assert ge.evc_device_list == (["other"] if replacement else []) and not api["commands"]
    _, run = gateway_route(storage, None, explicit)
    assert not await run()
    ge, api, poll = cloud_route(storage, False, explicit)
    api["evc"] = [{"uuid": "other"}] if replacement else []
    read = ge.async_get_evc_device

    async def same_serial(uuid, previous):
        """Return a replacement with the old display serial."""
        result = await read(uuid, previous)
        result["serial_number"] = "CLOUD-" + UUID
        return result

    ge.async_get_evc_device = same_serial
    await poll(365, True)
    await poll(720)
    assert not api["commands"] and ge.charger_control_state == {UUID: False}
    assert storage.data[("gecloud", "evc_control_state")]["held"] == {UUID: False}
    _, run = gateway_route(storage, ge, explicit)
    assert not await run()
    api["evc"] = [{"uuid": UUID}]
    await poll(1080)
    assert api["commands"] == [(UUID, EVC_COMMAND_START)] and not ge.charger_control_state
    assert not storage.data[("gecloud", "evc_control_state")]["held"]
    assert await run() == ["SetChargingProfile", "RemoteStartTransaction"]


async def gateway_guard_only(field, live):
    """Isolate one reservation at a time and observe MQTT writes through normal polling."""
    storage = wallbox._Storage()
    ge = None
    if live:
        ge, _, poll = cloud_route(storage, False, True)
        await poll(10, True)
        if field == "active":
            ge.evc_control = True
            ge.evc_control_enable()
        elif field == "pending_stops":
            ge.charger_control_pending_stops.add(UUID)
        else:
            ge.charger_control_force_holds[UUID] = {"car": 0}
    else:
        storage.data[("gecloud", "evc_control_state")] = [UUID] if field == "malformed" else {"held": {}, field: [UUID] if field == "pending_stops" else {UUID: {"car": 0}}}
    gw, run = gateway_route(storage, ge)
    assert not await run() and not gw._ev_attempts["start"]


async def cloud_removed_running():
    """Removing a running charger drops its obsolete car association too."""
    ge, api, poll = cloud_route(wallbox._Storage(), True, True)
    ge.entity_attributes["binary_sensor.predbat_car_charging_slot"]["planned"] = [WINDOW]
    api["status"] = "Preparing"
    await poll(-5, True)
    await poll(0)
    assert ge.charger_control_state == {UUID: True} and ge.charger_control_held_cars == {UUID: 0}
    api["evc"] = [{"uuid": "other"}]
    await poll(360)
    assert UUID not in ge.charger_control_state and UUID not in ge.charger_control_held_cars


async def cloud_release_cancelled(explicit):
    """A runtime hand-back must not start outside the plan if the user takes control back during refresh."""
    storage = await stored_cloud_pause(explicit)
    ge, _, poll = cloud_route(storage, True, explicit)
    await ge.charger_control_load_enabled()
    await ge.switch_event("switch.predbat_gecloud_evc_control", "turn_off")

    async def enable():
        """Re-enable ordinary control, with no eligible window."""
        await ge.switch_event("switch.predbat_gecloud_evc_control", "turn_on")

    calls = cloud_http(ge, lambda n, url: 401 if n == 1 else 200, enable)
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock):
        await poll(10, True)
    assert len(calls) == 1 and ge.charger_control_state == {UUID: False}, calls
    assert storage.data[("gecloud", "evc_control_state")]["evc_control_enabled"] is True


async def cloud_persistent_refusal():
    """A device that keeps refusing does not consume the account's request budget or lose its stop."""
    storage = await stored_cloud_pause(True)
    ge, _, poll = cloud_route(storage, False, True)
    calls = cloud_http(ge, lambda n, url: 422)
    attempts = []
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock) as sleep:
        for minute in range(10, 206, 5):
            before = len(calls)
            await poll(minute, minute == 10)
            attempts.extend([minute] * (len(calls) - before))
    assert attempts == [10, 15, 25, 45, 85, 145, 205] and not sleep.await_count, attempts
    assert ge.charger_control_state == {UUID: False}
    assert sum("Stop retained" in m for m in ge.log_messages) == len(attempts)
    fresh, api, again = cloud_route(storage, False, True)
    await again(210, True)
    assert api["commands"] == [(UUID, EVC_COMMAND_START)] and not fresh.charger_control_state


async def cloud_new_stop_after_supplier(explicit):
    """A supplier handover ends the old release backoff even if the next stop loses its reply."""
    ge, api, poll = cloud_route(await stored_cloud_pause(explicit), True, explicit)
    await ge.charger_control_load_enabled()
    switch = "switch.predbat_gecloud_evc_control"
    await ge.switch_event(switch, "turn_off")
    calls = cloud_http(ge, lambda n, url: 422 if n <= 5 else ("timeout" if "stop-charge" in url else 200))
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock):
        for minute in (10, 15, 25, 45, 85):
            await poll(minute, minute == 10)
        assert ge.evc_release_retry[UUID][0] == BASE_TIME + dt.timedelta(minutes=145)
        await ge.switch_event(switch, "turn_on")
        ge.config_args["octopus_intelligent_slot"] = ["binary_sensor.supplier"]
        ge.entity_attributes["binary_sensor.supplier"] = {"is_charger": True, "planned": [], "completed": []}
        await poll(90)
        assert not ge.charger_control_state and len(calls) == 5
        ge.config_args["octopus_intelligent_slot"] = []
        api["status"] = "Charging"
        for minute in (95, 100, 105):
            if minute == 105:
                api["status"] = "SuspendedEVSE"
            ge.base.plan_last_updated = BASE_TIME + dt.timedelta(minutes=minute - 1)
            await poll(minute)
        assert ge.charger_control_state == {UUID: False} and not ge.charger_control_pending_stops
        assert calls[5:] and all(path == UUID + "/commands/stop-charge" for path, _ in calls[5:])
        await ge.switch_event(switch, "turn_off")
        offset = len(calls)
        await poll(110)
        assert [path for path, _ in calls[offset:]] == [UUID + "/commands/start-charge"], calls[offset:]
        assert not ge.charger_control_state


async def cloud_prior_stop():
    """A cancelled positional retry cannot erase an earlier confirmed stop after restart."""
    storage = await stored_cloud_pause(False)
    ge, _, poll = cloud_route(storage, True, False)

    async def disable():
        """Turn off control during the attempt to confirm the original stop."""
        await ge.switch_event("switch.predbat_gecloud_evc_control", "turn_off")

    calls = cloud_http(ge, lambda n, url: 401 if n == 1 else 200, disable)
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock):
        await poll(10, True)
        assert ge.charger_control_state == {UUID: False} and len(calls) == 1
        await poll(15)
    assert [path for path, _ in calls] == [UUID + "/commands/stop-charge", UUID + "/commands/start-charge"]
    assert not ge.charger_control_state


async def cloud_timeout_then_denied(explicit):
    """A refused retry cannot prove an earlier stop with a lost reply was unsent."""
    storage = wallbox._Storage()
    ge, _, poll = cloud_route(storage, True, explicit)
    calls = cloud_http(ge, lambda n, url: (200, {"success": False, "value": -1}) if n == 1 else 401, oauth=False)
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock):
        if explicit:
            ge.base.plan_valid = False
            await poll(-5, True)
            assert not calls
            ge.base.plan_valid = True
        await poll(0, not explicit)
    assert len(calls) == 2 and all(path == UUID + "/commands/stop-charge" for path, _ in calls)
    record = storage.data[("gecloud", "evc_control_state")]
    assert record["held"] == {UUID: False} and bool(record.get("pending_stops")) == explicit
    _, run = gateway_route(storage)
    assert not await run()


async def cloud_previous_start():
    """Withdrawing an unsent positional stop restores the previous running state without an automatic release."""
    storage = wallbox._Storage()
    ge, api, poll = cloud_route(storage, True, False)
    ge.entity_attributes["binary_sensor.predbat_car_charging_slot"]["planned"] = [WINDOW]
    await poll(0, True)
    assert ge.charger_control_state == {UUID: True}
    calls = cloud_http(ge, lambda n, url: 401, oauth=False)
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock):
        await poll(5)
    assert ge.charger_control_state == {UUID: True} and UUID not in ge.charger_control_unconfirmed
    await ge.switch_event("switch.predbat_gecloud_evc_control", "turn_off")
    await poll(10)
    assert len(calls) == 1 and not ge.charger_control_state and not api["commands"]


async def givenergy_load_retry():
    """An unread Cloud ledger blocks Gateway, then the next normal EV poll can clear it."""
    storage = wallbox._Storage()
    ge, _, poll = cloud_route(storage, False, True, True)
    read = storage.load

    async def fail_load(module, key):
        """Fail the first ownership read without affecting the inverter cache."""
        if key == "evc_control_state":
            raise OSError("offline")
        return await read(module, key)

    storage.load = fail_load
    await poll(0, True)
    _, run = gateway_route(storage, ge)
    assert not ge.charger_control_loaded and not await run()
    storage.load = read
    await poll(5)
    assert ge.charger_control_loaded and await run() == ["SetChargingProfile", "RemoteStartTransaction"]


async def givenergy_failed_save():
    """An accepted hand-back does not clear the durable reservation until it is saved."""
    storage = await stored_cloud_pause(True)
    ge, api, poll = cloud_route(storage, False, True)
    save = storage.save

    async def fail_release(module, key, document, **kwargs):
        """Fail only the release ledger update."""
        if key == "evc_control_state" and document.get("held") == {}:
            return False
        return await save(module, key, document, **kwargs)

    storage.save = fail_release
    await poll(10, True)
    assert api["commands"] == [(UUID, EVC_COMMAND_START)] and ge.charger_control_save_pending
    _, run = gateway_route(storage, ge)
    assert not await run()
    storage.save = save
    await poll(15)
    assert not ge.charger_control_save_pending and api["commands"] == [(UUID, EVC_COMMAND_START)]
    assert await run() == ["SetChargingProfile", "RemoteStartTransaction"]


async def givenergy_delayed():
    """A timed-out stop cannot justify release before observation or while read-only."""
    storage = wallbox._Storage()
    ge, api, poll = cloud_route(storage, True, True)
    ge.async_get_inverter_data = AsyncMock(return_value=None)
    ge.base.plan_valid = False
    await poll(-5, True)
    ge.base.plan_valid = True
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock):
        await poll(0)
    assert ge.async_get_inverter_data.await_count and ge.charger_control_pending_stops == {UUID}
    ge, api, poll = cloud_route(storage, False, True, True)
    api["status"] = "Charging"
    await poll(10, True)
    _, run = gateway_route(storage, ge)
    assert not await run()
    ge.base.args_from_apps_yaml["gateway_evc_control"] = False
    await poll(15)
    assert not api["commands"] and ge.charger_control_pending_stops == {UUID}
    api["status"] = "SuspendedEVSE"
    ge._read_only = True
    await poll(45)
    assert not api["commands"] and ge.charger_control_state == {UUID: False}
    ge._read_only = False
    await poll(50)
    assert api["commands"] == [(UUID, EVC_COMMAND_START)] and not ge.charger_control_state


async def givenergy_separate():
    """Two separately addressed Cloud devices can still follow opposing independent plans."""
    ge, api, poll = cloud_route(wallbox._Storage(), True, True)
    api["evc"].append({"uuid": "second"})
    ge.car_mapping.value = ge.base.args_from_apps_yaml["ge_cloud_evc_car_index"] = {"CLOUD-" + UUID: 0, "CLOUD-second": 1}
    ge.entity_attributes["binary_sensor.predbat_car_charging_slot_1"] = {"planned": [WINDOW]}
    read = ge.async_get_evc_device

    async def status(uuid, previous):
        """Only the first charger is already charging."""
        data = await read(uuid, previous)
        if uuid == "second":
            data["status"] = "Preparing"
        return data

    ge.async_get_evc_device = status
    ge.base.plan_valid = False
    await poll(-5, True)
    assert not api["commands"]
    ge.base.plan_valid = True
    await poll(0)
    assert sorted(api["commands"]) == sorted([(UUID, EVC_COMMAND_STOP), ("second", EVC_COMMAND_START)]), (api, ge.log_messages)


async def gateway_between_writes(change):
    """Gateway between writes."""
    fixture, gw = make_gateway()
    fixture._in_window(gw)
    from utils import in_car_plan_window

    clock = dt.datetime.now(gw.local_tz)
    gw._should_ev_charge_now = lambda: in_car_plan_window(gw._ev_windows, clock)
    old_publish = gw._publish_raw

    async def first_write(topic, payload):
        """Change the live decision after the charging profile has been published."""
        nonlocal clock
        result = await old_publish(topic, payload)
        if len(gw.published) == 1:
            if change == "pause":
                fixture._set_charger(gw, status="SuspendedEVSE")
            elif change == "session":
                fixture._set_charger(gw, session_active=True, status="Charging")
            elif change == "window_end":
                clock = gw._ev_windows[0][1] + dt.timedelta(seconds=1)
        return result

    gw._publish_raw = first_write
    await gw._apply_ev_charging_state()
    return dict(change=change, actions=fixture._actions(gw))


async def hypervolt_component_restart():
    """Hypervolt component restart."""
    prev = hv._make_component([hv._charger(release_state="default", pilot_status="C")], hypervolt_car_index=1, hypervolt_control=True)
    await prev.load_control_state()
    prev.enable_control()
    prev.update_car_order(prev.transport.chargers)
    await prev.control_tick(hv.CONTROL_NOW)
    before = list(prev.base.args["car_charging_planned"])
    new_device = hv._charger(hv.OTHER_ID, release_state="default", pilot_status="C")
    fresh = hv.HypervoltAPI(prev.base, username="fake@example.invalid", password="fake", hypervolt_car_index=1)
    fresh.transport = hv._StubTransport([new_device])
    fresh.update_car_order([hv.OTHER_ID])
    fresh.listed_charger_ids = {hv.OTHER_ID}
    for minute in (1, 2, 3):
        await fresh.control_tick(hv.CONTROL_NOW + dt.timedelta(minutes=minute))
    return dict(before=before, after=list(fresh.base.args["car_charging_planned"]), assignments=[x[:2] for x in fresh.car_mapping.assignments], warning=fresh.car_mapping.error)


async def myenergi_empty_poll():
    """Only an authoritative empty poll withdraws a mapping and keeps the original hardware's ledger."""
    component = zappi._control_component(plans={2: [zappi.NIGHT_WINDOW]}, myenergi_car_index=2, enable_controls=True, zappi_control=True)
    first = zappi._zappi(12345678)
    replacement = zappi._zappi(22345678)
    original_key = first.device_id
    component.transport.fetch_devices = AsyncMock(side_effect=[[first], zappi.MyEnergiApiError("temporary"), [], [replacement], [first]])
    component.transport.set_mode = AsyncMock(return_value=True)
    await component.run(0, True)
    assert component.charger_control_plan_indices() == [2]
    component.charger_control_state[original_key] = False
    component.control_saved_modes[original_key] = "Eco+"
    assert not await component.run(component.poll_seconds, False)
    assert component.charger_control_plan_indices() == [2]
    await component.run(2 * component.poll_seconds, False)
    assert component.charger_control_plan_indices() == []
    assert component.base.args["car_charging_planned"] == [None, None, None]
    assert original_key in component.car_mapping.hand_back
    await component.run(3 * component.poll_seconds, False)
    assert component.charger_control_plan_indices() == [2]
    component.transport.set_mode.assert_not_called()
    await component.run(4 * component.poll_seconds, False)
    component.transport.set_mode.assert_awaited_once()
    target, mode = component.transport.set_mode.await_args.args
    assert (target.device_id, mode) == (original_key, "Eco+")
    assert not component.car_mapping.plan_accepted


async def ohme_two_serials(mapping):
    """Account-wide Ohme session reads cannot safely identify a device on a multi-charger account."""
    api = ohme._ohme_control_api()
    api.base.args_from_apps_yaml = {"ohme_car_index": mapping}
    api.car_mapping = ChargerCarMapping(api, "ohme_car_index", mapping)
    actual = []
    for offset, serials in enumerate((["A", "B"], ["B", "A"], [], ["B"])):
        account = dict(ohme.MOCK_DEVICE_INFO_RESPONSE)
        account["chargeDevices"] = [dict(account["chargeDevices"][0], id=serial) for serial in serials]
        api.client.set_mock_response("GET", "/v1/users/me/account", account)
        api._now_override = BASE_TIME + dt.timedelta(minutes=offset)
        await api.run(offset * 1800, offset == 0)
        actual.append([assignment[:2] for assignment in api.car_mapping.assignments])
    api.base.plan_valid = True
    api.base.plan_last_updated = BASE_TIME + dt.timedelta(minutes=4)
    api._now_override = BASE_TIME + dt.timedelta(minutes=4)
    api.states[("binary_sensor.predbat_car_charging_slot_1", "planned")] = [WINDOW]
    await api.run(3 * 1800 + 300, False)
    commands = [request for request in ohme._ohme_requests(api) if "/max-charge" in request]
    assert actual == [[], [], [], [(1, "B")]], actual
    assert commands == ["/v2/charge-devices/B/charge-sessions/active/B/max-charge?enabled=true"], commands


async def cloud_cancelled_supplier_dispatch():
    """Cloud cancelled supplier dispatch."""
    ge, state, tick = ge_setup(True)
    value = {"ABCDEF": {"car_index": 1, "supplier_controlled": True}}
    ge.car_mapping.value = value
    ge.base.args_from_apps_yaml["ge_cloud_evc_car_index"] = value
    ge.base.octopus_smart_control_off = lambda *args, **kwargs: False
    ge.config_args.update({"octopus_intelligent_charger_follows_car": True, "car_charging_cancel_for_export": True})
    slot = "binary_sensor.fake_supplier_dispatch"
    ge.config_args["octopus_intelligent_slot"] = [None, slot]
    ge.entity_attributes[slot] = {"is_charger": False, "planned_dispatches": [{"start": BASE_TIME.isoformat(), "end": (BASE_TIME + dt.timedelta(minutes=5)).isoformat()}]}
    ge.entity_attributes["binary_sensor.predbat_car_charging_slot_1"] = {"planned": [], "cancelled_for_export": [WINDOW]}
    await tick(BASE_TIME - dt.timedelta(minutes=1))
    ge.base.plan_valid = True
    ge.base.plan_last_updated = BASE_TIME
    await tick(BASE_TIME)
    return dict(actions=state["actions"], assignment=ge.charger_control_plan_indices(), force_holds=ge.charger_control_force_holds)


async def ohme_remove_mapping_and_recover():
    """Ohme remove mapping and recover."""
    api = ohme._ohme_control_api()
    api.client.serial = "A"
    if api.client.serial:
        api.charger_control_state = {"A": False, "B": True}
        api.charger_control_restore_extra({"saved_target": 90, "max_charge_started": True, "mapped_modes": {"A": [65, True], "B": [90, True]}})
        api.client.async_set_target = AsyncMock()
        api.client.async_resume_charge = AsyncMock()
        api.client.async_max_charge = AsyncMock()
        await api.charger_control_release_held("A", api.client)
        return dict(target=[call.kwargs for call in api.client.async_set_target.await_args_list], owed=api.charger_control_state)
    return {}


async def cloud_stable_map_while_planner_busy(explicit):
    """Cloud stable map while planner busy."""
    ge, state, tick = ge_setup(explicit)
    if explicit:
        await tick(BASE_TIME - dt.timedelta(minutes=1))
    ge.base.plan_valid = True
    ge.base.plan_last_updated = BASE_TIME
    await tick(BASE_TIME)
    assert state["actions"] == [EVC_COMMAND_START]
    ge.evc_device[UUID]["status"] = "Charging"
    ge.evc_status_polled_at[UUID] = BASE_TIME + dt.timedelta(minutes=4)
    snapshots = []
    for minute in (5, 10, 15):
        ge.base.prediction_started = True
        await tick(BASE_TIME + dt.timedelta(minutes=minute))
        snapshots.append(list(state["actions"]))
    ge.base.prediction_started = False
    await tick(BASE_TIME + dt.timedelta(minutes=16))
    return dict(while_planning=snapshots, after_idle=state["actions"])


async def ohme_positional_schedule_with_peer():
    """Ohme positional schedule with peer."""
    api = ohme._ohme_control_api()
    api.ohme_control = False
    api.charger_control_active = False
    api.base.args_from_apps_yaml = {"hypervolt_car_index": 1}
    initial = api.charger_slots_wanted(False)
    api.wire_car_slots()
    api.args["octopus_intelligent_slot"][1] = "binary_sensor.peer_dispatch"
    existing = api.args["octopus_intelligent_slot"]
    next_poll = api.charger_slots_wanted(False)
    api.clear_car_slots()
    return dict(initial=initial, next_poll=next_poll, before_clear=existing, after_clear=api.args["octopus_intelligent_slot"])


async def old_release_erases_active_hold():
    """Old release erases active hold."""
    component = wallbox._make_component({101: wallbox._status(), 202: wallbox._status()}, wallbox_car_index={"202": 1})
    wallbox._load_chargers(component)
    await component.charger_control_load_enabled()
    component.base.args["car_charging_cancel_for_export"] = True
    component.charger_control_can_force_hold = lambda handle: True
    component.charger_control_force_resume = AsyncMock()
    component.charger_control_force_handed_back = AsyncMock(return_value=True)
    for key, offset in [("101", -1), ("202", 20)]:
        component.charger_control_force_holds[key] = {"car": 1, "end": (BASE_TIME + dt.timedelta(minutes=offset)).isoformat(), "saved": {}, "stopped": True, "warned": False}
    await component.control_tick(BASE_TIME)
    return dict(remaining=list(component.charger_control_force_holds), planner_holds=component.base.car_force_hold_until, hand_back_count=component.charger_control_force_resume.await_count)


async def cloud_fresh_pause():
    """A fresh EVSE pause seen after a stale status refresh must remain user-owned."""
    ge, state, tick = ge_setup(True)
    await tick(BASE_TIME - dt.timedelta(minutes=1))
    ge.base.plan_valid = True
    ge.base.plan_last_updated = BASE_TIME
    ge.evc_command_at[UUID] = BASE_TIME
    ge._now_utc_exact = BASE_TIME
    ge.async_get_evc_device = AsyncMock(return_value={"serial_number": "ABCDEF", "status": "SuspendedEVSE"})
    await tick(BASE_TIME)
    await tick(BASE_TIME + dt.timedelta(minutes=5))
    assert not state["actions"] and not ge.charger_control_state


async def cloud_suspend_during_retry():
    """A Cloud command retry must not run after a plan slot closes."""
    ge, _, tick = ge_setup(True)
    await tick(BASE_TIME - dt.timedelta(minutes=1))
    ge.base.plan_valid = True
    ge.base.plan_last_updated = BASE_TIME
    ge._now_utc_exact = BASE_TIME
    ge.async_send_evc_command = GECloudDirect.async_send_evc_command.__get__(ge)

    async def refuse(*_args, **_kwargs):
        """Advance the clock after the first Cloud submission returned a refusal."""
        ge._now_utc_exact = BASE_TIME + dt.timedelta(minutes=5)
        return {"success": False}

    ge.async_get_inverter_data = AsyncMock(side_effect=refuse)
    await tick(BASE_TIME)
    ge.async_get_inverter_data.assert_awaited_once()
    assert not ge.charger_control_state


async def cloud_saved_supplier_hold():
    """Recover an old device's car identity from the durable hold when the configured ID has changed."""
    ge, state, tick = ge_setup(True)
    ge.car_mapping.value = {"NEW": 1}
    slot = "binary_sensor.fake_supplier_dispatch"
    ge.config_args["octopus_intelligent_slot"] = [None, slot]
    ge.entity_attributes[slot] = {"is_charger": True, "planned": [], "completed": []}
    ge.charger_control_held_cars[UUID] = 1
    ge.charger_control_state[UUID] = False
    await tick(BASE_TIME)
    assert not state["actions"] and not ge.charger_control_state


async def cloud_legacy_hold_without_assignment():
    """An older ownership record without a car index cannot authorise a supplier-side start."""
    ge, state, tick = ge_setup(True)
    ge.car_mapping.value = {"NEW": 1}
    slot = "binary_sensor.fake_supplier_dispatch"
    ge.config_args["octopus_intelligent_slot"] = [None, slot]
    ge.entity_attributes[slot] = {"is_charger": True, "planned": [], "completed": []}
    ge.charger_control_state[UUID] = False
    await tick(BASE_TIME)
    assert state["actions"] == [], state["actions"]
    assert ge.charger_control_state == {UUID: False}
    ge.car_mapping.value = {"ABCDEF": 1}
    await tick(BASE_TIME + dt.timedelta(minutes=1))
    assert state["actions"] == [] and not ge.charger_control_state


async def hypervolt_supplier_takeover():
    """A suspended Hypervolt remains owned until a supplier dispatch can safely accept it."""
    charger = hv._charger(release_state="released", pilot_status="C")
    api = hv._make_component([charger], hypervolt_car_index=1, hypervolt_control=True)
    await api.load_control_state()
    api.update_car_order([charger.charger_id])
    api.charger_control_held_cars[charger.charger_id] = 1
    api.released_by_predbat.add(charger.charger_id)
    api.base.args["octopus_intelligent_slot"] = [None, "binary_sensor.fake_supplier"]
    api.charger_control_dispatch_is_charger = lambda slot: True
    api.charger_control_dispatch_active = lambda car, now: now > BASE_TIME
    api.send_command = AsyncMock()
    with patch.object(hv.HypervoltAPI, "now_utc_exact", new_callable=PropertyMock) as clock:
        clock.return_value = BASE_TIME
        await api.control_tick(BASE_TIME)
        assert charger.charger_id in api.released_by_predbat
        api.send_command.assert_not_called()
        clock.return_value = BASE_TIME + dt.timedelta(minutes=1)
        await api.control_tick(clock.return_value)
        api.send_command.assert_awaited_once()
        assert charger.charger_id not in api.released_by_predbat


async def hypervolt_supplier_cancellation_during_hand_back():
    """A raw supplier dispatch cancelled for export cannot authorise a Hypervolt hand-back."""
    for force_hold in (False, True):
        charger = hv._charger(release_state="released", pilot_status="C")
        api = hv._make_component([charger], hypervolt_car_index=1, hypervolt_control=True)
        await api.load_control_state()
        api.update_car_order([charger.charger_id])
        key = charger.charger_id
        if force_hold:
            api.charger_control_force_holds[key] = {"car": 1, "end": BASE_TIME.isoformat(), "saved": {"release_state": "default"}, "stopped": True, "warned": False}
        else:
            api.charger_control_held_cars[key] = 1
            api.released_by_predbat.add(key)
        api.base.args["octopus_intelligent_slot"] = [None, "binary_sensor.fake_supplier"]
        api.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot_1", "off", {"planned": [], "cancelled_for_export": [WINDOW]})
        api.local_tz = hv.CONTROL_TZ
        api.charger_control_dispatch_is_charger = lambda slot: True
        api.charger_control_dispatch_active = lambda car, now: True
        api.send_command = AsyncMock()
        with patch.object(hv.HypervoltAPI, "now_utc_exact", new_callable=PropertyMock) as clock:
            clock.return_value = BASE_TIME
            await api.control_tick(BASE_TIME)
            api.send_command.assert_not_called()
            assert key in (api.charger_control_force_holds if force_hold else api.released_by_predbat)
            clock.return_value += dt.timedelta(minutes=5)
            await api.control_tick(clock.return_value)
            api.send_command.assert_awaited_once()


async def gateway_stop_while_planning(busy=True):
    """An unchanged Gateway binding ends its own session against the last published plan."""
    fixture, gw = make_gateway()
    now = dt.datetime.now(gw.local_tz)
    window = {"start": (now - dt.timedelta(minutes=1)).strftime("%m-%d %H:%M:%S"), "end": (now + dt.timedelta(minutes=2)).strftime("%m-%d %H:%M:%S")}
    gw.get_state_wrapper = lambda *args, **kwargs: [window]
    assert gw._refresh_ev_windows()
    await gw._apply_ev_charging_state()
    assert fixture._actions(gw) == ["SetChargingProfile", "RemoteStartTransaction"]
    fixture._set_charger(gw, session_active=True, status="Charging")
    gw.base.prediction_started = busy
    gw.base.plan_valid = busy
    gw.configure_mapped_ev_car(gw._last_ev_status)
    gw._should_ev_charge_now = lambda: False
    await gw._apply_ev_charging_state()
    assert fixture._actions(gw) == ["SetChargingProfile", "RemoteStartTransaction", "RemoteStopTransaction"]


async def shared_tick_rechecks_each_slot():
    """An awaited first hardware command cannot send the second charger a start after its slot."""
    statuses = {101: wallbox._status(status_id=178, power=0), 202: wallbox._status(status_id=178, power=0)}
    component = wallbox._make_component(statuses, wallbox_control=True, wallbox_car_index={"101": 1, "202": 2})
    component.local_tz = wallbox.CONTROL_TZ
    wallbox._load_chargers(component)
    await component.charger_control_load_enabled()
    component.enable_control()
    component.paused_by_predbat.update(("101", "202"))
    for index in (1, 2):
        component.base.set_state_wrapper(f"binary_sensor.predbat_car_charging_slot_{index}", "off", {"planned": [WINDOW]})
    await component.control_tick(BASE_TIME - dt.timedelta(minutes=1))
    component.base.plan_valid = True
    component.base.plan_last_updated = BASE_TIME

    elapsed = 0

    async def resume(hardware_id):
        """A wait for the first acknowledgement crosses the second charger's slot end."""
        nonlocal elapsed
        elapsed = 300
        component.transport.calls.append(("resume", hardware_id))

    component.transport.resume = resume
    with patch("car_charger_control.monotonic", create=True, side_effect=lambda: elapsed):
        await component.control_tick(BASE_TIME)
    assert component.transport.calls == [("resume", 101)], component.transport.calls
    assert component.paused_by_predbat == {"202"}


async def cloud_during_save(change):
    """A stale decision or failed stop ledger must not confer ownership of a later pause."""
    ge, state, tick = ge_setup(True)
    ge._mock_storage = ge_test._make_async_storage_mock()
    await tick(BASE_TIME - dt.timedelta(minutes=2))
    ge.base.plan_valid = True
    ge.base.plan_last_updated = BASE_TIME - dt.timedelta(minutes=1)
    ge.evc_device[UUID]["status"] = "Charging"

    async def save(module, key, document):
        """Invalidate exactly the decision awaiting its write-ahead save."""
        if document.get("held") == {UUID: False}:
            if change == "supplier":
                ge.config_args["octopus_intelligent_slot"] = [None, "binary_sensor.supplier"]
                ge.entity_attributes["binary_sensor.supplier"] = {"is_charger": True}
            elif change == "replacement":
                ge.evc_device[UUID]["serial_number"] = "NEW"
            elif change == "stop":
                ge.api_stop = True
            elif change == "readonly":
                ge._read_only = True
            elif change == "failure":
                return False
        return True

    ge.storage.save = AsyncMock(side_effect=save)
    await tick(ge.base.plan_last_updated)
    assert ge.storage.save.await_count and not state["actions"], state
    assert not ge.charger_control_state and not ge.charger_control_held_cars
    ge.evc_device[UUID]["status"] = "SuspendedEVSE"
    await tick(BASE_TIME)
    assert not state["actions"]


async def binding_generations():
    """A peer changing later cannot invalidate this car or authorise itself on our plan."""
    first, trace, tick = ge_setup(True)
    first.base.charger_binding_version = first.base.planned_charger_binding_version = 0
    first.config_args["car_charging_power"] = [None, "sensor.independent_ct"]
    first.base.args_from_apps_yaml["car_charging_power"] = list(first.config_args["car_charging_power"])
    await tick(BASE_TIME)
    assert first.base.charger_binding_version == 1
    first.base.plan_valid = True
    first.base.plan_last_updated = BASE_TIME + dt.timedelta(minutes=1)
    await tick(BASE_TIME)
    assert not trace["actions"]
    # Another integration binds after the first calculation has already read its inputs.
    peer = wallbox._make_component(wallbox_control=True, wallbox_car_index=3)
    peer.local_tz = wallbox.CONTROL_TZ
    wallbox._load_chargers(peer)
    await peer.charger_control_load_enabled()
    peer.enable_control()
    peer.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot_3", "off", {"planned": wallbox.PLAN_OUTSIDE})
    peer.base.charger_binding_version = first.base.charger_binding_version
    peer.base.planned_charger_binding_version = 0
    await peer.control_tick(wallbox.CONTROL_NOW)
    assert peer.base.charger_binding_version == 2
    first.base.charger_binding_version = 2
    first.base.planned_charger_binding_version = peer.base.planned_charger_binding_version = 1
    first.base.plan_last_updated = BASE_TIME - dt.timedelta(minutes=1)
    peer.base.plan_last_updated = wallbox.CONTROL_NOW + dt.timedelta(minutes=1)
    peer.base.plan_valid = True
    await tick(BASE_TIME)
    await peer.control_tick(wallbox.CONTROL_NOW)
    assert trace["actions"] == [EVC_COMMAND_START] and peer.transport.calls == []
    peer.base.planned_charger_binding_version = 2
    await peer.control_tick(wallbox.CONTROL_NOW)
    assert peer.transport.calls == [("pause", 101)]
    assert first.config_args["car_charging_power"] == [None, "sensor.independent_ct"]


async def cloud_invalid_idle():
    """An idle invalid planner can finish a session but cannot authorise a start."""
    ge, state, tick = ge_setup(True)
    await tick(BASE_TIME - dt.timedelta(minutes=1))
    ge.base.plan_valid = True
    ge.base.plan_last_updated = BASE_TIME
    await tick(BASE_TIME)
    ge.evc_device[UUID]["status"] = "Charging"
    ge.evc_status_polled_at[UUID] = BASE_TIME + dt.timedelta(minutes=4)
    ge.base.plan_valid = ge.base.prediction_started = False
    for minute in (5, 6):
        await tick(BASE_TIME + dt.timedelta(minutes=minute))
    assert state["actions"] == [EVC_COMMAND_START, EVC_COMMAND_STOP], state


async def cancelled_cloud_preparation(explicit, after, restart):
    """An interrupted ledger write cannot authorise a release, even when it reached disk."""
    storage = wallbox._Storage()
    ge, api, poll = cloud_route(storage, True, explicit)
    if explicit:
        ge.base.plan_valid = False
        await poll(-5, True)
        ge.base.plan_valid = True
    save = storage.save

    async def interrupt(module, key, document, **kwargs):
        """Cancel only the first STOP write before the mocked HTTP boundary."""
        if document.get("held") == {UUID: False}:
            if after:
                await save(module, key, document, **kwargs)
            raise asyncio.CancelledError
        return await save(module, key, document, **kwargs)

    with patch.object(storage, "save", side_effect=interrupt):
        try:
            await poll(0, not explicit)
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("STOP preparation was not intercepted")
    assert not api["commands"]
    if restart:
        ge, api, poll = cloud_route(storage, False, explicit)
    else:
        ge.charger_control_enabled = False
    api["status"] = "SuspendedEVSE"
    await poll(5, restart)
    await poll(10)
    assert not api["commands"], ("unearned release", api["commands"])
    # A genuinely new charging session enables a fresh, authorised STOP.
    ge, api, poll = cloud_route(storage, True, explicit)
    await poll(15, True)
    if not api["commands"]:
        await ge.charger_control_set_enabled(True)
        ge.base.plan_last_updated = BASE_TIME + dt.timedelta(minutes=20)
        await poll(20)
    assert api["commands"] == [(UUID, EVC_COMMAND_STOP)], api["commands"]
    api["status"] = "SuspendedEVSE"
    await ge.charger_control_set_enabled(False)
    await poll(25)
    assert api["commands"] == [(UUID, EVC_COMMAND_STOP), (UUID, EVC_COMMAND_START)], api["commands"]


async def cancelled_adapter_preparation(route, second_save=False, open_window=False):
    """A user's pause after a pre-send interruption is not an acknowledgement."""
    storage = wallbox._Storage()
    if route == "Wallbox":
        api = wallbox._make_component({101: wallbox._status(status_id=193)}, wallbox_control=True, wallbox_car_index=1)
        api.local_tz = wallbox.CONTROL_TZ
        api.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot_1", "off", {"planned": []})
        wallbox._load_chargers(api)
        api.enable_control()
        tick, now = api.control_tick, wallbox.CONTROL_NOW
    elif route == "Zappi":
        api = zappi._controlling_component({1: []}, myenergi_car_index=1)
        device = next(iter(api.devices.values()))
        device.mode = "Eco+"
        tick, now = api.mapped_zappi_tick, zappi.IN_WINDOW
    else:
        api = ohme._ohme_control_api()
        api.client.serial = "original"
        api.car_mapping = ChargerCarMapping(api, "ohme_car_index", {"original": 1})
        api.states[("binary_sensor.predbat_car_charging_slot_1", "planned")] = []
        tick, now = api.mapped_ohme_tick, api.now_utc_exact
    api.base.components = wallbox._Components(storage)
    await tick(now)
    api.base.plan_valid = True
    api.base.plan_last_updated = now + dt.timedelta(minutes=1)
    save = storage.save

    async def interrupt(module, key, document, **kwargs):
        """Interrupt either the common write or the adapter's additional save."""
        await save(module, key, document, **kwargs)
        blocked = (document.get("paused") or document.get("modes")) if second_save else document.get("pending_stops")
        if blocked:
            raise asyncio.CancelledError

    with patch.object(storage, "save", side_effect=interrupt):
        try:
            await tick(api.base.plan_last_updated)
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("STOP preparation was not intercepted")
    if open_window:
        planned = [{"start": now.strftime("%m-%d %H:%M:%S"), "end": (now + dt.timedelta(minutes=10)).strftime("%m-%d %H:%M:%S")}]
        slot = "binary_sensor.predbat_car_charging_slot_1"
        if route == "Ohme":
            api.states[(slot, "planned")] = planned
        else:
            api.base.set_state_wrapper(slot, "on", {"planned": planned})
    else:
        api.charger_control_enabled = False
    if route == "Wallbox":
        api.transport.statuses[101] = wallbox._status(status_id=178, power=0)
        wallbox._load_chargers(api)
    elif route == "Zappi":
        device.mode = "Stopped"
    else:
        api.client._charge_session = {"mode": "STOPPED", "power": {"watt": 0}}
    await tick(api.base.plan_last_updated)
    if open_window:
        assert api.charger_control_enabled and api.charger_control_should_charge(1, api.base.plan_last_updated)
        assert api.charger_control_preparing_stops
    if route == "Wallbox":
        assert not api.transport.calls, api.transport.calls
    elif route == "Zappi":
        assert not api.transport.set_mode.await_count, api.transport.set_mode.await_args_list
    else:
        requests = ohme._ohme_requests(api)
        assert not requests, requests


async def export_preparation(route, issued):
    """A saved pre-pause snapshot alone never authorises resuming a user's pause."""
    if route == "Wallbox":
        api = wallbox._make_component({101: wallbox._status(status_id=193, mode="wallbox")}, wallbox_control=False)
        api.local_tz = wallbox.CONTROL_TZ
        await api.charger_control_load_enabled()
        wallbox._load_chargers(api)
    elif route == "Zappi":
        api, device = zappi._force_zappi()
    else:
        api = ohme._ohme_control_api()
        api.client.serial = "original"
    key, handle = api.charger_control_chargers()[0]
    end = BASE_TIME + dt.timedelta(minutes=20)
    api.base.components = wallbox._Components(wallbox._Storage())
    api.charger_control_force_hold_wanted = lambda: True
    with patch.object(api, "charger_control_cancelled_windows", return_value=[(BASE_TIME, end)]):
        await api.charger_control_force_hold_one(0, key, handle, BASE_TIME, True)
        assert api.charger_control_force_holds[key]["saved"]
        if issued:
            await api.charger_control_force_hold_one(0, key, handle, BASE_TIME + dt.timedelta(minutes=1), True)
        if route == "Wallbox":
            pause = wallbox._status(status_id=182, power=0, mode="wallbox")
            assert api.transport.calls == ([("pause", 101)] if issued else []), api.transport.calls
            api.transport.statuses[101] = pause
            wallbox._load_chargers(api)
            _, handle = api.charger_control_chargers()[0]
        elif route == "Zappi":
            assert zappi._modes_set(api) == (["Stopped"] if issued else [])
            device.mode = "Stopped"
        else:
            requests = ohme._ohme_requests(api)
            assert [path.split("/")[-1] for path in requests] == (["stop"] if issued else []), requests
            api.client._charge_session = {"mode": "STOPPED", "power": {"watt": 0}}
        await api.charger_control_force_hold_one(0, key, handle, BASE_TIME + dt.timedelta(minutes=2), True)
        assert api.charger_control_force_holds[key]["stopped"]
        # Use the same restoration path as a restart before hand-back.
        holds = api.charger_control_force_holds
        api.charger_control_force_holds = {}
        api.charger_control_restore_force_holds(holds)
        await api.charger_control_force_hold_one(0, key, handle, end, False)
    if route == "Wallbox":
        assert api.transport.calls == ([("resume", 101), ("resume_schedule", 101)] if issued else []), api.transport.calls
    elif route == "Zappi":
        modes = zappi._modes_set(api)
        assert modes == (["Eco+"] if issued else []), modes
    else:
        requests = ohme._ohme_requests(api)
        assert [path.split("/")[-1] for path in requests] == (["resume"] if issued else []), requests


async def export_reply(route, fault, recovery=None):
    """Pause through the adapter, rebuild from real YAML and check both hand-back directions."""
    from tempfile import TemporaryDirectory
    from storage import StorageLocalFiles
    from wallbox import WallboxStateError
    from ohme import OhmeRefusedError
    from car_charger_control import ChargerControlUnsent

    start = BASE_TIME
    end = start + dt.timedelta(minutes=20)
    warnings = []
    wire = []

    async def build():
        """Use a new component and storage instance on every boot."""
        if route == "Wallbox":
            api = wallbox._make_component({101: wallbox._status(mode="wallbox")}, wallbox_control=False)
            api.local_tz = wallbox.CONTROL_TZ
            wallbox._load_chargers(api)
        elif route == "Zappi":
            api, _ = zappi._force_zappi()
        else:
            api = ohme._ohme_control_api()
            api.client.serial = "original"
        api.base.components = wallbox._Components(StorageLocalFiles(directory, print))
        await api.charger_control_load_enabled()
        api.log = lambda message, **kwargs: warnings.append(message) if "Automatic resume blocked" in message else None
        api.charger_control_force_hold_wanted = lambda: True
        api.charger_control_cancelled_windows = lambda car, now: [(start, end)]
        return api

    def report(paused):
        """Refresh the actual status object without treating telemetry as a receipt."""
        if route == "Wallbox":
            api.transport.statuses[101] = wallbox._status(status_id=182 if paused else 193, power=0 if paused else 7, mode="wallbox")
            wallbox._load_chargers(api)
        elif route == "Zappi":
            next(iter(api.devices.values())).mode = "Stopped" if paused else "Eco+"
        else:
            api.client.last_success_timestamp = dt.datetime.now(dt.timezone.utc)
            api.client._charge_session = {"mode": "STOPPED" if paused else "SMART_CHARGE", "power": {"watt": 0 if paused else 7000}}

    async def tick(minute):
        """Step the normal force-hold lifecycle on the current charger."""
        current, device = api.charger_control_chargers()[0]
        assert current == key
        await api.charger_control_force_hold_one(0, key, device, BASE_TIME + dt.timedelta(minutes=minute), minute < 20)

    def releases():
        """Include the Wallbox schedule command as well as the resume."""
        if route == "Wallbox":
            return list(api.transport.calls)
        if route == "Zappi":
            return zappi._modes_set(api)
        return [url.split("/")[-1] for url in ohme._ohme_requests(api)]

    def uncertain_reading(state):
        """Feed a missing, cached, unplugged or idle reading without sending a command."""
        if route == "Wallbox":
            if state == "stale":
                api.stale_ids.add("101")
            else:
                status = {"unplugged": 161, "idle": 180, "missing": 0}[state]
                api.transport.statuses[101] = wallbox._status(status_id=status, power=0, mode="wallbox")
                wallbox._load_chargers(api)
        elif route == "Zappi":
            device = next(iter(api.devices.values()))
            if state == "stale":
                api.polled_device_ids = set()
            elif state == "unplugged":
                from myenergi import ZAPPI_PLUG_STATES

                device.plug_status = ZAPPI_PLUG_STATES["A"]
            elif state == "idle":
                device.mode = "None"
            else:
                # The account still lists an offline unit during the grace period.
                api.devices = api.update_device_liveness([device], 0.0)
                device.online = False
                api.devices = api.update_device_liveness([device], 60.0)
                assert api.charger_control_chargers()[0][0] == key
        elif state == "stale":
            api.client.last_success_timestamp -= dt.timedelta(minutes=10)
        elif state == "missing":
            api.client._charge_session = {}
        else:
            api.client._charge_session = {"mode": "DISCONNECTED" if state == "unplugged" else "FINISHED_CHARGE"}

    async def check_recovery():
        """Follow a lost reply through the last active poll, expiry and later control."""
        nonlocal api, start, end

        async def durable():
            """Read the last successfully stored document independently of live state."""
            return (await api.storage.load(module, name)).get("force_holds", {}).get(key)

        if recovery == "lost observation":
            with patch.object(api.storage, "save", return_value=False):
                await tick(15)
            assert api.charger_control_save_pending and not (await durable()).get("pause_seen")
            assert not releases()
            api = await build()
            report(False)
            await tick(20)
            record = await durable()
            assert record and record["pause_uncertain"] and not releases()
            # With no durable observation, allow a supervised pause and resume to be observed after expiry.
            report(True)
            await tick(21)
            assert (await durable()).get("pause_seen") and not releases()
            report(False)
            await tick(22)
            assert not await durable() and not releases()
            return
        if recovery in ("unplugged", "idle", "missing", "stale", "idle then pause"):
            uncertain_reading("idle" if recovery == "idle then pause" else recovery)
            await api.charger_control_force_hold_tick(BASE_TIME + dt.timedelta(minutes=16))
            assert not releases() and not (await durable()).get("pause_seen")
            api = await build()
            if recovery != "idle then pause":
                report(False)
                await tick(20)
                await tick(90)
                record = await durable()
                assert record and record["pause_uncertain"] and not releases()
                return
            report(True)
        if recovery == "mapped":
            setting, poll = {"Zappi": ("myenergi_car_index", "mapped_zappi_tick"), "Wallbox": ("wallbox_car_index", "control_tick"), "Ohme": ("ohme_car_index", "mapped_ohme_tick")}[route]
            api.car_mapping = ChargerCarMapping(api, setting, 0)
            await getattr(api, poll)(BASE_TIME + dt.timedelta(minutes=18))
            assert not api.car_mapping.fresh()
        else:
            await tick(18)
        assert not releases()
        if recovery in ("retry", "refused retry"):
            report(False)
            with patch.object(target, method, side_effect=pause):
                try:
                    await tick(19)
                except TimeoutError:
                    assert recovery == "retry"
                except OhmeRefusedError:
                    assert recovery == "refused retry"
                else:
                    assert recovery == "refused retry" and route != "Ohme"
            assert len(wire) == 2
            assert bool((await durable()).get("pause_seen")) == (recovery == "refused retry")
            releases()
            report(False)
            await tick(20)
            assert not releases()
            if recovery == "retry":
                record = await durable()
                assert record and record["pause_uncertain"]
            else:
                assert not await durable()
            return
        if recovery in ("restart", "mapped"):
            api = await build()
        if recovery == "late":
            await tick(20)
            await tick(21)
            assert len(warnings) == 1 and not releases() and (await durable())["pause_seen"]
        report(False)
        if recovery == "storage missing":
            with patch.object(api.base.components, "get_component", return_value=None):
                await tick(20)
            assert key in api.charger_control_force_holds and (await durable()).get("pause_seen") and not releases()
        if recovery in ("failed", "cancelled"):
            if recovery == "cancelled":
                with patch.object(api.storage, "save", side_effect=asyncio.CancelledError):
                    try:
                        await tick(20)
                    except asyncio.CancelledError:
                        pass
                    else:
                        raise AssertionError("cleanup swallowed cancellation")
            else:
                with patch.object(api.storage, "save", return_value=False):
                    await tick(20)
            assert key in api.charger_control_force_holds and api.charger_control_save_pending
            assert (await durable()).get("pause_seen") and not releases()
            api = await build()
            report(False)
        if recovery in ("stale exit", "idle exit"):
            uncertain_reading(recovery.split()[0])
            await tick(20)
            assert (await durable()).get("pause_seen") and not releases()
            api = await build()
            report(False)
        await tick(22 if recovery in ("late", "failed", "cancelled", "storage missing", "stale exit", "idle exit") else 20)
        assert not releases(), "recovery must not send a resume"
        assert key not in api.charger_control_force_holds and not await durable(), recovery
        if recovery != "early":
            return
        assert not warnings
        api = await build()
        report(False)
        await tick(90)
        assert key not in api.charger_control_force_holds and not releases()
        # Exercise a real window decision and the adapter's normal submission path.
        now = BASE_TIME + dt.timedelta(minutes=91)
        api.charger_control_windows[0] = [(now, now + dt.timedelta(minutes=5))]
        await api.charger_control_drive_one(0, key, api.charger_control_chargers()[0][1], now)
        assert api.charger_control_state[key] is True
        issued = releases()
        assert issued == {"Zappi": ["Fast"], "Ohme": ["max-charge?enabled=true"], "Wallbox": []}[route], issued
        # A later cancellation must be able to prepare and send a new pause.
        start = now + dt.timedelta(minutes=6)
        end = start + dt.timedelta(minutes=20)
        for minute in (6, 7):
            await api.charger_control_force_hold_tick(now + dt.timedelta(minutes=minute))
        assert releases() == {"Zappi": ["Stopped"], "Ohme": ["stop"], "Wallbox": [("pause", 101)]}[route]
        assert not (await durable()).get("pause_uncertain")

    with TemporaryDirectory() as directory:
        api = await build()
        key, handle = api.charger_control_chargers()[0]
        await tick(0)
        store = api.storage
        save = store.save
        module, name, _ = api.charger_control_storage
        first = await store.load(module, name)
        assert first["force_holds"][key]["pause_prepared"]
        target, method = (api.transport, "pause") if route == "Wallbox" else (api.transport, "set_mode") if route == "Zappi" else (api.client, "async_pause_charge")
        original = getattr(target, method)

        async def pause(*args):
            """Inspect what a restart could see at the instant the adapter sends."""
            row = (await store.load(module, name))["force_holds"][key]
            wire.append((args, row.get("pause_uncertain")))
            if fault == "refusal" or (recovery == "refused retry" and len(wire) == 2):
                if route == "Zappi":
                    return False
                if route == "Ohme":
                    raise OhmeRefusedError("refused")
                raise WallboxStateError("refused")
            answer = await original(*args)
            report(True)
            if fault in ("lost", "restart"):
                raise TimeoutError("reply lost")
            if fault == "cancel":
                raise asyncio.CancelledError
            return answer

        async def interrupt(module, name, document, **kwargs):
            """Fail or interrupt the write on either side of the transport."""
            if not wire and fault == "failed":
                return False
            if not wire and fault == "before":
                raise asyncio.CancelledError
            if wire and fault == "ack lost":
                return False
            if wire and fault == "commit":
                raise asyncio.CancelledError
            result = await save(module, name, document, **kwargs)
            if not wire and fault == "prepared":
                raise asyncio.CancelledError
            if not wire and fault == "external":
                report(True)
            if wire and fault == "committed":
                raise asyncio.CancelledError
            return result

        with patch.object(target, method, side_effect=pause), patch.object(store, "save", side_effect=interrupt):
            try:
                await tick(1)
            except asyncio.CancelledError:
                assert fault in ("before", "prepared", "cancel", "commit", "committed")
            except TimeoutError:
                assert fault in ("lost", "restart")
            except OhmeRefusedError:
                assert fault == "refusal"
            except ChargerControlUnsent:
                assert fault in ("external", "failed")
            else:
                assert fault in ("ack", "ack lost", "refusal")
        sent = fault not in ("before", "prepared", "external", "failed")
        assert len(wire) == int(sent), (fault, wire)
        if sent:
            args, durable = wire[0]
            assert durable, "missing write-ahead protection at transport"
            assert args == ((handle, "Stopped") if route == "Zappi" else (101,) if route == "Wallbox" else ())
        if fault != "lost":
            api = await build()
        report(True)
        releases()
        if recovery:
            await check_recovery()
            return
        await tick(3)
        await tick(20)
        if fault in ("ack", "committed"):
            expected = {"Wallbox": [("resume", 101), ("resume_schedule", 101)], "Ohme": ["resume"], "Zappi": ["Eco+"]}
            assert releases() == expected[route] and not warnings
            report(False)
            await tick(21)
            assert key not in api.charger_control_force_holds
            return
        assert not releases(), "the pause may belong to the user"
        if fault in ("before", "external", "failed", "refusal"):
            assert key not in api.charger_control_force_holds and not warnings
            return
        for _ in range(2):
            api = await build()
            report(True)
            await tick(22)
            assert not releases()
            assert api.charger_control_force_holds[key]["pause_uncertain"] and len(warnings) == 1
            assert not api.base.car_force_hold_until
        report(False)
        await tick(23)
        assert key not in api.charger_control_force_holds and not releases()
        assert "force_holds" not in await api.storage.load(module, name)


async def interrupted_wallbox_next_poll(status, enabled_window, fail_save):
    """Exercise control-on positional retries, including a real charging window while paused."""
    store = wallbox._Storage()
    api = wallbox._make_component({101: wallbox._status()}, wallbox_control=True)
    api.local_tz = wallbox.CONTROL_TZ
    api.base.components = wallbox._Components(store)
    api.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot", "off", {"planned": []})
    wallbox._load_chargers(api)
    api.enable_control()
    save = store.save

    async def interrupt(module, key, document):
        """Cancel the adapter's own second write, just before it can submit the pause."""
        await save(module, key, document)
        if document.get("paused"):
            raise asyncio.CancelledError

    with patch.object(store, "save", side_effect=interrupt):
        try:
            await api.control_tick(wallbox.CONTROL_NOW)
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("missed the second save")
    assert not api.transport.calls
    api.transport.statuses[101] = wallbox._status(status_id=status, power=7 if status == 193 else 0)
    wallbox._load_chargers(api)
    if enabled_window:
        api.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot", "on", {"planned": wallbox.PLAN_INSIDE})
    with patch.object(store, "save", return_value=not fail_save):
        await api.control_tick(wallbox.CONTROL_NOW)
    assert api.charger_control_enabled and api.charger_control_should_charge(0, wallbox.CONTROL_NOW) == enabled_window
    assert not api.transport.calls, api.transport.calls
    assert "101" in api.charger_control_preparing_stops
    api.transport.statuses[101] = wallbox._status(status_id=178, power=0)
    wallbox._load_chargers(api)
    api.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot", "on", {"planned": wallbox.PLAN_INSIDE})
    await api.control_tick(wallbox.CONTROL_NOW)
    assert not api.transport.calls, "an idle poll cannot grant authority to resume a later user pause"


async def ohme_during_stop_save(change):
    """A newer release or an app pause arriving during persistence wins over the old request."""
    store = wallbox._Storage()
    api = ohme._ohme_control_api()
    api.client.serial = "original"
    api.base.components = wallbox._Components(store)
    api.car_mapping = ChargerCarMapping(api, "ohme_car_index", {"original": 1})
    api.states[("binary_sensor.predbat_car_charging_slot_1", "planned")] = []
    now = api.now_utc_exact
    await api.mapped_ohme_tick(now)
    api.base.plan_valid = True
    api.base.plan_last_updated = now + dt.timedelta(minutes=1)
    save = store.save
    changes = []

    async def changed(module, key, document):
        """Complete a newer transition before returning to the pending STOP."""
        await save(module, key, document)
        if document.get("pending_stops") and not changes:
            changes.append(change)
            if change == "forget":
                await api.charger_control_forget("original")
            else:
                api.client._charge_session = {"mode": "STOPPED", "power": {"watt": 0}}

    with patch.object(store, "save", side_effect=changed):
        await api.mapped_ohme_tick(api.base.plan_last_updated)
    assert changes == [change] and not ohme._ohme_requests(api)
    assert not api.charger_control_state and not api.charger_control_pending_stops
    assert not next(iter(store.data.values()))["held"]


async def independent_export_peer(recover=False):
    """A missing reply on one unit cannot take the other unit's schedule or release it early."""
    store = wallbox._Storage()
    api = wallbox._make_component({n: wallbox._status(mode="wallbox") for n in (101, 202)}, wallbox_control=False)
    api.base.components = wallbox._Components(store)
    api.local_tz = wallbox.CONTROL_TZ
    api.base.num_cars = 2
    api.base.args["car_charging_cancel_for_export"] = True
    await api.charger_control_load_enabled()
    wallbox._load_chargers(api)
    end = BASE_TIME + dt.timedelta(minutes=5)
    with patch.object(api, "charger_control_cancelled_windows", return_value=[(BASE_TIME, end)]):
        await api.charger_control_force_hold_tick(BASE_TIME)
        api.transport.errors[("pause", 101)] = TimeoutError("reply lost")
        try:
            await api.charger_control_force_hold_tick(BASE_TIME + dt.timedelta(minutes=1))
        except TimeoutError:
            pass
        assert api.transport.calls == [("pause", 101), ("pause", 202)], api.transport.calls
        api.transport.statuses = {n: wallbox._status(status_id=182, power=0, mode="wallbox") for n in (202, 101)}
        wallbox._load_chargers(api)
        if recover:
            await api.charger_control_force_hold_tick(end - dt.timedelta(minutes=1))
            assert not api.transport.calls
            api.transport.statuses[101] = wallbox._status(mode="wallbox")
            wallbox._load_chargers(api)
        await api.charger_control_force_hold_tick(end)
        assert api.transport.calls == [("resume", 202), ("resume_schedule", 202)], api.transport.calls
        if recover:
            assert "101" not in api.charger_control_force_holds and "202" in api.charger_control_force_holds
        else:
            assert api.charger_control_force_holds["101"]["pause_uncertain"]


async def late_wallbox_restore():
    """A late read of yesterday's interrupted write cannot demote a newer acknowledged pause."""
    store = wallbox._Storage()

    def boot():
        """Reconstruct a positional controller with the original physical charger."""
        instance = wallbox._make_component({101: wallbox._status()}, wallbox_control=True)
        instance.base.components = wallbox._Components(store)
        instance.local_tz = wallbox.CONTROL_TZ
        instance.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot", "off", {"planned": []})
        wallbox._load_chargers(instance)
        instance.enable_control()
        return instance

    api = boot()
    save = store.save

    async def prepare(module, key, document):
        """Leave the original preparation document behind."""
        await save(module, key, document)
        if document.get("preparing_stops"):
            raise asyncio.CancelledError

    with patch.object(store, "save", side_effect=prepare):
        try:
            await api.control_tick(wallbox.CONTROL_NOW)
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("expected interrupted preparation")
    api = boot()
    with patch.object(store, "load", side_effect=OSError("offline")), patch.object(store, "save", return_value=False):
        await api.control_tick(wallbox.CONTROL_NOW)
    assert not api.charger_control_loaded and api.transport.calls == [("pause", 101)], api.transport.calls
    api.transport.statuses[101] = wallbox._status(status_id=178, power=0)
    wallbox._load_chargers(api)
    api.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot", "on", {"planned": wallbox.PLAN_INSIDE})
    await api.control_tick(wallbox.CONTROL_NOW)
    assert api.charger_control_loaded and api.transport.calls == [("resume", 101)], api.transport.calls


async def interrupted_ohme_window():
    """An interrupted positional stop must not override Ohme smart mode with max charge."""
    store = wallbox._Storage()
    api = ohme._ohme_control_api([])
    api.client.serial = "original"
    api.base.components = wallbox._Components(store)
    now = api.now_utc_exact
    save = store.save

    async def prepare(module, key, document):
        """Stop before the first transport call."""
        await save(module, key, document)
        if document.get("preparing_stops"):
            raise asyncio.CancelledError

    with patch.object(store, "save", side_effect=prepare):
        try:
            await api.charger_control_tick(now)
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("expected interrupted preparation")
    api.states[("binary_sensor.predbat_car_charging_slot", "planned")] = [ohme._ohme_plan_window(now, now + dt.timedelta(minutes=5))]
    await api.charger_control_tick(now)
    assert api.charger_control_enabled and api.charger_control_should_charge(0, now)
    assert not ohme._ohme_requests(api), ohme._ohme_requests(api)
    assert ohme._ohme_held(api) is False


async def wallbox_uncertain_pause():
    """Recover a lost pause acknowledgement after restart, ignoring the neighbour's manual pause."""
    store = wallbox._Storage()
    now = wallbox.CONTROL_NOW

    async def restart():
        """Restore the real control ledger with the listing in reverse car order."""
        statuses = {202: wallbox._status(status_id=178, power=0), 101: wallbox._status(status_id=193)}
        api = wallbox._make_component(statuses, wallbox_control=True, wallbox_car_index={"101": 1, "202": 3})
        api.local_tz = wallbox.CONTROL_TZ
        api.base.components = wallbox._Components(store)
        api.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot_1", "off", {"planned": []})
        api.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot_3", "off", {"planned": wallbox.PLAN_INSIDE})
        wallbox._load_chargers(api)
        await api.charger_control_load_enabled()
        api.enable_control()
        await api.control_tick(now)
        return api

    api = await restart()
    api.base.plan_valid = True
    api.base.plan_last_updated = now + dt.timedelta(minutes=1)
    api.transport.errors[("pause", 101)] = wallbox.WallboxApiError("lost response")
    await api.control_tick(api.base.plan_last_updated)
    for _ in range(2):
        api = await restart()
        api.charger_control_enabled = False
        await api.control_tick(now)
        assert api.transport.calls == [] and api.paused_by_predbat == {"101"}
    api.transport.statuses[101] = wallbox._status(status_id=178, power=0)
    wallbox._load_chargers(api)
    await api.control_tick(now)
    assert api.transport.calls == [("resume", 101), ("resume_schedule", 101)]
    assert not api.charger_control_state and not api.paused_by_predbat


async def ohme_schedule_race(change):
    """A failed max-charge reset, shutdown or serial change must interrupt the hand-back."""
    api = ohme._ohme_control_api()
    api.client.serial = "A"
    api.car_mapping = ChargerCarMapping(api, "ohme_car_index", {"A": 1})
    api.mapped_modes["A"] = (70, True)
    await api.mapped_ohme_tick(api.now_utc_exact)
    api.charger_control_state["A"] = False
    api.charger_control_held_cars["A"] = 1
    api.charger_control_enabled = False

    async def reset(enabled):
        """Invalidate the target immediately after the first operation."""
        assert not enabled
        if change == "replace":
            api.client.serial = "B"
        elif change == "stop":
            api.api_stop = True
        return change != "refused"

    api.client.async_max_charge = AsyncMock(side_effect=reset)
    api.client.async_set_target = AsyncMock()
    api.client.async_resume_charge = AsyncMock()
    await api.mapped_ohme_tick(api.now_utc_exact)
    api.client.async_max_charge.assert_awaited_once_with(False)
    api.client.async_set_target.assert_not_called()
    api.client.async_resume_charge.assert_not_called()
    assert api.charger_control_state.get("A") is False


async def zappi_stop_after_fast():
    """A manual Stopped after Fast must survive disabling plan control."""
    api = zappi._controlling_component({1: [zappi.NIGHT_WINDOW]}, myenergi_car_index=1)
    device = next(iter(api.devices.values()))
    device.mode = "Eco+"
    await api.mapped_zappi_tick(zappi.IN_WINDOW)
    now = zappi.IN_WINDOW + dt.timedelta(minutes=1)
    api.base.plan_valid = True
    api.base.plan_last_updated = now
    await api.mapped_zappi_tick(now)
    assert zappi._modes_set(api) == ["Fast"]
    device.mode = "Stopped"
    api.charger_control_enabled = False
    await api.mapped_zappi_tick(now)
    assert zappi._modes_set(api) == []
    assert not api.charger_control_state


async def cloud_retry_guard():
    """A supplier claim made while Cloud backs off must block a second stop request."""
    ge, _, tick = ge_setup(True)
    await tick(BASE_TIME - dt.timedelta(minutes=2))
    ge.base.plan_valid = True
    ge.base.plan_last_updated = BASE_TIME - dt.timedelta(minutes=1)
    ge.evc_device[UUID]["status"] = "Charging"
    ge.async_send_evc_command = GECloudDirect.async_send_evc_command.__get__(ge)

    async def refuse(*args, **kwargs):
        """A negative acknowledgement is definitive for this attempt."""
        ge.config_args["octopus_intelligent_slot"] = [None, "binary_sensor.supplier"]
        ge.entity_attributes["binary_sensor.supplier"] = {"is_charger": True}
        return {"success": False}

    ge.async_get_inverter_data = AsyncMock(side_effect=refuse)
    with patch("gecloud.asyncio.sleep", new_callable=AsyncMock):
        await tick(ge.base.plan_last_updated)
    ge.async_get_inverter_data.assert_awaited_once()
    assert not ge.charger_control_state


async def wallbox_supplier_transfer():
    """A supplier takeover must retire the saved pause, including in the restart ledger."""
    api = wallbox._make_component({101: wallbox._status(status_id=193)}, wallbox_control=True, wallbox_car_index=1)
    api.local_tz = wallbox.CONTROL_TZ
    store = wallbox._Storage()
    api.base.components = wallbox._Components(store)
    api.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot_1", "off", {"planned": []})
    wallbox._load_chargers(api)
    await api.charger_control_load_enabled()
    api.enable_control()
    await api.control_tick(BASE_TIME)
    now = BASE_TIME + dt.timedelta(minutes=1)
    api.base.plan_valid = True
    api.base.plan_last_updated = now
    await api.control_tick(now)
    assert api.transport.calls == [("pause", 101)]
    api.base.args["octopus_intelligent_slot"] = [None, "binary_sensor.supplier"]
    api.base.set_state_wrapper("binary_sensor.supplier", "off", {"is_charger": True})
    api.transport.statuses[101] = wallbox._status(status_id=178, power=0)
    wallbox._load_chargers(api)
    await api.control_tick(now)
    assert not api.transport.calls and not api.charger_control_state
    assert not api.paused_by_predbat and not store.data[("wallbox", "control_state")]["paused"]


async def cloud_missing_slot():
    """A retained future window is not authority to start after its slot sensor disappears."""
    ge, state, tick = ge_setup(True)
    await tick(BASE_TIME - dt.timedelta(minutes=2))
    ge.base.plan_valid = True
    ge.base.plan_last_updated = BASE_TIME - dt.timedelta(minutes=1)
    await tick(ge.base.plan_last_updated)
    ge.entity_attributes = {}
    await tick(BASE_TIME)
    assert state["actions"] == [], state


async def wallbox_peer_hand_back(fault):
    """Acquire a pause by polling, then restart with a changed mapping and the real saved ledger."""
    store = wallbox._Storage()
    charging = wallbox._status(status_id=193)
    paused = wallbox._status(status_id=178, power=0)
    statuses = {101: charging, 202: charging, 303: charging}

    def build(mapping):
        """Boot an account against the same Storage and simulated hardware."""
        api = wallbox._make_component(statuses, wallbox_control=True, wallbox_car_index=mapping)
        api.local_tz = api.base.local_tz = wallbox.CONTROL_TZ
        api.base.components = wallbox._Components(store)
        return api

    async def poll(api, cycle, plans, error=None):
        """Supply only published plans, wall time and transport responses."""
        now = wallbox.CONTROL_NOW + dt.timedelta(seconds=cycle * api.poll_seconds)
        if cycle:
            api.base.plan_valid = not (fault == "invalid" and cycle == 60)
            api.base.plan_last_updated = now
        for car, plan in plans.items():
            api.base.set_state_wrapper(f"binary_sensor.predbat_car_charging_slot_{car}", "off", {"planned": plan})
        if error:
            api.transport.errors[("resume", 303)] = error
        offset = len(api.transport.calls)
        with patch.object(type(api), "now_utc_exact", new_callable=PropertyMock, return_value=now):
            assert await api.run(cycle * api.poll_seconds, cycle == 0)
        calls = api.transport.calls[offset:]
        assert ("get_status", 202) in calls, calls
        return [call for call in calls if call[0] not in ("get_status", "list_chargers")]

    old = build({"101": 1, "202": 3, "303": 2})
    before = {1: wallbox.PLAN_INSIDE, 3: wallbox.PLAN_INSIDE, 2: []}
    force = fault == "export replacement"
    if force:
        old.base.args["car_charging_cancel_for_export"] = True
        old.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot_2", "off", {"planned": [], "cancelled_for_export": wallbox.FORCE_WINDOW})
        del before[2]
    assert await poll(old, 0, before) == []
    if force:
        assert await poll(old, 1, before) == []  # Persist the export hold before sending the pause.
    assert await poll(old, 2 if force else 1, before) == [("pause", 303)]
    statuses[303] = paused
    mapping = {"101": 2 if fault in ("same car", "legacy owner") else 1, "202": 3}
    saved = store.data[("wallbox", "control_state")]
    if fault == "legacy owner":
        # Emulate the older storage format without changing the hardware or pause records.
        owners = saved.pop("held_cars")
        assert owners["303"] == 2
    if fault == "replacement" or force:
        # A new ID has no prior assignment of its own to block it.
        statuses[404] = charging
        mapping["404"] = 2
        if force:
            assert "303" not in saved.get("held_cars", {}) and saved["force_holds"]["303"]["car"] == 2
        else:
            assert saved["held_cars"]["303"] == 2
    api = build(mapping)
    plans = {1: wallbox.PLAN_INSIDE, 2: [], 3: []}
    retry = [("resume", 303)]
    timeout = wallbox.WallboxApiError("timeout")
    first = await poll(api, 0, plans, None if fault == "control" else timeout)
    if fault == "control":
        assert first == retry + [("resume_schedule", 303)], first
        retry = []
        timeout = None
    else:
        assert first == retry, first
        assert "303" in (api.charger_control_force_holds if force else api.paused_by_predbat)
    if fault == "replacement" or force:
        commands = await poll(api, 1, plans, timeout)
        assert commands == retry + [("pause", 202)], commands
        assert ("get_status", 404) in api.transport.calls
        statuses[202] = paused
        assert await poll(api, 2, plans, timeout) == retry
        assert await poll(api, 3, plans) == retry + [("resume_schedule", 303)]
        statuses[303] = charging
        if force:
            # A force hold also needs a fresh read confirming hand-back.
            assert await poll(api, 4, plans) == []
            assert "303" not in api.charger_control_force_holds
        assert await poll(api, 5 if force else 4, plans) == [("pause", 404)]
        return
    if fault == "legacy owner":
        # No old car index can be inferred. Keep retrying the old hardware while
        # the new, explicitly mapped chargers obey their own empty plans.
        commands = await poll(api, 1, plans, timeout)
        assert commands == retry + [("pause", 101), ("pause", 202)], commands
        assert api.paused_by_predbat == {"101", "202", "303"}
        statuses[101] = statuses[202] = paused
        plans[2] = wallbox.PLAN_INSIDE
        assert await poll(api, 2, plans, timeout) == retry + [("resume", 101)]
        statuses[101] = charging
        assert await poll(api, 3, plans) == retry + [("resume_schedule", 303)]
        assert api.paused_by_predbat == {"202"}
        return
    if fault in ("elapsed", "elapsed export"):
        start = wallbox.CONTROL_NOW
        if fault == "elapsed export":
            # Cancellation begins at minute ten, with a five-minute lead.
            api.base.args["car_charging_cancel_for_export"] = True
            window = wallbox._plan_window(start + dt.timedelta(minutes=10), start + dt.timedelta(minutes=20))
            api.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot_3", "off", {"planned": wallbox.PLAN_INSIDE, "cancelled_for_export": [window]})
            del plans[3]
        else:
            plans[3] = [wallbox._plan_window(start, start + dt.timedelta(minutes=5))]
        assert await poll(api, 1, plans, timeout) == retry
        resume = api.transport.resume
        with patch("charger_mapping.monotonic", return_value=0) as clock, patch("car_charger_control.monotonic", clock):

            async def delayed_resume(hardware_id):
                """Advance only while the retired charger is being handed back."""
                assert hardware_id == 303
                clock.return_value += 300
                return await resume(hardware_id)

            api.transport.resume = delayed_resume
            # At minute four 202 is still inside its window. At minute nine it must stop.
            commands = await poll(api, 2, plans, timeout)
            if fault == "elapsed export":
                # At minute nine the hold must already be saved, ahead of the first pause.
                assert commands == retry, commands
                assert store.data[("wallbox", "control_state")]["force_holds"]["202"]["car"] == 3
            else:
                assert commands == retry + [("pause", 202)], commands
        return
    if fault == "rate limit":
        assert await poll(api, 1, plans, wallbox.WallboxRateLimitError("limited")) == retry
        assert api.skip_cycles and "303" in api.paused_by_predbat
        return
    if fault == "read only":
        api.base.args["set_read_only"] = True
        assert await poll(api, 1, plans) == []
        assert "303" in api.paused_by_predbat
        return
    if fault == "storage":
        with patch.object(store, "save", return_value=False):
            assert await poll(api, 1, plans) == []
        assert api.charger_control_save_pending and "303" in api.paused_by_predbat
        assert await poll(api, 2, plans, timeout) == retry + [("pause", 202)]
        return
    if fault == "export":
        api.base.args["car_charging_cancel_for_export"] = True
        api.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot_3", "off", {"planned": [], "cancelled_for_export": wallbox.FORCE_WINDOW})
        del plans[3]
        assert await poll(api, 1, plans, timeout) == retry
        assert api.charger_control_force_holds["202"]["car"] == 3
        assert await poll(api, 2, plans, timeout) == retry + [("pause", 202)]
        statuses[202] = paused
        assert await poll(api, 3, plans, timeout) == retry
        assert "202" not in api.paused_by_predbat
        return
    if fault == "shutdown":

        async def stop_component(hardware_id):
            """Shutdown begins while waiting for the old charger's reply."""
            assert hardware_id == 303
            api.api_stop = True
            raise wallbox.WallboxApiError("timeout")

        api.transport.resume = stop_component
        assert await poll(api, 1, plans) == []
        assert "303" in api.paused_by_predbat
        return
    second = await poll(api, 1, plans, timeout)
    assert second == retry + [("pause", 202)], second
    statuses[202] = paused
    plans[3] = wallbox.PLAN_INSIDE
    third = await poll(api, 2, plans, timeout)
    assert third == retry + [("resume", 202)], third
    statuses[202] = charging
    if fault == "invalid":
        # The accepted window has now expired. An idle, invalid planner may stop only.
        last = await poll(api, 60, plans, timeout)
        assert last == retry + [("pause", 101), ("pause", 202)], last
        return
    if retry:
        assert api.paused_by_predbat == {"303"}
        fourth = await poll(api, 3, plans)
        assert fourth == retry + [("resume_schedule", 303)], fourth
        assert "303" not in api.charger_control_state and not api.paused_by_predbat
        assert await poll(api, 4, plans) == ([("pause", 101)] if fault == "same car" else [])


async def hypervolt_peer_hand_back():
    """A stop still awaiting its snapshot on retired hardware cannot stall an unrelated car."""
    store = hv._Storage()
    first = hv._charger(release_state="default", pilot_status="C")
    second = hv._charger(hv.OTHER_ID, release_state="default", pilot_status="C")

    async def boot(mapping):
        """Start the production run loop, including ownership load and account discovery."""
        api = hv._make_component([first, second], hypervolt_control=True, hypervolt_car_index=mapping)
        api.local_tz = api.base.local_tz = hv.CONTROL_TZ
        api.base.components = hv._Components(store)
        with patch.object(type(api), "now_utc_exact", new_callable=PropertyMock, return_value=hv.CONTROL_NOW):
            assert await api.run(0, True)
        assert hv._requests(api) == []
        api.base.plan_valid = True
        api.base.plan_last_updated = hv.CONTROL_NOW + dt.timedelta(minutes=1)
        return api

    async def poll(api, minute):
        """Read fresh schedule and socket state through Hypervolt's ordinary run."""
        now = hv.CONTROL_NOW + dt.timedelta(minutes=minute)
        with patch.object(type(api), "now_utc_exact", new_callable=PropertyMock, return_value=now):
            assert await api.run(minute * 60, False)

    old = await boot({hv.V3_ID: 1, hv.OTHER_ID: 3})
    old.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot_1", "off", {"planned": []})
    old.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot_3", "on", {"planned": hv.PLAN_INSIDE})
    await poll(old, 1)
    assert hv._requests(old) == [(hv.V3_ID, "sync.apply", {"release": True})]
    api = await boot({hv.OTHER_ID: 3})
    api.base.set_state_wrapper("binary_sensor.predbat_car_charging_slot_3", "off", {"planned": []})
    await poll(api, 1)
    assert hv._requests(api) == [(hv.OTHER_ID, "sync.apply", {"release": True})], hv._requests(api)
    assert hv.V3_ID in api.pending_stops
    hv.apply_snapshot(first, {"release_state": "released"})
    hv.apply_snapshot(second, {"release_state": "released"})
    await poll(api, 2)
    assert hv._requests(api)[1:] == [] and api.uncertain_stops == {hv.V3_ID}
    assert api.released_by_predbat == {hv.OTHER_ID, hv.V3_ID}
    await api.switch_event(hv.SWITCH, "turn_on")
    await api.process_events()
    assert hv._requests(api)[1:] == []  # The old hardware has no current binding.
    restored = await boot({hv.V3_ID: 1, hv.OTHER_ID: 3})
    await restored.switch_event(hv.SWITCH, "turn_on")
    await restored.process_events()
    assert hv._requests(restored) == [(hv.V3_ID, "sync.apply", {"release": False})]
    assert restored.released_by_predbat == {hv.OTHER_ID}


async def wallbox_peer_windows(change):
    """Cache a real future window, then lose it or publish a newer plan during a peer's resume."""
    statuses = {101: wallbox._status(), 202: wallbox._status()}
    api = wallbox._make_component(statuses, wallbox_control=True, wallbox_car_index={"101": 1, "202": 3})
    api.local_tz = api.base.local_tz = wallbox.CONTROL_TZ
    api.base.charger_binding_version = api.base.planned_charger_binding_version = 0
    slot = "binary_sensor.predbat_car_charging_slot_3"
    for car in (1, 3):
        api.base.set_state_wrapper(f"binary_sensor.predbat_car_charging_slot_{car}", "off", {"planned": [WINDOW]})

    async def poll(cycle, minutes):
        """Re-read both physical IDs before each control decision."""
        now = BASE_TIME + dt.timedelta(minutes=minutes)
        with patch.object(type(api), "now_utc_exact", new_callable=PropertyMock, return_value=now):
            assert await api.run(cycle * api.poll_seconds, cycle == 0)

    await poll(0, -4)
    api.base.plan_valid = True
    api.base.plan_last_updated = BASE_TIME - dt.timedelta(minutes=5)
    api.base.planned_charger_binding_version = api.base.charger_binding_version
    await poll(1, -2)
    assert api.paused_by_predbat == {"101", "202"}
    statuses[101] = statuses[202] = wallbox._status(status_id=178, power=0)
    if change == "missing":
        api.base.set_state_wrapper(slot, "off", {"planned": None})
    else:
        resume = api.transport.resume

        async def publish_during_resume(hardware_id):
            """Finish a replacement calculation after the first command was sent."""
            await resume(hardware_id)
            api.base.plan_last_updated = BASE_TIME
            api.base.set_state_wrapper(slot, "off", {"planned": []})

        api.transport.resume = publish_during_resume
    await poll(2, 0)
    resumes = [call for call in api.transport.calls if call[0] == "resume"]
    assert resumes == [("resume", 101)] and api.paused_by_predbat == {"202"}, resumes
    statuses[101] = wallbox._status()
    if change == "missing":
        api.base.set_state_wrapper(slot, "on", {"planned": [WINDOW]})
    await poll(3, 2)
    assert (("resume", 202) in api.transport.calls) == (change == "missing")


async def zappi_manual_pause():
    """A manual Stopped after a planned Fast must survive the next still-active slot."""
    api = zappi._controlling_component({1: [zappi.NIGHT_WINDOW]}, myenergi_car_index=1)
    device = next(iter(api.devices.values()))
    device.mode = "Eco+"
    await api.mapped_zappi_tick(zappi.IN_WINDOW)
    now = zappi.IN_WINDOW + dt.timedelta(minutes=1)
    api.base.plan_valid = True
    api.base.plan_last_updated = now
    await api.mapped_zappi_tick(now)
    assert zappi._modes_set(api) == ["Fast"]
    device.mode = "Stopped"
    await api.mapped_zappi_tick(now + dt.timedelta(minutes=1))
    assert zappi._modes_set(api) == [], "A manual stop must not trigger another Fast command"
    device.mode = "Eco+"
    await api.mapped_zappi_tick(now + dt.timedelta(minutes=2))
    assert zappi._modes_set(api) == ["Fast"]


def test_charger_mapping_safety(_predbat):
    """Run each scenario independently so one failure does not hide other findings."""

    async def run_cases():
        """Report every failing finding in one run."""
        cases = [
            *(("Window during interruption {} {}".format(route, second), cancelled_adapter_preparation(route, second, True), None, None) for route in ("Ohme", "Wallbox", "Zappi") for second in ((False,) if route == "Ohme" else (False, True))),
            ("Independent export hand-back", independent_export_peer(), None, None),
            ("Independent export recovery", independent_export_peer(True), None, None),
            *(
                ("Export observation {} {}".format(route, recovery), export_reply(route, "lost", recovery), None, None)
                for route in ("Ohme", "Wallbox", "Zappi")
                for recovery in ("early", "late", "restart", "mapped", "failed", "cancelled", "storage missing", "lost observation", "retry", "refused retry", "unplugged", "idle", "missing", "stale", "idle then pause", "idle exit", "stale exit")
            ),
            ("Interrupted Ohme positional window", interrupted_ohme_window(), None, None),
            ("Late positional ownership restore", late_wallbox_restore(), None, None),
            *(("Ohme write race " + change, ohme_during_stop_save(change), None, None) for change in ("pause", "forget")),
            *(("Interrupted positional {} {}".format(status, window), interrupted_wallbox_next_poll(status, window, failed), None, None) for status, window, failed in ((178, True, False), (193, True, False), (180, False, False), (193, False, True))),
            *(
                ("Export reply {} {}".format(route, fault), export_reply(route, fault), None, None)
                for route in ("Ohme", "Wallbox", "Zappi")
                for fault in ("ack", "lost", "restart", "cancel", "before", "prepared", "ack lost", "commit", "committed", "failed", "external", "refusal")
            ),
            *(("Cancelled Cloud preparation {} {} {}".format(explicit, after, restart), cancelled_cloud_preparation(explicit, after, restart), None, None) for explicit in (True, False) for after in (False, True) for restart in (False, True)),
            *(("Cancelled adapter preparation {} {}".format(route, second), cancelled_adapter_preparation(route, second), None, None) for route in ("Ohme", "Wallbox", "Zappi") for second in ((False,) if route == "Ohme" else (False, True))),
            *(("Export pause preparation {} {}".format(route, issued), export_preparation(route, issued), None, None) for route in ("Ohme", "Wallbox", "Zappi") for issued in (False, True)),
            *(("GE 401 {} {}".format(phase, change), cloud_unauthorised(phase, change), None, None) for phase in ("release", "stop", "start") for change in ("allowed", "gateway", "supplier", "read only", "shutdown", "switch off")),
            *(("GE auth " + change, cloud_unauthorised("release", change), None, None) for change in ("forget", "owner", "failure", "second", "key")),
            *(("GE positional {} {}".format(phase, change), cloud_unauthorised(phase, change, False), None, None) for phase in ("release", "stop", "start") for change in ("allowed", "switch off", "shutdown", "read only", "supplier", "gateway")),
            *(("GE non-EV " + method, cloud_non_ev_auth(method == "POST"), None, None) for method in ("GET", "POST")),
            *(("GE backoff {} {}".format(explicit, reason), cloud_release_backoff(explicit, failure), None, None) for explicit in (True, False) for reason, failure in CLOUD_REFUSALS.items()),
            *(("GE off switch {}".format(explicit), cloud_runtime_release(explicit), None, None) for explicit in (True, False)),
            ("GE rate hold", cloud_rate_limited_release(), None, None),
            ("GE separate UUID cooldown", cloud_independent_release_cooldown(), None, None),
            ("GE peer stop", cloud_peer_stop(), None, None),
            *(("GE missing {} {}".format(explicit, replaced), cloud_missing_uuid(explicit, replaced), None, None) for explicit in (True, False) for replaced in (True, False)),
            *(("GE live " + field, gateway_guard_only(field, True), None, None) for field in ("pending_stops", "force_holds", "active")),
            *(("GE saved " + field, gateway_guard_only(field, False), None, None) for field in ("pending_stops", "force_holds", "malformed")),
            ("GE running removal", cloud_removed_running(), None, None),
            *(("GE release cancelled {}".format(explicit), cloud_release_cancelled(explicit), None, None) for explicit in (True, False)),
            ("GE planned start during cooldown", cloud_planned_start_in_backoff(), None, None),
            ("GE accepted release clears cooldown", cloud_accepted_release_clears_backoff(), None, None),
            *(("GE new stop after supplier {}".format(explicit), cloud_new_stop_after_supplier(explicit), None, None) for explicit in (True, False)),
            ("GE sustained refusal", cloud_persistent_refusal(), None, None),
            ("GE prior stop", cloud_prior_stop(), None, None),
            *(("GE uncertain stop {}".format(explicit), cloud_timeout_then_denied(explicit), None, None) for explicit in (True, False)),
            ("GE previous start", cloud_previous_start(), None, None),
            *(("GE transfer {} {}".format(explicit, phase), givenergy_transfer(explicit, phase), None, None) for explicit in (True, False) for phase in ("loading", "restored", "removed")),
            *(("GE competing {}".format(explicit), givenergy_competing(explicit), None, None) for explicit in (True, False)),
            *(("GE refused {}".format(explicit), givenergy_refusal(explicit), None, None) for explicit in (True, False)),
            *(("GE gateway " + change, givenergy_race(change), None, None) for change in ("profile", "claim", "ownership", "read only", "unreadable")),
            *(("GE retry " + change, givenergy_cloud_retry(change), None, None) for change in ("claim", "ownership", "supplier")),
            *(("GE storage " + change, givenergy_save_race(change), None, None) for change in ("ownership", "claim", "car")),
            ("GE auth", givenergy_auth_race(), None, None),
            ("GE load retry", givenergy_load_retry(), None, None),
            ("GE failed save", givenergy_failed_save(), None, None),
            ("GE delayed", givenergy_delayed(), None, None),
            ("GE separate", givenergy_separate(), None, None),
            ("GE rediscovery", givenergy_rediscovery(), None, None),
            ("Zappi manual ongoing", zappi_manual_pause(), None, None),
            *(("Wallbox windows " + change, wallbox_peer_windows(change), None, None) for change in ("missing", "replaced")),
            *(("Wallbox peer " + fault, wallbox_peer_hand_back(fault), None, None) for fault in ("control", "timeout", "same car", "rate limit", "read only", "invalid", "shutdown", "storage", "export")),
            *(("Wallbox peer " + fault, wallbox_peer_hand_back(fault), None, None) for fault in ("replacement", "export replacement", "elapsed", "elapsed export", "legacy owner")),
            ("Hypervolt peer", hypervolt_peer_hand_back(), None, None),
            ("Wallbox supplier transfer", wallbox_supplier_transfer(), None, None),
            ("Missing slot", cloud_missing_slot(), None, None),
            ("Gateway invalid idle", gateway_stop_while_planning(False), None, None),
            ("Wallbox late pause", wallbox_uncertain_pause(), None, None),
            ("Zappi manual after Fast", zappi_stop_after_fast(), None, None),
            ("Cloud retry", cloud_retry_guard(), None, None),
            *(("Ohme hand-back " + change, ohme_schedule_race(change), None, None) for change in ("replace", "stop", "refused")),
            ("Binding generations", binding_generations(), None, None),
            ("Invalid idle", cloud_invalid_idle(), None, None),
            *(("Ledger " + change, cloud_during_save(change), None, None) for change in ("supplier", "replacement", "stop", "readonly", "failure")),
            ("F01", cloud_stop_after_start(True), "actions", [EVC_COMMAND_START, EVC_COMMAND_STOP]),
            ("F01 manual pause", cloud_fresh_pause(), None, None),
            ("F01 revalidate retry", cloud_suspend_during_retry(), None, None),
            ("F02", cloud_cancelled_supplier_dispatch(), "actions", []),
            ("F03", cloud_supplier_takeover(True), "actions", [EVC_COMMAND_STOP]),
            ("F03 prior hardware", cloud_saved_supplier_hold(), None, None),
            ("F03 Hypervolt takeover", hypervolt_supplier_takeover(), None, None),
            ("F04 scalar", ohme_two_serials(1), None, None),
            ("F04 keyed", ohme_two_serials({"B": 1}), None, None),
            ("F05 pause", gateway_between_writes("pause"), "actions", ["SetChargingProfile"]),
            ("F05 window", gateway_between_writes("window_end"), "actions", ["SetChargingProfile"]),
            ("F05 session", gateway_between_writes("session"), "actions", ["SetChargingProfile"]),
            ("F06", cloud_stable_map_while_planner_busy(True), "while_planning", [[EVC_COMMAND_START, EVC_COMMAND_STOP]] * 3),
            ("F06 Gateway", gateway_stop_while_planning(), None, None),
            ("F07", cloud_inactive_gateway(), None, None),
            ("F08", old_release_erases_active_hold(), "planner_holds", {1: BASE_TIME + dt.timedelta(minutes=20)}),
            ("F09", hypervolt_component_restart(), "assignments", [(1, hv.OTHER_ID)]),
            ("F10", ohme_remove_mapping_and_recover(), "target", [{"target_percent": 65}]),
            ("F11 read", ohme_positional_schedule_with_peer(), "next_poll", True),
            ("F11 clear", ohme_positional_schedule_with_peer(), "after_clear", [None, "binary_sensor.peer_dispatch"]),
            ("F12", myenergi_empty_poll(), None, None),
            ("R01 serial commands", shared_tick_rechecks_each_slot(), None, None),
            ("R02 unknown old owner", cloud_legacy_hold_without_assignment(), None, None),
            ("R03 cancelled hand-back", hypervolt_supplier_cancellation_during_hand_back(), None, None),
        ]
        failures = 0
        for finding, scenario, attribute, expected in cases:
            try:
                result = await scenario
                if attribute is not None:
                    assert result[attribute] == expected, result
                print("PASS charger mapping", finding)
            except Exception:
                print("FAIL charger mapping", finding, flush=True)
                traceback.print_exc()
                failures += 1
        return failures

    return run_async(run_cases())
