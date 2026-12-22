# -----------------------------------------------------------------------------
# Predbat Home Battery System
# Copyright Trefor Southwell 2026 - All Rights Reserved
# This application maybe used for personal use only and not for commercial use
# -----------------------------------------------------------------------------
"""Explicit bindings between physical EV chargers and Predbat car indices."""

from datetime import timedelta
from threading import RLock
from time import monotonic
from typing import NamedTuple

from const import PREDBAT_MAX_CARS
from utils import is_entity_id

# Component polling can run on separate threads. Update shared per-car arguments together.
CHARGER_WIRING_LOCK = RLock()


class AcceptedChargerPlan(NamedTuple):
    """One completed calculation, with immutable absolute intervals indexed by car."""

    binding: int
    planned: tuple
    cancelled: tuple


def charger_plan_generation(base):
    """PredBat sets None until completion. Standalone component hosts have no planner."""
    return vars(base).get("accepted_charger_plan", ())


def _charger_setting_enabled(base, setting):
    """Use the same boolean spellings as the component configuration."""
    raw = getattr(base, "args_from_apps_yaml", None) or {}
    value = raw.get(setting)
    if isinstance(value, str):
        return value.lower() in ("on", "true", "yes", "enabled", "enable", "connected")
    return bool(value)


def gateway_controls_givenergy_ev(base):
    """Reserve the EV write path while Gateway EV control is enabled."""
    if not (_charger_setting_enabled(base, "gateway_evc_automatic") and _charger_setting_enabled(base, "gateway_evc_control")) or _charger_setting_enabled(base, "gateway_display_only"):
        return False
    # The diagnostic YAML snapshot masks credential keys even when their values are empty.
    # Use the same argument lookup as component initialisation, without logging the values.
    connection = ("gateway_device_id", "gateway_mqtt_host", "gateway_mqtt_token")
    return all(base.get_arg(setting, None, indirect=False) for setting in connection)


def competing_givenergy_ev_controls(base):
    """Cloud serials and Gateway OCPP names cannot reliably identify different hardware."""
    return gateway_controls_givenergy_ev(base) and _charger_setting_enabled(base, "ge_cloud_automatic_evc") and _charger_setting_enabled(base, "ge_cloud_evc_control")


def charger_car_indices(value):
    """Parse an index for one charger or a mapping of quoted hardware IDs to indices."""
    entries = value if isinstance(value, dict) else {None: value}
    if not entries or (isinstance(value, dict) and any(not isinstance(key, str) or not key.strip() or key.strip() != key for key in entries)):
        raise ValueError("requires a non-empty mapping of quoted charger IDs")
    indices = {}
    for hardware_id, entry in entries.items():
        if isinstance(entry, dict):
            if hardware_id is None or set(entry) != {"car_index", "supplier_controlled"} or entry["supplier_controlled"] is not True:
                raise ValueError("requires car_index and supplier_controlled: true for a deliberate supplier pairing")
            index = entry["car_index"]
        else:
            index = entry
        if type(index) is not int or not 0 <= index < PREDBAT_MAX_CARS:
            raise ValueError("must use integer car indices from 0 to {}".format(PREDBAT_MAX_CARS - 1))
        indices[hardware_id] = index
    if len(indices) != len(set(indices.values())):
        raise ValueError("cannot assign more than one charger to the same car index")
    return indices


CHARGER_CAR_INDEX_SETTINGS = (
    "hypervolt_car_index",
    "wallbox_car_index",
    "myenergi_car_index",
    "ohme_car_index",
    "ge_cloud_evc_car_index",
    "gateway_evc_car_index",
)


def configured_charger_car_indices(base, exclude=None):
    """Get indices reserved in apps.yaml before their integration or hardware is discovered."""
    raw = getattr(base, "args_from_apps_yaml", None) or {}
    reserved = set()
    for setting in CHARGER_CAR_INDEX_SETTINGS:
        if setting == exclude or setting not in raw:
            continue
        try:
            reserved.update(charger_car_indices(raw[setting]).values())
        except ValueError:
            # The invalid mapping cannot act. Leave any other valid declarations in force.
            continue
    return reserved


def raise_charger_car_count(component, count):
    """Grow the positional car count without losing a concurrent explicit assignment."""
    with CHARGER_WIRING_LOCK:
        try:
            current = int(component.get_arg("num_cars", 0) or 0)
        except (TypeError, ValueError):
            current = 0
        if current < count:
            component.set_arg("num_cars", count)
            return True
    return False


class ChargerCarMapping:
    """Validate an explicit assignment, own its automatic sensor entries and await its plan."""

    def __init__(self, component, setting, value):
        """Keep the config and the state of bindings made by this component."""
        self.component = component
        self.setting = setting
        self.value = value
        raw = getattr(component.base, "args_from_apps_yaml", None) or {}
        self.enabled = value is not None or setting in raw
        self.assignments = []
        with CHARGER_WIRING_LOCK:
            if not isinstance(getattr(component.base, "charger_owned_wiring", None), dict):
                component.base.charger_owned_wiring = {}
            self.wired = component.base.charger_owned_wiring.setdefault(setting, {})
            if not self.enabled and self.wired:
                bindings, _ = self.sensor_bindings([], 0, None, ())
                for arg, value in bindings.items():
                    component.set_arg(arg, value)
                self.wired.clear()
                component.request_replan("{} car assignment removed".format(component.charger_control_noun))
        self.bound_at = None
        self.version = None
        self.identities = {}
        self.plan_accepted = False
        self.candidate_cars = {}
        self.error = None
        self.hand_back = set()

    def select(self, automatic_setting, automatic, devices, listed_ids):
        """Resolve configured IDs to (car, control key, handle), with no fallback for absent IDs."""
        self.candidate_cars = {}
        requested = charger_car_indices(self.value)
        if None in requested:
            if len(listed_ids) != 1 or len(devices) != 1:
                raise ValueError("requires exactly one {} charger for a single index".format(self.component.charger_control_noun))
            requested = {devices[0][0]: requested[None]}
        self.candidate_cars = {key: requested[hardware_id] for hardware_id, key, _ in devices if hardware_id in requested and hardware_id in listed_ids}
        if not automatic:
            raise ValueError("requires {}".format(automatic_setting))
        for hardware_id, car in requested.items():
            supplier_controlled = isinstance(self.value, dict) and isinstance(self.value.get(hardware_id), dict)
            conflict = self.component.charger_control_assignment_conflict(car, supplier_controlled=supplier_controlled)
            if conflict:
                raise ValueError("car {} is already assigned to {}".format(car, conflict))
            if supplier_controlled:
                slot = self.component.charger_control_dispatch_sensor(car)
                if not slot or self.component.charger_control_dispatch_is_charger(slot) is None:
                    raise ValueError("requires a known supplier dispatch driver for car {}".format(car))

        selected = [(requested[hardware_id], key, device) for hardware_id, key, device in devices if hardware_id in requested and hardware_id in listed_ids]
        if len({car for car, _, _ in selected}) != len(selected):
            raise ValueError("more than one device reported the same configured charger ID")
        if not selected:
            raise ValueError("none of the configured chargers are available")
        return sorted(selected, key=lambda assignment: assignment[0]), max(requested.values()) + 1

    def sensor_bindings(self, assignments, car_count, sensors_for, keep_user_sensors):
        """Prepare all sensor lists before applying them, preserving manually configured sensors."""
        component = self.component
        raw = getattr(component.base, "args_from_apps_yaml", None) or {}
        requested = {(arg, car): entity for car, key, device in assignments for arg, entity in sensors_for(key, device).items()}
        car_count = max(car_count, component.get_arg("num_cars", 0) or 0)
        bindings = {}
        owned = {}
        for arg in dict.fromkeys(arg for arg, _ in (*self.wired, *requested)):
            current = component.get_arg(arg, None, indirect=False)
            values = component.charger_config_entries(current)
            user_values = component.charger_config_entries(raw.get(arg))
            previous_count = max((car + 1 for old_arg, car in self.wired if old_arg == arg), default=0)
            values.extend([None] * (min(PREDBAT_MAX_CARS, max(car_count, previous_count)) - len(values)))
            for (old_arg, car), entity in self.wired.items():
                if old_arg == arg and values[car] == entity:
                    values[car] = user_values[car] if car < len(user_values) else None
            for (new_arg, car), entity in requested.items():
                if new_arg != arg:
                    continue
                user_value = user_values[car] if car < len(user_values) else None
                if any(index != car and value == entity for index, value in enumerate(values)):
                    raise ValueError("{} already uses this charger at another car index".format(arg))
                if arg == "car_charging_power" and is_entity_id(user_value):
                    continue
                if (arg == "car_charging_energy" or arg in keep_user_sensors) and user_value is not None:
                    continue
                if values[car] not in (None, "", False, entity):
                    raise ValueError("car {} already has a different {} binding".format(car, arg))
                values[car] = entity
                if user_value is None:
                    owned[arg, car] = entity
            if current != values:
                bindings[arg] = values
        if car_count != component.get_arg("num_cars", 0):
            bindings["num_cars"] = car_count
        return bindings, owned

    def configure(self, now, automatic_setting, automatic, devices, listed_ids, sensors_for, keep_user_sensors=("car_charging_now",)):
        """Recheck the mapping and withhold plan commands until a fresh plan uses its wiring."""
        with CHARGER_WIRING_LOCK:
            self.keep_user_sensors = keep_user_sensors
            return self._configure(now, automatic_setting, automatic, devices, listed_ids, sensors_for, keep_user_sensors)

    def _configure(self, now, automatic_setting, automatic, devices, listed_ids, sensors_for, keep_user_sensors):
        """Resolve and install an internally consistent set of per-car inputs."""
        component = self.component
        try:
            assignments, car_count = self.select(automatic_setting, automatic, devices, listed_ids)
            bindings, owned = self.sensor_bindings(assignments, car_count, sensors_for, keep_user_sensors)
        except ValueError as exc:
            error = str(exc)
            if self.error != error:
                component.log("Warn: {}: {} {}. Automatic wiring and charger control are suspended".format(component.charger_control_log_name, self.setting, error))
            if self.assignments or self.wired:
                component.charger_control_publish_guest_cars([])
                component.charger_control_windows.clear()
                # A replacement may publish under the old entity names, as Ohme does. Remove only
                # the inputs this mapping owns so nobody plans a different car from that telemetry.
                bindings, _ = self.sensor_bindings([], 0, sensors_for, keep_user_sensors)
                self.wired.clear()
                for arg, value in bindings.items():
                    component.set_arg(arg, value)
                component.request_replan("{} car assignment suspended".format(component.charger_control_noun))
            self.error = error
            self.assignments = []
            self.plan_accepted = False
            return False

        previous = [(car, key) for car, key, _ in self.assignments]
        identities = {key: hardware_id for hardware_id, key, _ in devices if hardware_id in listed_ids}
        changed = any(self.identities.get(key) != identities[key] for _, key, _ in assignments)
        self.identities = identities
        self.assignments = assignments
        self.wired.clear()
        self.wired.update(owned)
        self.error = None
        if changed or previous != [(car, key) for car, key, _ in assignments] or bindings:
            for arg, value in bindings.items():
                component.set_arg(arg, value)
            self.bound_at = now
            if type(getattr(component.base, "charger_binding_version", None)) is int:
                component.base.charger_binding_version += 1
                self.version = component.base.charger_binding_version
            self.plan_accepted = False
            component.charger_control_windows.clear()
            component.request_replan("{} car assignment changed".format(component.charger_control_noun))
        return self.fresh()

    def fresh(self):
        """A completed calculation includes all bindings installed by its captured version."""
        base = self.component.base
        updated = getattr(base, "plan_last_updated", None)
        if not self.assignments or not updated or not base.plan_valid or getattr(base, "prediction_started", False):
            return False
        accepted = charger_plan_generation(base)
        if accepted is None or (accepted and accepted.binding != base.planned_charger_binding_version):
            return False
        if self.version is not None:
            return self.version <= base.planned_charger_binding_version <= base.charger_binding_version
        return updated > self.bound_at

    def blocked(self):
        """Explicit control never sends a command, even hand-back, during read-only or shutdown."""
        return self.enabled and (self.component.charger_control_read_only_now() or getattr(self.component, "api_stop", False) is True)

    def present(self, key, handle):
        """Check the live inventory, including transports whose handle is a reusable account client."""
        if self.blocked():
            return False
        devices, listed = self.component.charger_inventory()
        return any(k == key and device is handle and hardware_id in listed and self.identities.get(key, hardware_id) == hardware_id for hardware_id, k, device in devices)

    def current(self, car, key, handle):
        """Revalidate without rewiring after a storage or transport await."""
        if not self.present(key, handle):
            return False
        component = self.component
        with CHARGER_WIRING_LOCK:
            try:
                assignments, count = self.select("", True, *component.charger_inventory())
                if not any(c == car and k == key and device is handle for c, k, device in assignments):
                    return False
                bindings, _ = self.sensor_bindings(assignments, count, component.explicit_car_sensors, self.keep_user_sensors)
                return not bindings and any(c == car and k == key and device is handle for c, k, device in self.assignments)
            except ValueError:
                return False


async def maintain_mapped_holds(component, now, visible, pending, *, ready, retry_stops=()):
    """Settle old ownership and keep unrelated chargers on their own fresh plans."""
    started = monotonic()
    mapping = component.car_mapping
    assignments = mapping.assignments
    known_cars = component.charger_control_held_cars
    if component.charger_control_guest:
        reason = component.charger_control_guest_over(now)
        if reason:
            component.charger_control_set_guest(False, reason)
    component.charger_control_publish_guest_cars(assignments)
    force_holds = component.charger_control_force_holds
    wanted = component.charger_control_force_hold_wanted()
    # Reserve both the hardware and the original car for this entire pass. A
    # replacement must not take over while the old charger may still be paused.
    blocked_cars = {known_cars.get(key) for key in pending}
    blocked_cars.update(force_holds[key]["car"] for key in pending if key in force_holds)
    peers = [(car, key, handle) for car, key, handle in assignments if key not in pending and car not in blocked_cars]
    driving = component.charger_control_active and component.charger_control_enabled and not component.charger_control_guest
    peer_keys = {key for _, key, _ in peers} if ready and driving else set()
    steps = []
    for key, hold in list(force_holds.items()):
        if key in peer_keys:
            continue
        if key not in visible:
            await component.charger_control_force_hold_unlisted(key, visible, now)
            continue
        handle = visible[key]
        end = component.charger_control_force_hold_end(hold)
        if key not in pending and wanted and now < end and component.charger_control_can_force_hold(handle):
            component.charger_control_set_force_hold_until(key, hold["car"], end)
            if hold.get("pause_uncertain"):
                # A fresh plan is needed for commands, but a pause may end before that plan arrives.
                await component.charger_control_observe_export_pause(handle, hold)
        else:
            steps.append(lambda key=key, handle=handle: component.charger_control_force_hand_back(key, handle, now))
    for key in (component.charger_control_state.keys() - force_holds.keys()) & visible.keys() & pending:
        car = known_cars.get(key, component.car_mapping.candidate_cars.get(key))
        steps.append(lambda key=key, car=car: release_mapped_hold(component, key, visible[key], car))
    if not component.charger_control_active or component.charger_control_read_only_now() or not component.charger_control_enabled or component.charger_control_guest:
        for car, key, handle in assignments:
            if key in pending or key in force_holds or key not in component.charger_control_state:
                continue
            release = component.charger_control_hand_over_held if component.charger_control_octopus_drives_charger(car) is True else component.charger_control_release_held
            steps.append(lambda key=key, handle=handle, release=release: release(key, handle))

    def can_drive():
        """Recheck the global gates after waiting for hand-back or storage."""
        return not mapping.blocked() and not component.charger_control_save_pending and component.charger_control_active and component.charger_control_enabled and not component.charger_control_guest

    async def check_hold(car, key, handle):
        """Apply cancellation to this peer only while its plan is current."""
        if can_drive() and mapping.fresh():
            await component.charger_control_force_hold_one(car, key, handle, now + timedelta(seconds=monotonic() - started), component.charger_control_force_hold_wanted())

    async def drive_peers():
        """A local failure must not skip other cars, including stops on the last accepted plan."""
        if not can_drive():
            return
        current = now + timedelta(seconds=monotonic() - started)
        if peer_keys and mapping.fresh():
            await component.charger_control_apply(current, assignments=peers)
            mapping.plan_accepted = True
        elif mapping.plan_accepted and (getattr(component.base, "prediction_started", False) or not component.base.plan_valid or charger_plan_generation(component.base) is None):
            await component.charger_control_each(
                [
                    lambda car=car, key=key, handle=handle: component.charger_control_drive_one(car, key, handle, current, stop_only=True)
                    for car, key, handle in peers
                    # A Hypervolt can resume externally after a confirmed stop. A cancelled
                    # preparation also needs a retry, but only on the same accepted binding.
                    if (component.charger_control_state.get(key) is True and key not in component.charger_control_unconfirmed) or (key in retry_stops and known_cars.get(key) == car and car in component.charger_control_windows)
                ]
            )

    # Account-wide failures still abort the batch. A device-local error is
    # reported once the other chargers have had their turn.
    if driving and peers:
        for car, key, handle in peers:
            if ready and (wanted or key in force_holds):
                steps.append(lambda car=car, key=key, handle=handle: check_hold(car, key, handle))
        steps.append(drive_peers)
    await component.charger_control_each(steps)


async def release_mapped_hold(component, key, handle, car):
    """Settle a suspended assignment according to the original car's current supplier role."""
    driver = component.charger_control_octopus_drives_charger(car) if car is not None else None
    if driver is None and (car is not None or component.charger_control_octopus_discovering()):
        return
    if car is None:
        # Older saved stops can predate the hardware-to-car ledger. Never start one to
        # settle ownership while a supplier may be driving the unidentified car.
        slots = component.charger_config_entries(component.get_arg("octopus_intelligent_slot", None, indirect=False))
        if any(component.charger_control_octopus_drives_charger(index) is not False for index in range(len(slots))):
            return
    if driver is True:
        await component.charger_control_hand_over_held(key, handle)
    else:
        await component.charger_control_release_held(key, handle)


async def mapped_charger_control_tick(component, now, automatic_setting, automatic, devices, listed_ids, sensors_for, keep_user_sensors=("car_charging_now",), *, allow_writes=True):
    """Revalidate a shared controller's mapping and hand back any ownership it lost before plan-led commands."""
    mapping = component.car_mapping
    previous = {key: car_n for car_n, key, _ in mapping.assignments}
    ready = mapping.configure(now, automatic_setting, automatic, devices, listed_ids, sensors_for, keep_user_sensors)
    if not allow_writes or mapping.blocked():
        return
    if not component.charger_control_loaded:
        await component.charger_control_load_enabled()
        if not component.charger_control_loaded:
            return
    if component.charger_control_save_pending:
        await component.charger_control_save()

    assigned = {key: car_n for car_n, key, _ in mapping.assignments}
    force_holds = component.charger_control_force_holds
    held = component.charger_control_state.keys() | force_holds.keys()
    pending = mapping.hand_back
    pending.update(held - assigned.keys())
    pending.update(key for key, owner in component.charger_control_held_cars.items() if key in held and owner != assigned.get(key))
    pending.update(key for key in held & previous.keys() if previous[key] != assigned.get(key))
    pending.update(key for key, hold in force_holds.items() if hold["car"] != assigned.get(key))
    if mapping.blocked() or component.charger_control_save_pending:
        return
    if component.charger_control_enabled and component.charger_control_active and not component.charger_control_guest:
        pending.difference_update({key for key in component.charger_control_pending_stops if key in assigned and component.charger_control_held_cars.get(key) == assigned[key] and key not in force_holds})
    visible = {key: handle for hardware_id, key, handle in devices if hardware_id in listed_ids}
    if not ready or pending & visible.keys():
        await maintain_mapped_holds(component, now, visible, pending, ready=ready)
        pending.intersection_update(component.charger_control_state.keys() | force_holds.keys())
        return
    await component.charger_control_tick(now)
    mapping.plan_accepted = True
