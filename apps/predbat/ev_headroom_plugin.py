"""Private household EDF advisory and optional physical vehicle inputs.

Read the final plan only. EDF owns charging and decides whether to offer slots.
"""

import math
from datetime import datetime, timedelta, timezone
from time import monotonic
from typing import NamedTuple

from const import CAR_CHARGING_LIMIT_UNCAPPED, CAR_CHARGING_NOW_POWER_W, PREDICT_STEP, TIME_FORMAT, DISPATCH_SOURCE_CHARGER_SCHEDULE, OCTOPUS_MANUAL_DISPATCH_SOURCES
from utils import rate_source

STEP = PREDICT_STEP
HOURS = STEP / 60
UTC = timezone.utc


def number(value, lower, upper):
    """Reject implausible telemetry and configuration instead of clamping."""
    if isinstance(value, bool):
        raise ValueError("boolean quantity")
    value = float(value)
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError("out of range")
    return value


def fresh(stamp, now, minutes):
    """Check freshness on the UTC timeline, allowing minor clock skew."""
    try:
        parsed = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        return parsed.tzinfo is not None and -60 <= (now.astimezone(UTC) - parsed.astimezone(UTC)).total_seconds() <= minutes * 60
    except (ValueError, TypeError, OverflowError):
        return False


def operational(base):
    """Exclude non-live sources, including a diagnostic replay on a current clock."""
    return not any(getattr(base, key, False) is True for key in ("debug_enable", "debug_mode", "compare_active", "replay", "replay_mode", "in_compare")) and not base.get_arg("compare_active", False)


def live_binding(base, cfg, entity, attr, household=False):
    """Check the current component, not just an entity left over from a previous account."""
    if not hasattr(base, "components"):
        return None  # Standalone scenario evaluator with no component registry.
    registry = base.components
    kraken = registry.get_component("kraken") if registry else None
    device = attr["device_id"]
    if not kraken or kraken.provider != "edf" or list(kraken.intelligent_devices) != [device]:
        return "verify_current_provider"
    started = getattr(base, "started_time", None)
    if started and aware_seconds(attr["dispatches_fetched_at"]) < started.timestamp():
        return "await_supplier_refresh"
    # A measured guest draw needs no vehicle target when no supplier or
    # scheduled car energy depends on one. Never relax the model's checks.
    independent = household and not attr.get("planned_dispatches") and not any(base.car_charging_slots)
    if (getattr(base, "car_charging_guest", {}) and not independent) or getattr(base, "car_force_hold_until", {}):
        return "check_guest_or_force_hold"
    source = base.get_arg("metric_octopus_import", None, indirect=False)
    if source and source != kraken.get_entity_name("sensor", "import_rates"):
        return "verify_rate_source"
    if rate_source(base.args, "import") not in (None, "metric_octopus_import"):
        return "verify_rate_priority"
    if not source and not base.args.get("rates_import"):
        return "verify_rate_source"
    live = kraken.intelligent_devices[device]
    if kraken.get_entity_name("binary_sensor", "intelligent_dispatch_" + device.split("-")[-1]) != entity:
        return "verify_current_account"
    for field in ("is_charger", "make", "planned_dispatches", "dispatches_fetched_at"):
        if live.get(field) != attr.get(field):
            return "supplier_snapshot_changed"
    if base.get_arg("octopus_intelligent_planned_slot", None, indirect=False) or base.get_arg("octopus_intelligent_slot_action_config", None, indirect=False):
        return "check_supplier_priority"
    planned = getattr(base, "octopus_slots_planned", None)
    if planned and planned[0] != attr.get("planned_dispatches"):
        return "dispatch_changed_since_fetch"
    charger = registry.get_component("hypervolt")
    if charger and (base.args.get("hypervolt_automatic", True) is not False or any(getattr(charger, key, None) for key in ("charger_control_enabled", "charger_control_state", "charger_control_force_holds", "charger_control_unconfirmed"))):
        return "check_discovery_or_outstanding_hold"
    if (base.octopus_intelligent_consider_full and not independent and not getattr(base, "ev_bounded", False)) or base.get_arg("octopus_charge_limit", None, indirect=False):
        return "check_supplier_targets"

    return None


def binding_warning(base, now, cfg, check_prices=True, household=False):
    """Verify the single, recently polled Hypervolt SmartFlex device."""
    if str(base.args.get("kraken_provider", "")).strip().lower() != "edf":
        return "verify_edf_provider"
    if not base.octopus_intelligent_charging:
        return "supplier_planning_off"
    for key in ("hypervolt_control", "car_charging_cancel_for_export", "octopus_intelligent_charger_follows_car"):
        runtime = base.get_state_wrapper(entity_id="switch." + base.prefix + "_" + key, raw=True) or {}
        if base.get_arg(key, False) or runtime.get("state") == "on":
            return "check_charger_control"
    entities = base.get_arg("octopus_intelligent_slot", indirect=False)
    if isinstance(entities, str):
        entities = [entities]
    if not isinstance(entities, list) or len(entities) != 1 or not isinstance(entities[0], str) or not entities[0].startswith("binary_sensor."):
        return "check_supplier_mapping"
    raw = base.get_state_wrapper(entity_id=entities[0], raw=True) or {}
    attr = raw.get("attributes", {})
    if raw.get("state") not in ("on", "off") or attr.get("is_charger") is not True or "hypervolt" not in str(attr.get("make", "")).lower():
        return "verify_hypervolt_enrolment"
    if not isinstance(attr.get("device_id"), str) or not attr["device_id"].strip() or attr["device_id"] != cfg.get("device_id"):
        return "verify_device_id"
    if not fresh(attr.get("dispatches_fetched_at"), now, 10):
        return "stale_supplier_data"
    planned = attr.get("planned_dispatches")
    if not isinstance(attr.get("completed_dispatches", []), list) or not isinstance(planned, list) or len(planned) > 256 or len(attr.get("completed_dispatches") or []) > 4096:
        return "check_dispatches"
    return validate_dispatches(base, now, cfg, entities[0], attr, check_prices, household)


def validate_dispatches(base, now, cfg, entity, attr, check_prices, household=False):
    """Verify current supplier data and the origin of every discount."""
    planned = attr["planned_dispatches"]
    problem = live_binding(base, cfg, entity, attr, household)
    if problem:
        return problem
    # Match Predbat's price buckets for partial dispatches. A completed record
    # can still explain the remainder of the current billing bucket.
    interval = int(number(getattr(base, "plan_interval_minutes", 30), 1, 60))
    spans = []
    completed = attr.get("completed_dispatches") or []
    issue = dispatch_spans(base, now, cfg, interval, planned, completed if check_prices else [], spans)
    if issue:
        return issue
    if not check_prices:
        return None
    # A price left over from a withdrawn dispatch is not a new supplier promise.
    for minute in range(base.minutes_now, base.minutes_now + min(96 * 60, base.forecast_minutes), STEP):
        if not getattr(base, "io_adjusted", {}).get(minute):
            continue
        local = base.plan_local_stamp(minute)
        bucket = base.plan_local_stamp(minute - minute % interval).timestamp()
        if 6 <= local.hour < 23 and not any(lo < bucket + interval * 60 and hi > bucket for lo, hi in spans):
            return "verify_dispatch_prices"
    return None


def dispatch_spans(base, now, cfg, interval, planned, completed, spans):
    """Retain only validated planned intervals and relevant completed intervals."""
    # Check planned records even if only validating the supplier binding. Older
    # completed records outside the current price period cannot explain a new price.
    cutoff = base.plan_local_stamp(base.minutes_now - base.minutes_now % interval).timestamp()
    for done, items in ((False, planned), (True, completed)):
        for item in items:
            end = aware_seconds(item["end"])
            # Account history may include records labelled "unknown". They cannot
            # authorise a discount or invalidate a separate verified SMART plan.
            if done and (end <= cutoff or end > now.timestamp() + 60 or not item.get("charge_in_kwh") or item.get("location") not in (None, "AT_HOME") or item.get("source") == "unknown"):
                continue
            if item.get("source") in (*OCTOPUS_MANUAL_DISPATCH_SOURCES, DISPATCH_SOURCE_CHARGER_SCHEDULE):
                if not done:
                    return "manual_or_local_charge"
                continue
            start = aware_seconds(item["start"])
            if end <= start or item.get("location") not in (None, "AT_HOME"):
                return "check_dispatches"
            # Kraken preserves EDF's sign. Only its bound SMART charging records
            # may use the negative convention understood by decode_octopus_slot.
            source = item.get("source")
            if source not in (None, "", "SMART") or any(k in item for k in ("energy", "chargeKwh", "direction", "type")):
                return "check_dispatches"
            if not done and end <= now.timestamp():
                return "stale_supplier_data"
            if "charge_in_kwh" in item or hasattr(base, "components"):
                try:
                    signed = number(item.get("charge_in_kwh"), -1000 if source == "SMART" else 0, 1000)
                except (TypeError, ValueError, OverflowError):
                    return "check_dispatch_energy"
                if not signed or abs(signed) > number(cfg["ev_ac_kw"], 0.5, 22) * (end - start) / 3600 * 1.25 + 0.01:
                    return "check_dispatch_energy"
            if not done and any(start < hi and end > lo for lo, hi in spans):
                return "overlapping_dispatches"
            spans.append((start, end))
    return None


class Snapshot:
    """Read each HA cache entry once for a consistent per-call view, with no retained identifiers."""

    def __init__(self, base):
        """Create a transient view of a single set of model inputs."""
        self.base = base
        self.cache = {}
        self.vehicle_expiry = []

    def get_state_wrapper(self, entity_id, raw=True):
        """Keep references only for this pass. HA replaces the whole entry on update."""
        if entity_id not in self.cache:
            if not isinstance(entity_id, str) or "." not in entity_id:
                raise ValueError("invalid_entity")
            if getattr(self.base, "ha_interface", None) is not None and hasattr(self.base, "components"):
                self.cache[entity_id] = (self.base.get_state_wrapper() or {}).get(entity_id.lower(), {})
            elif entity_id.startswith("device_tracker.") and hasattr(self.base, "ha_interface"):
                # A named HA read opts the entire tracker into Predbat's database mirror.
                # Read only its zone from the cache, without registering it for mirroring.
                zone = (self.base.get_state_wrapper() or {}).get(entity_id, {})
                self.cache[entity_id] = {k: zone[k] for k in ("state", "last_updated", "last_changed", "ev_updated") if k in zone}
                self.cache[entity_id]["attributes"] = {k: v for k, v in zone.get("attributes", {}).items() if k in ("last_seen_at", "position_captured_at")}
            else:
                self.cache[entity_id] = self.base.get_state_wrapper(entity_id=entity_id, raw=True) or {}
        return self.cache[entity_id]

    def __getattr__(self, name):
        """Forward non-entity reads to the existing Predbat instance."""
        return getattr(self.base, name)


def vehicle_stamp(base, profile, raw, now):
    """Bound each observation separately. A new poll cannot freshen an old vehicle or point timestamp."""
    reported = raw.get("ev_updated", raw.get("last_updated") or raw.get("last_changed"))
    if "updated_entity" not in profile:
        return reported
    age = number(profile.get("max_age_minutes", 30), 1, 180)
    heartbeat = base.get_state_wrapper(entity_id=profile["updated_entity"], raw=True).get("state")
    attrs = raw.get("attributes", {})
    # A point-specific source report can confirm an unchanged HA value. A generic poll cannot.
    points = [attrs[k] for k in ("data_captured_at", "last_seen_at", "position_captured_at") if k in attrs]
    stamps = [heartbeat] + (points or [reported])
    if not all(fresh(stamp, now, age) for stamp in stamps):
        return None
    oldest = min(stamps, key=aware_seconds)
    if isinstance(base, Snapshot):
        base.vehicle_expiry.append(aware_seconds(oldest) + age * 60)
    return oldest


def vehicle_soc(base, profile, now):
    """Return a fresh, validated percentage or a diagnostic reason."""
    raw = base.get_state_wrapper(entity_id=profile["soc_entity"], raw=True) or {}
    if not fresh(vehicle_stamp(base, profile, raw, now), now, number(profile.get("max_age_minutes", 120), 1, 720)):
        raise ValueError("stale_soc")
    if raw.get("attributes", {}).get("unit_of_measurement") != "%":
        raise ValueError("check_soc_unit")
    return number(raw.get("state"), 0, 100)


def vehicle_target(base, profile, now):
    """Use the vehicle's own percentage sensor and heartbeat. Keep legacy fixed ceilings for unbounded-slot comparisons."""
    limit = profile["limit_pct"]
    if isinstance(limit, str) and limit.startswith("sensor."):
        if limit == profile["soc_entity"]:
            raise ValueError("check_target_entity")
        return number(vehicle_soc(base, dict(profile, soc_entity=limit), now), 1, 100)
    if getattr(base, "ev_bounded", False):
        raise ValueError("check_target_entity")
    return number(limit, 1, 100)


def aware_seconds(stamp):
    """Compare instants consistently across the two UK clock changes."""
    instant = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    if instant.tzinfo is None:
        raise ValueError("missing_offset")
    return instant.timestamp()


class Session(NamedTuple):
    """Physical position to vehicle key. An unassigned position cannot supply a profile."""

    reason: str
    hypervolt: str | None = None
    granny: str | None = None
    drawing: bool | None = None
    edge: float | None = None


def resolve_session(base, cfg, now):
    """Resolve one pilot session from positive evidence. Never infer that zero watts means unplugged."""
    r = cfg["routing"]
    profiles = cfg["vehicles"]
    if len(profiles) != 2 or {v["key"] for v in profiles} != {"vw", "audi"}:
        return Session("check_profiles")
    cars = {v["key"]: v for v in profiles}
    entities = [r["hypervolt_plug"], r["granny_power"], r["hypervolt_activity"]]
    for v in profiles:
        if str(v.get("limit_pct")).startswith("sensor."):
            entities.append(v["limit_pct"])
        entities.extend([v["plug_entity"], v["soc_entity"], v["updated_entity"]])
        entities.extend(v.get(field) for field in ("home_entity", "power_entity", "charging_entity"))
    if not all(isinstance(e, str) and "." in e and e == e.strip().lower() for e in entities) or len(set(entities)) != len(entities):
        return Session("duplicate_or_missing_source")
    session = physical_connection(base, now, r, cars)
    if not (session.hypervolt or session.granny):
        return session
    # The two physical power readings must be independent of the two cars and of each other.
    meters = base.get_arg("car_charging_now", None, indirect=False)
    if not isinstance(meters, list) or len(meters) != 2 or meters[1] != r["granny_power"] or meters[0] in entities:
        return Session("check_power_wiring", drawing=session.drawing)
    for pos, key in enumerate((session.hypervolt, session.granny)):
        if not key:
            continue
        vehicle = cars[key]
        try:
            vehicle_soc(base, vehicle, now)
            vehicle_target(base, vehicle, now)
            issue = verify_socket(base, now, vehicle, r, meters[pos], session.edge if not pos else None)
        except (AttributeError, KeyError, ValueError, TypeError, OverflowError):
            issue = "vehicle_data_unavailable"
        if issue:
            return Session(issue, drawing=session.drawing)
    return session


def watts(raw):
    """Read a physical or vehicle power report, keeping unavailable distinct from genuine standby."""
    unit = raw.get("attributes", {}).get("unit_of_measurement")
    if unit not in ("W", "kW"):
        raise ValueError("power_unit")
    return number(raw.get("state"), 0, 50000) * (1000 if unit == "kW" else 1)


def verify_socket(base, now, vehicle, routing, meter, edge):
    """Corroborate a physically possible match. Never carry an identity across an ambiguous pause."""
    read = base.get_state_wrapper
    physical = read(entity_id=meter, raw=True)
    power = read(entity_id=vehicle["power_entity"], raw=True)
    status = read(entity_id=vehicle["charging_entity"], raw=True)
    stamps = [physical.get("last_updated") or physical.get("last_changed"), vehicle_stamp(base, vehicle, power, now), vehicle_stamp(base, vehicle, status, now)]
    if not all(fresh(s, now, age_minutes(routing)) and (edge is None or aware_seconds(s) + 60 >= edge) for s in stamps):
        return "await_power_refresh"
    if isinstance(base, Snapshot):
        base.vehicle_expiry.append(min(map(aware_seconds, stamps)) + 60 * age_minutes(routing))
    measured, reported = watts(physical), watts(power)
    active = measured >= CAR_CHARGING_NOW_POWER_W
    if status.get("state") != ("on" if active else "off"):
        return "vehicle_charging_conflict"
    if active:
        cable = read(entity_id=vehicle["plug_entity"], raw=True)
        if min(map(aware_seconds, stamps)) < max(edge or 0, aware_seconds(cable["last_changed"])):
            return "await_power_refresh"
        # Compare for consistency only. AC meter and vehicle may report opposite sides of conversion loss.
        if not 0.6 * measured <= reported <= 1.2 * measured:
            return "vehicle_power_conflict"
        if vehicle["key"] == "vw" and edge is not None:
            # A delayed VW reading could belong to an earlier granny draw. Where both rates fit
            # (including the existing meter and vehicle tolerances), require observed standby
            # spanning the vehicle power sample. Recent activity on the wall alone proves nothing.
            granny = read(entity_id=routing["granny_power"], raw=True)
            if reported <= 1.2 * 1.25 * 1000 * number(base.car_charging_rate[1], 0.5, 22):
                if not aware_seconds(granny["last_changed"]) < aware_seconds(stamps[1]) <= aware_seconds(granny["last_updated"]):
                    return "await_power_refresh"
    elif reported > 0:
        return "vehicle_power_conflict"
    elif vehicle["key"] == "vw" and edge is not None:
        # A VW waiting on the granny and a guest waiting on the wall have the same cable evidence.
        return "guest_or_ambiguous"
    return None


def physical_connection(base, now, r, cars):
    """Establish a settled pilot edge and independent evidence of granny activity."""
    read = base.get_state_wrapper
    pilot = read(entity_id=r["hypervolt_plug"], raw=True)
    active = read(entity_id=r["hypervolt_activity"], raw=True)
    if pilot.get("state") not in ("on", "off") or str(active.get("state")).lower() in ("none", "unknown", "unavailable", ""):
        return Session("pilot_unavailable")
    # Activity on the same integration is a liveness check, never a vehicle ID or a plug reading.
    age = number(r.get("meter_max_minutes", 20), 1, 120)
    number(active.get("state"), -1e6, 1e6)
    if active.get("attributes", {}).get("unit_of_measurement", "W") not in ("W", "kW"):
        return Session("check_activity_unit")
    if not fresh(active.get("last_updated") or active.get("last_changed"), now, age):
        return Session("stale_charger")
    wall = pilot["state"] == "on"
    if wall and not fresh(pilot.get("last_changed"), now, 60 * number(r.get("session_hours", 48), 1, 168)):
        return Session("check_session_age")
    edge = aware_seconds(pilot["last_changed"]) if wall else None
    meter = read(entity_id=r["granny_power"], raw=True)
    units = meter.get("attributes", {}).get("unit_of_measurement")
    if units not in ("W", "kW") or not fresh(meter.get("last_updated") or meter.get("last_changed"), now, age):
        return Session("check_granny_meter")
    watts = number(meter.get("state"), 0, 10000) * (1000 if units == "kW" else 1)
    drawing = number(watts, 0, 10000) >= CAR_CHARGING_NOW_POWER_W
    if r.get("granny_charging"):
        check = read(entity_id=r["granny_charging"], raw=True)
        if check.get("state") != ("on" if drawing else "off"):
            return Session("granny_indicator_conflict", drawing=drawing)
    guest = read(entity_id="switch." + base.prefix + "_hypervolt_guest_charging", raw=True)
    if wall and (getattr(base, "car_charging_guest", {}) or guest and guest.get("state") != "off" or base.get_arg("hypervolt_guest_charging", False)):
        return Session("guest_or_unverified", drawing=drawing)
    match = number(r.get("edge_minutes", 5), 0.5, 15) * 60
    settle = number(r.get("settle_seconds", 60), 0, 600)
    startup = getattr(base, "started_time", None)
    if startup and now.timestamp() - startup.timestamp() < settle:
        return Session("settling_after_start", drawing=drawing)
    if now.timestamp() - aware_seconds(pilot["last_changed"]) < settle:
        return Session("settling", drawing=drawing)
    return cable_evidence(base, now, r, cars, edge, drawing, settle, match)


def sleeping_companion(base, now, vehicle, cable, wall, drawing):
    """Ignore an inactive stale companion only when the other car must independently prove an active session."""
    read = base.get_state_wrapper
    report = read(entity_id=vehicle["updated_entity"], raw=True).get("state")
    if not aware_seconds(cable["last_changed"]) <= aware_seconds(report) < now.timestamp() - 60 * number(vehicle.get("max_age_minutes", 30), 1, 180):
        return False
    if read(entity_id=vehicle["charging_entity"], raw=True).get("state") != "off" or watts(read(entity_id=vehicle["power_entity"], raw=True)) != 0:
        return False
    if wall:
        meter = base.get_arg("car_charging_now", None, indirect=False)[0]
        return not drawing and watts(read(entity_id=meter, raw=True)) >= CAR_CHARGING_NOW_POWER_W
    return drawing and vehicle["key"] == "audi"


def cable_evidence(base, now, r, cars, edge, drawing, settle, match):
    """Reject contradictions and verify the chronology of cloud measurements."""
    read = base.get_state_wrapper
    wall = edge is not None
    cables, home, aligned, edges = {}, {}, {}, {}
    for key, v in cars.items():
        raw = read(entity_id=v["plug_entity"], raw=True)
        stamp = vehicle_stamp(base, v, raw, now)
        if raw.get("state") not in ("on", "off") or not stamp:
            # A sleeping, last-disconnected car supplies no profile. Never infer a match by elimination.
            if raw.get("state") == "off" and sleeping_companion(base, now, v, raw, wall, drawing):
                cables[key], home[key], aligned[key], edges[key] = False, None, False, aware_seconds(raw["last_changed"])
                continue
            return Session("vehicle_data_unavailable", drawing=drawing)
        cables[key] = raw["state"] == "on"
        zone = read(entity_id=v["home_entity"], raw=True) or {}
        location = zone.get("state")
        seen = vehicle_stamp(base, v, zone, now)
        home[key] = None if location in (None, "unknown", "unavailable", "") or not seen else location == "home"
        if wall and seen and aware_seconds(seen) + match < edge:
            home[key] = None
        changed = aware_seconds(raw["last_changed"])
        edges[key] = changed
        if changed > now.timestamp() or now.timestamp() - changed < settle or aware_seconds(stamp) + 60 < changed:
            return Session("settling", drawing=drawing)
        if wall and aware_seconds(stamp) + 60 < edge:
            return Session("await_vehicle_refresh", drawing=drawing)
        aligned[key] = wall and abs(changed - edge) <= match and changed >= getattr(base, "last_off", 0)
    if drawing and (not cables["vw"] or home["vw"] is not True):
        return Session("granny_conflict", drawing=drawing)
    if not wall:
        if cables["audi"] and home["audi"] is True:
            return Session("cable_conflict", drawing=drawing)
        if cables["vw"] and (drawing or home["vw"] is True):
            return Session("vw_on_granny", granny="vw", drawing=drawing)
        return Session("vw_location_unknown" if cables["vw"] and home["vw"] is None else "unplugged", drawing=drawing)
    return assign_hypervolt(base, now, r, edge, drawing, cables, home, aligned, edges)


def assign_hypervolt(base, now, r, edge, drawing, cables, home, aligned, edges):
    """Choose at most one credible assignment for this pilot session."""
    read = base.get_state_wrapper
    startup = getattr(base, "started_time", None)
    # An optional existing selector is a confirmation for this insertion only.
    choice = "auto"
    if r.get("confirmation_entity"):
        confirm = read(entity_id=r["confirmation_entity"], raw=True)
        choice = str(confirm.get("state")).lower()
        if choice != "auto":
            if (
                choice not in cables
                or not fresh(confirm.get("last_changed"), now, 720)
                or aware_seconds(confirm["last_changed"]) <= max(edge, *edges.values(), startup.timestamp() if startup else 0, getattr(base, "confirmed_after", 0))
                or not cables[choice]
                or home[choice] is False
            ):
                return Session("check_confirmation", drawing=drawing)
    if cables["audi"] and home["audi"] is None:
        return Session("both_locations_uncertain" if cables["vw"] else "check_audi_session", drawing=drawing)
    if cables["audi"] and home["audi"]:
        # The Audi cannot use the granny. An unlocated second cable is not proof of a second local car.
        if choice == "vw":
            return Session("confirmation_conflict", drawing=drawing)
        if not (aligned["audi"] or choice == "audi"):
            return Session("check_audi_session", drawing=drawing)
        granny = "vw" if cables["vw"] and home["vw"] else None
        return Session("confirmed" if choice == "audi" else "inferred", "audi", granny, drawing, edge)
    if cables["vw"] and home["vw"] and not drawing and choice != "audi" and (aligned["vw"] or choice == "vw"):
        return Session("confirmed" if choice == "vw" else "inferred", "vw", None, False, edge)
    return Session("guest_or_ambiguous", drawing=drawing)


def resolve_safe(base, cfg, now):
    """Do not let an unavailable data source break the normal planner or reveal an entity in logs."""
    try:
        return resolve_session(base, cfg, now)
    except Exception:
        return Session("check_routing_inputs")


def known_ac(base, pos, before=None):
    """Conservatively bound future AC energy in the existing model, without creating any new slots."""
    windows = list(base.car_charging_slots[pos])
    now_slots = getattr(base, "car_charging_now_slots", [])
    if pos < len(now_slots):
        windows.extend(now_slots[pos])
    return sum(number(slot["kwh"], 0, 1000) for slot in windows if slot["end"] > base.minutes_now and (before is None or base.plan_local_stamp(slot["start"]).timestamp() < before))


def age_minutes(routing):
    """Maximum age of a corroborating physical meter reading."""
    return number(routing.get("meter_max_minutes", 20), 1, 120)


def wiring_issue(base, cfg, session, now):
    """Check mutually exclusive connector inputs before consulting active meters."""
    # Never take over another user's per-car fixed wiring, a manual tracker or a duplicated meter.
    r = cfg["routing"]
    now_sources = base.get_arg("car_charging_now", None, indirect=False)
    energy = base.get_arg("car_charging_energy", None, indirect=False)
    plugs = base.get_arg("car_charging_plugged", None, indirect=False)
    neutral = base.get_arg("car_charging_soc", None, indirect=False)
    if neutral != [0, 0] or any(isinstance(x, bool) for x in neutral) or any(base.car_charging_soc) or not isinstance(plugs, list) or len(plugs) != 2 or plugs[0] != r["hypervolt_plug"]:
        return "check_neutral_inputs"
    if len(plugs) > 1 and plugs[1] not in (None, False, ""):
        return "check_granny_plug"
    if not isinstance(now_sources, list) or len(now_sources) != 2 or not now_sources[0] or now_sources[1] != r["granny_power"] or now_sources[0] == now_sources[1]:
        return "check_power_wiring"
    if not isinstance(energy, list) or len(energy) != 2 or not all(energy) or len(set(energy + now_sources)) != 4:
        return "check_energy_wiring"
    if any(not isinstance(entity, str) or not entity.startswith("sensor.") for entity in energy + now_sources):
        return "check_meter_types"
    if len(set(e.strip().lower() for e in energy + now_sources)) != 4 or any(e != e.strip().lower() for e in energy + now_sources):
        return "check_energy_wiring"
    if r["hypervolt_activity"] in energy + now_sources:
        return "grid_is_not_vehicle_power"
    if hasattr(base, "components"):
        return meter_issue(base, session, now, r, now_sources, energy, plugs)
    return None


def meter_issue(base, session, now, r, now_sources, energy, plugs):
    """Validate active power and cumulative meters, permissions and uncapped slots."""
    if any(base.get_manual_api(k) for k in ("car_charging_now", "car_charging_energy", "car_charging_planned", "car_charging_rate", "car_charging_plugged")):
        return "manual_override"
    if base.get_arg("car_charging_planned", None, indirect=False) != plugs or any(getattr(base, "car_charging_manual_soc_energy", [])):
        return "check_planned_wiring"
    for index, entity in enumerate(now_sources + energy):
        raw = base.get_state_wrapper(entity_id=entity, raw=True)
        unit = raw.get("attributes", {}).get("unit_of_measurement")
        if index < 2:
            if unit not in ("W", "kW") or not fresh(raw.get("last_updated") or raw.get("last_changed"), now, number(r.get("meter_max_minutes", 20), 1, 120)):
                return "check_live_power"
            watts = number(raw.get("state"), 0, 50000) * (1000 if unit == "kW" else 1)
            if watts > 1.25 * 1000 * base.car_charging_rate[index] or bool(base.car_charging_now[index]) != (watts >= CAR_CHARGING_NOW_POWER_W):
                return "check_live_meter"
        else:
            if unit != "kWh":
                return "check_energy_units"
            number(raw.get("state"), 0, 1e8)
            if base.car_charging_now[index - 2] and not fresh(raw.get("last_updated") or raw.get("last_changed"), now, age_minutes(r)):
                return "stale_active_meter"
    if base.car_charging_slots[0] and not session.hypervolt:
        return "unassigned_dispatch"
    if getattr(base, "ev_bounded", False) or getattr(base, "ev_preparing", False):
        return None  # A validated profile supplies a physical limit before native slot construction.
    if any((base.car_charging_now[i] or base.car_charging_slots[i]) and (not base.car_charging_limit_model or base.car_charging_limit_model[i] != CAR_CHARGING_LIMIT_UNCAPPED) for i in range(2)):
        return "verify_uncapped_hold"
    return None


def energy_issue(base, pos, soc, size, limit, bounded):
    """Without target-aware slots, refuse excess demand rather than changing the supplier plan."""
    if bounded:
        return None
    if any(slot["kwh"] > base.car_charging_rate[pos] * (slot["end"] - slot["start"]) / 60 + 1e-8 for slot in base.car_charging_slots[pos]):
        return "scheduled_energy_exceeds_rate"
    stored = known_ac(base, pos) * number(base.car_charging_loss, 0.1, 1)
    if soc + stored > size + 1e-8:
        return "scheduled_energy_exceeds_capacity"
    if stored > max(0, limit - soc) + 1e-8:
        return "scheduled_energy_exceeds_target"
    return None


def model_inputs(base, cfg, session, now):
    """Stage private copies for the calculation alone, retaining all supplier load and hold semantics."""
    if not (session.hypervolt or session.granny) and session.reason != "unplugged":
        return session.reason, {}
    if base.num_cars != 2 or any(base.car_charging_manual_soc) or any(base.car_charging_plan_enable) or any(base.car_charging_exclusive):
        return "check_physical_positions", {}
    bounded = getattr(base, "ev_bounded", False)
    if (base.octopus_intelligent_consider_full and not bounded) or base.get_arg("octopus_charge_limit", None, indirect=False) or base.car_charging_slots[1]:
        return "check_supplier_targets", {}
    if any(base.get_manual_api(k) for k in ("car_charging_soc", "car_charging_limit", "car_charging_battery_size")):
        return "manual_override", {}
    issue = wiring_issue(base, cfg, session, now)
    if issue:
        return issue, {}
    if bool(base.car_charging_now[1]) != session.drawing or (base.car_charging_now[0] and not session.hypervolt):
        return "check_meter_agreement", {}
    profiles = {v["key"]: v for v in cfg["vehicles"]}
    # Check both configurations. Only read live targets for actual participants.
    for v in profiles.values():
        number(v["usable_kwh"], 1, 250)
        if abs(number(v["efficiency"], 0.5, 1) - base.car_charging_loss) > 1e-8 and (bounded or isinstance(v["limit_pct"], str)):
            return "check_charging_loss", {}
    number(cfg["ev_ac_kw"], 0.5, 22)
    number(cfg["offpeak_p"], 0, 1000)
    number(cfg.get("threshold_kwh", 1), 0.05, 100)
    number(cfg.get("assumed_home_ac_kw", 0), 0, 50)
    slot_power(cfg, 180, number(cfg["ev_ac_kw"], 0.5, 22))
    if not (session.hypervolt or session.granny):
        return session.reason, {}
    vectors = ("car_charging_soc", "car_charging_battery_size", "car_charging_limit", "car_charging_limit_model", "car_charging_soc_next")
    changes = {key: list(getattr(base, key)) if getattr(base, key, None) is not None else None for key in vectors}
    if bounded:
        changes["car_charging_limit_model"] = changes["car_charging_limit"][:]
    for pos, key in enumerate((session.hypervolt, session.granny)):
        if key is None:
            continue
        v = profiles[key]
        size = number(v["usable_kwh"], 1, 250)
        limit = size * vehicle_target(base, v, now) / 100
        soc = size * vehicle_soc(base, v, now) / 100
        issue = energy_issue(base, pos, soc, size, limit, bounded)
        if issue:
            return issue, {}
        changes["car_charging_battery_size"][pos] = size
        changes["car_charging_limit"][pos] = limit
        changes["car_charging_soc"][pos] = soc
        model = changes["car_charging_limit_model"]
        if model is not None and model[pos] != CAR_CHARGING_LIMIT_UNCAPPED:
            model[pos] = limit
    return "applied", changes


def can_reach_departures(trip, now, period, power, extra, earlier):
    """Test the available AC time once for each drive or credit, in order."""
    if period and extra + earlier > (aware_seconds(period["start"]) - now.timestamp()) * power / 3600 + 1e-8:
        return False
    if trip.get("events"):
        previous = now.timestamp()
        for event in trip["events"]:
            at = aware_seconds(event["at"])
            energy = event["kwh"] if event["kind"] == "charge" else 0
            if extra + float(energy) > (at - previous) * power / 3600 + 1e-8:
                return False
            previous = at
            extra = 0
    return True


def vehicle_case(base, profile, minutes, now, day, ev_kw, period=None):
    """Evaluate one alternative vehicle independently. Do not infer which one is connected."""
    item = {"vehicle": str(profile.get("name", "EV"))[:32]}
    try:
        size = number(profile["usable_kwh"], 1, 250)
        ceiling = vehicle_target(base, profile, now)
        efficiency = number(profile["efficiency"], 0.5, 1)
        needed = (period["ev_ac_kwh"] if period else ev_kw * minutes / 60) * efficiency
        item["room_kwh"] = round(needed, 2)
        item["room_pct"] = round(100 * needed / size, 2)
        if needed > size * ceiling / 100:
            return dict(item, status="session_exceeds_limit")
        item["session_start_ceiling_pct"] = math.floor(ceiling - 100 * needed / size)
        entity = profile.get("soc_entity")
        if not isinstance(entity, str) or not entity.startswith("sensor."):
            return dict(item, status="no_vehicle_sensor")
        try:
            soc = vehicle_soc(base, profile, now)
        except ValueError as exc:
            return dict(item, status=str(exc) if str(exc) in ("stale_soc", "check_soc_unit") else "check_vehicle_inputs")
        item["room_now_kwh"] = round(max(0, (ceiling - soc) * size / 100), 2)
        # A dated allowance is cumulative from this forecast to the proposed session.
        # Require explicit mobility inputs before recommending any deferral.
        trip = profile.get("dates", {}).get(day)
        if not trip or trip.get("available") is not True:
            return dict(item, status="confirm_availability_and_trips")
        drive = number(trip["driving_kwh"], 0, size)
        earlier = number(trip["earlier_charge_kwh"], 0, size)
        minimum = number(trip["minimum_tonight_pct"], 0, 100)
        reserve = number(trip["arrival_min_pct"], 0, 100)
        floor, maximum = trip_limits(trip, size, ceiling, needed, minimum, reserve, drive, earlier, now, period)
        power = number(trip.get("prior_ac_kw", ev_kw), 0, ev_kw) * efficiency
        extra = max(0, (floor - soc) * size / 100)
        if not can_reach_departures(trip, now, period, power, extra, earlier):
            return dict(item, status="prioritise_travel")
        if number(trip.get("required_kwh", size), 0, size) < needed:
            return dict(item, status="insufficient_genuine_charge_need")
        if needed > size * (ceiling - reserve) / 100 or math.floor(maximum) < floor:
            return dict(item, status="prioritise_travel")
        if needed + earlier - drive > (ceiling - soc) * size / 100 + 1e-8:
            return dict(item, status="insufficient_room_after_driving")
        if soc > math.floor(maximum):
            return dict(item, status="room_already_committed")
        if day == now.date().isoformat():
            return dict(item, status="same_day_check_range")
        item["max_tonight_pct"] = math.floor(maximum)
        item["min_tonight_pct"] = math.ceil(floor)
        item["optional_top_up_kwh"] = round(max(0, (math.floor(maximum) - soc) * size / 100), 2)
        status = "meet_trip_minimum" if soc < floor else "driving_creates_room" if drive >= needed + earlier else "room_available"
        return dict(item, status=status)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return dict(item, status="check_vehicle_inputs")


def expanded(series, stamps):
    """Restore only flat runs compressed by Predbat filtered_times, never extrapolate."""
    values = [series.get(t) for t in stamps]
    prev = None
    for i, value in enumerate(values):
        if value is None:
            continue
        if prev is not None and i > prev + 1 and value == values[prev]:
            values[prev + 1 : i] = [value] * (i - prev - 1)
        prev = i
    return values


def delta(left, right):
    """Read two consecutive meter totals, accounting for missing readings or resets."""
    if left is None or right is None:
        return None
    difference = number(right, 0, 1e8) - number(left, 0, 1e8)
    return max(0.0, difference) if difference >= -1e-8 else None


def scenario_import(amount, before, after, reserve, busy):
    """Isolate a reserve-bound import. An ambiguous import is kept separate."""
    if amount is None or before is None or after is None:
        return None
    before, after = number(before, 0, 1e4), number(after, 0, 1e4)
    if amount == 0:
        return 0.0
    if busy or after > reserve + 0.001 or after > before + 0.005:
        return None
    return amount


class Series(NamedTuple):
    """Bounded copy of signed five-minute grid kW and simultaneous battery kW and kWh."""

    origin: datetime
    scored: int
    grid: tuple
    battery: tuple
    soc: tuple


class Interval(NamedTuple):
    """One five-minute observation. Grid energy is AC and positive on import."""

    offset: int
    when: datetime
    short: float | None
    stress: float | None
    premium: float
    start: float
    end: float
    usable: bool
    grid: float
    battery: float
    cause: str
    favourable: float | None
    export_p: float
    projected_rate: bool
    low_end: float | None


def capture(base, pred, scored):
    """Only saved final predictions have dense per-step power. Keep no references to Prediction."""
    count = min(96 * 60, base.forecast_minutes) // STEP
    stamps = [(base.midnight_utc + timedelta(minutes=base.minutes_now + STEP * i)).strftime(TIME_FORMAT) for i in range(count)]
    return Series(base.now_utc, scored, tuple(pred.predict_grid_power.get(k) for k in stamps), tuple(pred.predict_battery_power.get(k) for k in stamps), tuple(pred.predict_soc_best.get(i * STEP) for i in range(count)))


def check_tariff(base, local, minute, cheap, rate, standard, tag):
    """Audit fixed and effective prices independently from cable identification."""
    daylight = 6 <= local.hour < 23
    if (abs(number(standard, -1e4, 1e4) - cheap) <= 0.05) == daylight or (not daylight and rate > cheap + 0.05):
        base.tariff_ev = "check_23_06_tariff"
    if daylight and rate <= cheap + 0.05 and not getattr(base, "io_adjusted", {}).get(minute) and tag not in ("free", "axle"):
        base.tariff_ev = "check_daytime_discount"


def busy_offsets(base, origin, length):
    """Exclude physical draws and planned positions on the elapsed-time axis."""
    windows = [(w["start"], w["end"]) for table in (base.car_charging_slots, getattr(base, "car_charging_now_slots", [])) for slots in table for w in slots]
    if getattr(base, "set_charge_window", False) and not getattr(base, "set_discharge_during_charge", False):
        windows.extend((w["start"], w["end"]) for w, limit in zip(base.charge_window_best, base.charge_limit_best) if limit > 0)
    if len(windows) > 512:
        raise ValueError("too many windows")
    busy_steps = set()
    for left, right in windows:
        busy_steps.update(range(max(0, (left - origin) // STEP * STEP), min(length, right - origin), STEP))
    return busy_steps


def exposure(series, i, busy, base, limit_kw):
    """Only a positive grid residual at reserve counts."""
    if not series or series.grid[i] is None:
        return None
    grid = max(0, number(series.grid[i], -1000, 1000))
    battery = number(series.battery[i], -1000, 1000)
    # Even at reserve a peak beyond the AC ceiling cannot be attributed to energy alone.
    return scenario_import(grid * HOURS, series.soc[i], series.soc[i + 1], base.reserve, busy or battery < -0.001 or grid + max(0, battery) * base.inverter_loss > limit_kw + 0.001)


def import_cause(paid, busy, start, end, battery, short):
    """Separate ambiguous flows from identifiable household exposure."""
    cause = "reserve"
    if not paid:
        cause = "discounted"
    elif busy:
        cause = "ev_or_hold"
    elif end > start + 0.005 or battery < -0.001:
        cause = "battery_charge"
    elif short is None:
        cause = "power_or_policy"
    return cause


def recorded_series(base, anchor, origin, offsets):
    """Read standalone cumulative records with no artificial extrapolation."""
    # Also support standalone recorded plans with cumulative meters, including filtered flat runs.
    stamps = [(anchor + timedelta(minutes=origin + t)).strftime(TIME_FORMAT) for t in offsets]
    normal = expanded(base.import_kwh_time_best, stamps)
    if not normal or normal[0] is None:
        raise ValueError("missing plan start")
    other = base.dashboard_values.get(base.prefix + ".best10_import_energy", {}).get("attributes", {}).get("results", {})
    low = expanded(other, stamps)
    soc, low_soc = base.predict_soc_best, getattr(base, "predict_soc_best10", {})
    return normal, low, soc, low_soc


def mark_gap(base, days, day, local):
    """A missing input invalidates the dependent trajectory, including the following night."""
    base.gaps_ev.update(d for d in days if d >= day + timedelta(days=int(local.hour >= 23)))


def verify_trajectory(base, traces, nominal, underlying):
    """All scenarios in a recommendation must describe the same issue and scoring horizon."""
    if not underlying or nominal.origin != base.now_utc or any(v.origin != nominal.origin or v.scored != nominal.scored for v in traces.values()):
        raise ValueError("unverified tariff or plan")
    base.scored_ev = min(nominal.scored, base.end_record)


def collect(base, cheap, limit_kw=math.inf):
    """Align saved plan flows to UK dates. Never reconstruct the plan from HA entities."""
    origin, anchor = base.minutes_now, base.midnight_utc
    now = base.plan_local_stamp(origin)
    length = min(int(base.forecast_minutes), 96 * 60)
    offsets = range(0, length, STEP)
    traces = getattr(base, "series_ev", {})
    nominal, adverse, favourable = (traces.get(k) for k in ("best", "best10", "best90"))
    underlying = getattr(base, "rate_import_no_io", None)
    if nominal:
        verify_trajectory(base, traces, nominal, underlying)
    else:
        normal, low, soc, low_soc = recorded_series(base, anchor, origin, offsets)
    days = {now.date() + timedelta(days=i): [] for i in range(4)}
    busy_steps = busy_offsets(base, origin, length)
    holds = getattr(base, "predict_car_hold_best", {})
    tags = getattr(base, "rate_import_replicated", {})
    export = getattr(base, "rate_export", {})
    base.tariff_ev = "verified_23_06" if underlying else "unverified"
    base.gaps_ev = set()

    base.refill_ev = {}
    base.uncertain_ev = set()

    for i, t in enumerate(offsets[:-1]):
        minute = origin + t
        local = base.plan_local_stamp(minute)
        day = local.date()
        if day not in days:
            break
        daylight = 6 <= local.hour < 23
        rate = base.rate_import.get(minute)
        if underlying:
            standard = underlying.get(minute)
            if standard is None or rate is None:
                mark_gap(base, days, day, local)
                continue
            check_tariff(base, local, minute, cheap, rate, standard, tags.get(minute))
        if rate is None:
            continue
        rate = number(rate, -1e4, 1e4)
        busy = bool(holds.get(t)) or t in busy_steps
        if nominal:
            if not adverse or any(None in (s.grid[i], s.battery[i], s.soc[i], s.soc[i + 1]) for s in (nominal, adverse)):
                mark_gap(base, days, day, local)
                continue
            grid = number(nominal.grid[i], -1000, 1000) * HOURS
            battery = number(nominal.battery[i], -1000, 1000) * HOURS
            kwh = max(0, grid)
            start, end = nominal.soc[i : i + 2]
            low_end = number(adverse.soc[i + 1], 0, base.soc_max + 0.01)
            short = exposure(nominal, i, busy, base, limit_kw)
            stress = exposure(adverse, i, busy, base, limit_kw)
            good = exposure(favourable, i, busy, base, limit_kw)
        else:
            kwh = delta(normal[i], normal[i + 1])
            grid, battery = kwh, 0
            start, end = soc.get(t), soc.get(t + STEP)
            low_amount = delta(low[i], low[i + 1])
            low_end = low_soc.get(t + STEP)
            if low_amount is None or low_end is None or low_soc.get(t) is None:
                mark_gap(base, days, day, local)
                continue
            short = scenario_import(kwh, start, end, base.reserve, busy)
            stress = scenario_import(low_amount, low_soc.get(t), low_end, base.reserve, busy)
            good = None
        if kwh is None or start is None or end is None:
            mark_gap(base, days, day, local)
            continue
        number(start, 0, base.soc_max + 0.01)
        number(end, 0, base.soc_max + 0.01)
        if tags.get(minute) in ("copy", "offset", "future") and not daylight:
            base.uncertain_ev.add(day if local.hour < 6 else day + timedelta(days=1))
        if not daylight:
            if local.hour < 6:
                base.refill_ev[day] = end
            continue
        paid = rate > cheap + 0.05
        cause = import_cause(paid, busy, start, end, battery, short)
        if not paid:
            short, stress, good = 0.0, 0.0, 0.0
        sell = number(export.get(minute, 0), -1000, 1000)
        replicated = tags.get(minute) in ("copy", "offset", "future")
        usable = paid and not busy and not getattr(base, "io_adjusted", {}).get(minute) and not tags.get(minute) in ("saving", "free", "axle")
        days[day].append(Interval(t, local, short, stress, max(0, rate - cheap), start, end, usable, grid, battery, cause, good, sell, replicated, low_end))
    return days


def slot_power(cfg, minutes, kw):
    """Integrate an optional measured five-minute AC taper from the start of a session."""
    curve = cfg.get("ev_power_steps_kw")
    if curve is None:
        return (kw,) * (minutes // STEP)
    if not isinstance(curve, list) or not curve or len(curve) > 36:
        raise ValueError("invalid power curve")
    return tuple(number(x, 0.1, kw) for x in curve[: minutes // STEP])


def trial(rows, base, cfg, ev_kw, candidates=None):
    """Solve a bounded incremental energy balance against the fixed final trajectory.

    Work backwards to cap additional stored energy by future room and useful
    discharge. Work forwards to value only actual withdrawals. This leaves
    nominal exports, existing dispatches and the terminal inventory unchanged.
    """
    target = sum(r.short or 0 for r in rows)
    if not target:
        return None
    limit = number(base.site_import_limit, 0, 100) * 60
    charge = min(number(cfg.get("assumed_home_ac_kw", 0), 0, 50), number(base.battery_rate_max_charge, 0, 100) * 60, number(base.inverter_limit, 0, 1e6) * 60)
    eta = number(base.inverter_loss, 0.1, 1)
    store, draw = eta * number(base.battery_loss, 0.1, 1), eta * number(base.battery_loss_discharge, 0.1, 1)
    discharge = min(number(base.battery_rate_max_discharge, 0, 100), base.inverter_limit) * STEP
    cap = [0.0] * (len(rows) + 1)
    use = [0.0] * len(rows)
    for j in reversed(range(len(rows))):
        r = rows[j]
        # No additional discharge into PV, a hold, a forced charge or an export.
        if r.usable and r.short and r.battery >= 0 and r.premium > float(cfg["offpeak_p"]) * (1 / (store * draw) - 1):
            use[j] = min(r.short, max(0, discharge - r.battery) * eta)
        cap[j] = min(max(0, base.soc_max - r.start), cap[j + 1] + use[j] / draw)
    trials = []
    for duration in range(30, 181, 30):
        power = slot_power(cfg, duration, ev_kw)
        width = duration // STEP
        if len(power) != width:
            break
        for begin in range(len(rows) - width + 1):
            stop = begin + width
            period = rows[begin:stop]
            if period[-1].offset - period[0].offset != duration - STEP or any(not r.usable or r.short is None or r.grid < 0 or abs(r.battery) > 0.001 or max(r.start, r.end) > base.reserve + 0.05 for r in period):
                continue
            available = 0.0
            direct = 0.0
            gain = 0.0
            for r, kw in zip(period, power):
                spare = limit - kw - r.grid / HOURS if limit else charge
                if spare < -1e-8:
                    break
                direct += r.short
                gain += r.short * r.premium
                available += max(0, min(charge, spare)) * HOURS * store
                available = min(available, max(0, base.soc_max - r.end))
            else:
                stored = min(available, cap[stop])
                offset = 0.0
                for j in range(stop, len(rows)):
                    if stored < 1e-8:
                        break
                    used = min(stored * draw, use[j])
                    offset += used
                    gain += used * (rows[j].premium + float(cfg["offpeak_p"]) * (1 - 1 / (store * draw)))
                    stored -= used / draw
                if stored > 0.0001 or gain <= 0:
                    continue
                trials.append((round(direct + offset, 6), duration, round(gain, 4), begin, direct, offset, sum(power) * HOURS))
        if trials and max(x[0] for x in trials) >= target - 0.005:
            break
    return rank_trials(rows, trials, target, candidates)


def rank_trials(rows, trials, target, candidates):
    """Prefer the shortest near-complete trial and keep alternatives local to this evaluation."""
    if not trials:
        return None
    trials.sort(key=lambda x: (x[0], -x[1], x[2], x[3]), reverse=True)
    if candidates is not None:
        candidates.extend(trials)
    return describe_period(rows, trials, trials[0], target)


def describe_period(rows, trials, selected, target):
    """Describe one household opportunity and the effect of losing or moving it."""
    covered, duration, gain, begin, direct, offset, energy = selected
    equivalent = [x for x in trials if x[0] >= covered - 0.005 and x[1] == duration]
    shorter = max((x[0] for x in trials if x[1] < duration), default=0.0)
    later = max((x[0] for x in trials if x[1] == duration and x[3] == begin + 6), default=0.0)
    return dict(
        start=rows[begin].when.isoformat(),
        minutes=duration,
        latest_start=rows[max(x[3] for x in equivalent)].when.isoformat(),
        direct_kwh=round(direct, 3),
        refill_offset_kwh=round(offset, 3),
        remaining_kwh=round(max(0, target - covered), 3),
        avoided_kwh=round(covered, 3),
        net_p=round(gain, 2),
        ev_ac_kwh=round(energy, 6),
        shorter_best_kwh=round(shorter, 3),
        later_30m_kwh=round(later, 3),
        withdrawn_kwh=0,
    )


def summarise(day, rows, base, threshold, now):
    """Count a reserve hit only when there is actual expensive residual import."""
    clock = now.hour * 60 + now.minute
    expected = max(0, 1380 - (max(360, clock) if day == now.date() else 360))
    minutes = len(rows) * STEP
    complete = minutes == expected and day not in base.gaps_ev
    short = math.fsum(r.short or 0 for r in rows)
    adverse = math.fsum(r.stress or 0 for r in rows)
    unknown = sum(STEP for r in rows if r.short is None)
    low_complete = complete and all(r.stress is not None for r in rows)
    active = getattr(base, "scored_ev", base.end_record)
    beyond = any(r.offset + STEP > active for r in rows)
    if not expected:
        risk = "finished"
    elif beyond:
        risk = "projection_only"
    elif unknown or not complete or not low_complete:
        risk = "unknown"
    elif short >= threshold - 1e-9:  # Floating-point tolerance only, never compare rounded display values.
        risk = "high"
    elif adverse >= threshold - 1e-9:
        risk = "watch"
    else:
        risk = "low"
    causes = {}
    for r in rows:
        if r.grid > 0:
            causes[r.cause] = causes.get(r.cause, 0) + r.grid
    first = next((r for r in rows if r.short), None)
    projected = any(r.projected_rate for r in rows) or day in base.uncertain_ev
    return dict(
        date=day.isoformat(),
        risk=risk,
        coverage="full" if complete else "partial" if minutes else "unavailable",
        confidence="limited" if low_complete and not beyond and not unknown and not projected else "insufficient",
        observed_minutes=minutes,
        required_minutes=expected,
        ambiguous_minutes=unknown,
        beyond_plan=beyond,
        active_minutes=sum(STEP for r in rows if r.offset + STEP <= active),
        estimated_tariff=projected,
        shortfall_kwh=round(short, 3) if complete and not unknown and minutes else None,
        low_solar_kwh=round(adverse, 3) if minutes and low_complete else None,
        favourable_kwh=round(sum(r.favourable for r in rows), 2) if minutes and complete and all(r.favourable is not None for r in rows) else None,
        grid_import_kwh={k: round(v, 3) for k, v in causes.items()},
        grid_export_kwh=round(sum(max(0, -r.grid) for r in rows), 3),
        gross_premium_p=round(sum((r.short or 0) * r.premium for r in rows), 1) if minutes else None,
        standard_cost_p=round(sum((r.short or 0) * base.rate_import[base.minutes_now + r.offset] for r in rows), 1) if minutes else None,
        first_shortfall=first.when.isoformat() if first else None,
        min_soc_pct=round(100 * min(min(r.start, r.end) for r in rows) / base.soc_max, 1) if rows else None,
        morning_kwh=base.refill_ev.get(day),
    )


def trip_limits(trip, size, ceiling, needed, minimum, reserve, drive, earlier, now, period):
    """Intersect charge and reserve limits at each ordered event, including departure."""
    floor = minimum
    upper = ceiling
    events = trip.get("events")
    if period and ("from" in trip or "until" in trip):
        start = aware_seconds(period["start"])
        if not aware_seconds(trip["from"]) <= start or start + 60 * period["minutes"] > aware_seconds(trip["until"]):
            raise ValueError("not available")
    if events is None:
        # Unknown order: survive all driving first and all charging first.
        floor = max(floor, reserve + 100 * drive / size)
        upper = min(upper, ceiling - 100 * earlier / size)
    else:
        if not isinstance(events, list) or len(events) > 32 or not period:
            raise ValueError("bad event list")
        mileage = added = 0.0
        last = now.timestamp()
        for event in events:
            when = aware_seconds(event["at"])
            if not last < when < aware_seconds(period["start"]):
                raise ValueError("bad event order")
            last = when
            amount = number(event["kwh"], 0, size)
            if event["kind"] == "drive":
                mileage += amount
            elif event["kind"] == "charge":
                added += amount
            else:
                raise ValueError("unknown event")
            delta = (mileage - added) * 100 / size
            floor = max(floor, number(event.get("reserve_pct", reserve), 0, 100) + delta)
            upper = min(upper, ceiling + delta)
        if abs(mileage - drive) > 0.001 or abs(added - earlier) > 0.001:
            raise ValueError("totals disagree")
    return max(floor, reserve + (drive - earlier) * 100 / size), min(upper, ceiling - (needed + earlier - drive) * 100 / size)


def evaluate_vehicles(base, cfg, profiles, period, now, day, ev_kw):
    """Check future availability separately from today's pilot and existing reserved energy."""
    options = []
    session = resolve_safe(base, cfg, now) if "routing" in cfg else None
    for profile in profiles:
        item = vehicle_case(base, profile, period["minutes"], now, day, ev_kw, period)
        dated = profile.get("dates", {}).get(day, {})
        if session:
            key = profile.get("key")
            connection = "hypervolt" if session.hypervolt == key else "granny" if session.granny == key else "unconfirmed"
            item["connection"] = connection
            problem = None
            if session.reason not in ("confirmed", "inferred", "unplugged", "vw_on_granny"):
                problem = "check_assignment"
            elif connection == "granny" and (dated.get("switch_to_hypervolt") is not True or (session.drawing and not dated.get("earlier_charge_kwh"))):
                problem = "confirm_granny_energy_and_switch"
            elif connection != "unconfirmed" and "max_tonight_pct" in item:
                already = known_ac(base, int(connection == "granny"), aware_seconds(period["start"])) * float(profile["efficiency"])
                if already > float(dated["earlier_charge_kwh"]) + 0.005:
                    problem = "include_existing_charge_in_trip"
            if connection == "granny":
                item["requires_reconnection"] = True
            if problem:
                withhold(item, problem)
        options.append(item)
    return options


def withhold(item, reason):
    """Never leave a usable limit attached to a rejected proposal."""
    for key in ("min_tonight_pct", "max_tonight_pct", "optional_top_up_kwh"):
        item.pop(key, None)
    item["status"] = reason


def tomorrow_coverage(day, rows, active, reserve):
    """Separate scored household imports from projections. Require the whole evening for a reserve margin."""
    scored = [r for r in rows if r.offset + STEP <= active]
    evening = [r for r in scored if r.when.hour >= 16]
    complete = day["coverage"] == "full"
    known = complete and scored and all(r.short is not None for r in scored)
    full_evening = complete and len(evening) * STEP == 7 * 60
    day.update(
        scored_shortfall_kwh=round(math.fsum(r.short for r in scored), 3) if known else None,
        soc_16_kwh=round(evening[0].start, 3) if complete and evening else None,
        soc_23_kwh=round(evening[-1].end, 3) if full_evening else None,
        evening_above_reserve_kwh=round(min(min(r.start, r.end) for r in evening) - reserve, 3) if full_evening else None,
    )


def household_inputs(base, now, rows):
    """Check the selected household load, including EV exclusions, without requiring a vehicle."""
    meters = base.get_arg("car_charging_energy", None, indirect=False)
    if hasattr(base, "components") and getattr(base, "car_energy_reported_load", False) and getattr(base, "num_cars", 0):
        if not meters or not base.car_charging_hold:
            return "check_energy_wiring"
        meters = [meters] if isinstance(meters, str) else meters
        if len(meters) != base.num_cars or len({name.strip().lower() for name in meters}) != len(meters):
            return "check_energy_wiring"
        powers = base.get_arg("car_charging_now", None, indirect=False)
        readings = getattr(base, "car_charging_now_state", base.car_charging_now)
        limit = age_minutes(base.args["ev_headroom_advice"].get("routing", {}))
        if len(set(powers)) != len(meters):
            return "check_power_wiring"
        for i, name in enumerate(meters):
            raw = base.get_state_wrapper(entity_id=name)
            if raw.get("attributes", {}).get("unit_of_measurement") != "kWh":
                return "check_energy_units"
            number(raw.get("state"), 0, 1e8)
            power = base.get_state_wrapper(entity_id=powers[i])
            measured = watts(power)
            active = measured >= CAR_CHARGING_NOW_POWER_W
            if readings[i] != active or base.car_charging_now[i] != active or measured > 1250 * base.car_charging_rate[i]:
                return "check_live_meter"
            # A stationary cumulative meter may legitimately predate a fresh idle power reading.
            for reading in (power, raw) if active else (power,):
                stamp = reading.get("last_updated") or reading.get("last_changed")
                if not fresh(stamp, now, limit):
                    return "stale_active_meter"
                base.meter_expiry = min(getattr(base, "meter_expiry", math.inf), aware_seconds(stamp) + limit * 60)
    if not base.get_arg("load_ml_source", False):
        return None
    if not base.get_arg("load_ml_enable", False):
        return "invalid_load_ml"
    return load_issue(base, now, rows)


def load_issue(base, now, rows):
    """Only trust the selected, active native LoadML publication through the assessed day."""
    if not rows:
        return None
    raw = base.get_state_wrapper(entity_id="sensor." + base.prefix + "_load_ml_forecast")
    values = raw.get("attributes", {}).get("results")
    if hasattr(base, "ml_publication") and base.ml_publication != ("active", values):
        return "changed_load_ml"
    if raw.get("state") != "active" or not isinstance(values, dict) or not values or not getattr(base, "load_forecast_only", False):
        return "invalid_load_ml"
    # Published cumulative five-minute values reset at midnight. Validate
    # elapsed-time coverage, including the night feeding tomorrow's battery.
    times = {aware_seconds(stamp): value for stamp, value in values.items()}
    if len(times) != len(values):
        return "invalid_load_ml"
    first = min(times)
    if not 0 <= now.timestamp() - first < (30 + STEP) * 60:
        return "stale_load_ml"
    base.ml_expiry = datetime.fromtimestamp(first + (30 + STEP) * 60, UTC)
    start = int(base.now_utc.timestamp())
    stop = int(rows[-1].when.timestamp()) + STEP * 60
    # Fetch puts the actual converted ML input first, before any extra loads.
    # The 22:55 increment needs BOTH cumulative endpoints, including 23:00.
    fetched = getattr(base, "load_forecast_array", None)
    if hasattr(base, "components") and not fetched:
        return "missing_load_ml_input"
    previous = 0
    for t in range(start, stop + 1, STEP * 60):
        if t not in times:
            return "incomplete_load_ml"
        value = number(times[t], 0, 1e8)
        minute = base.minutes_now + (t - start) // 60
        if value < previous and minute % 1440:
            return "invalid_load_ml"
        if fetched and not math.isclose(value, number(fetched[0].get(minute), 0, 1e8), abs_tol=0.0001):
            return "changed_load_ml"
        previous = value
    return None


def cheap_periods(base, rows):
    """Group adjacent effective discounted intervals already priced into tomorrow's plan."""
    periods = []
    for row in rows:
        if row.cause != "discounted":
            continue
        m = base.minutes_now + row.offset
        source = "edf" if getattr(base, "io_adjusted", {}).get(m) else getattr(base, "rate_import_replicated", {}).get(m)
        start = row.when.isoformat()
        if not periods or periods[-1]["end"] != start or periods[-1]["source"] != source:
            periods.append(dict(start=start, source=source))
        periods[-1]["end"] = base.plan_local_stamp(m + STEP).isoformat()
    return periods


def export_bound(base, rows, low):
    """Upper bound on later paid imports that earlier battery exports might explain, excluding PV surplus."""
    series = base.series_ev.get("best10" if low else "best")
    if not series:
        return 0.0  # Standalone cumulative records have no signed battery/export vector.
    available = offset = 0.0
    paid = {r.offset: r.stress if low else r.short for r in rows}
    for i in range(rows[-1].offset // STEP + 1):
        # Export and import are mutually exclusive within a captured net grid step.
        if series.grid[i] < 0 and series.battery[i] > 0:
            available += min(-series.grid[i], series.battery[i] * base.inverter_loss) * HOURS
        used = min(available, paid.get(i * STEP) or 0.0)
        offset += used
        available = min(available - used, max(0, base.soc_max - series.soc[i + 1]) * base.inverter_loss * base.battery_loss_discharge)
    return offset


def tomorrow_summary(base, day, rows, threshold, info):
    """Explain household need only, without choosing a vehicle or trying a hypothetical slot."""
    if day["coverage"] != "full" or day["active_minutes"] != 1020 or len(rows) != 204 or any(r.when.hour * 60 + r.when.minute != 360 + STEP * i for i, r in enumerate(rows)):
        info["summary"] = f"Tomorrow — {day['active_minutes']}/1020 minutes scored. Recheck after the next planning update."
        return "incomplete_forecast"
    if day["estimated_tariff"]:
        return "estimated_tariff"
    partial = day["risk"] == "unknown"
    low = day["risk"] == "watch"
    amount = math.fsum(r.stress if low else (r.short or 0) for r in rows)
    bound = export_bound(base, rows, low) if day["risk"] != "low" else 0.0
    if partial:
        # Give ambiguous intervals no credit. Even after earlier exports
        # the independently identified normal deficit must be material.
        if amount - bound <= threshold + 1e-9:
            return "uncertain_import"
        for r in rows:
            for name, energy in (("best", r.short), ("best10", r.stress)):
                if energy is not None:
                    continue
                series = base.series_ev.get(name)
                if not series or not r.usable:
                    return "uncertain_import"
                # At reserve exposure already excludes peaks. Above reserve
                # PV can share the inverter ceiling with battery discharge.
                # Holds, charging and inconsistent flows remain unresolved.
                i = r.offset // STEP
                start, end = series.soc[i : i + 2]
                if series.battery[i] < 0 or end > start or (end > base.reserve + 0.001 and (series.battery[i] == 0 or end == start)):
                    return "uncertain_import"
        day.update(risk="high", shortfall_kwh=round(amount, 3), scored_shortfall_kwh=round(amount, 3))
    evening = min(min(r.start, r.end) for r in rows if r.when.hour >= 16)
    for key, energy in (("soc_06", rows[0].start), ("soc_16", day["soc_16_kwh"]), ("soc_23", rows[-1].end), ("min_evening_soc", evening), ("low_solar_soc_23", rows[-1].low_end)):
        info[key + "_kwh"] = round(energy, 3)
        info[key + "_pct"] = round(100 * energy / base.soc_max, 1)
    hit = next((r.when for r in rows if r.start <= base.reserve + 0.001), None)
    if not hit and rows[-1].end <= base.reserve + 0.001:
        hit = base.plan_local_stamp(base.minutes_now + rows[-1].offset + STEP)
    info.update(first_reserve=hit.isoformat() if hit else None, shortfall_kwh=day["shortfall_kwh"], low_solar_kwh=day["low_solar_kwh"], confirmed_cheap_periods=cheap_periods(base, rows))
    if day["risk"] == "low":
        info["summary"] = f"Tomorrow — no additional EDF slot needed. Battery at 23:00 {info['soc_23_pct']:g}%, lower solar {info['low_solar_soc_23_pct']:g}%. No material full-price household shortfall expected."
        return "green"
    info["prior_export_offset_bound_kwh"] = round(bound, 3)
    if bound > 0 and amount - bound < threshold - 1e-9:
        info["summary"] = f"Tomorrow — review earlier battery exports first. They could explain up to {bound:.2f} kWh of the {'lower-solar ' if low else ''}shortfall."
        return "review_export_first"
    if low:
        message = "Tomorrow — an additional EDF slot may be useful if solar generation is lower than forecast."
    else:
        message = "Tomorrow — an additional EDF slot is recommended."
        if hit:
            message += f" Battery expected at reserve by {hit:%H:%M}."
    info["summary"] = message + f" Estimated full-price household imports {amount:.2f} kWh."
    if partial:
        info["summary"] += " Power-limited and ambiguous imports excluded."
    if bound > 0:
        info["summary"] += " Earlier battery exports contribute to this risk."
    return "amber" if low else "red"


def assess(base, cfg, now):
    """Use only tomorrow in the final unchanged household plan."""
    if str(base.local_tz) != "Europe/London":
        return "check_local_timezone", {}
    if not base.plan_valid or not base.calculate_best or base.update_pending or not base.plan_last_updated:
        return "no_valid_plan", {}
    if not fresh(base.plan_last_updated.isoformat(), now, max(15, 2 * base.calculate_plan_every)):
        return "stale_plan", {}
    cheap = number(cfg["offpeak_p"], 0, 1000)
    threshold = number(cfg.get("threshold_kwh", 1), 0.05, 100)
    number(base.soc_max, 0.1, 1000)
    number(base.reserve, 0, base.soc_max)
    start = base.plan_local_stamp(base.minutes_now)
    if start.utcoffset() != now.utcoffset() or not fresh(start.isoformat(), now, 10):
        return "check_plan_clock", {}
    issue = binding_warning(base, now, cfg, household=True)
    if issue:
        return issue, {"plan_time": base.plan_last_updated.isoformat()}
    # Only the household verdict requires the entire import to be energy-limited.
    # Legacy offline replay accounts separately for the discharge ceiling.
    limit_kw = min(base.inverter_limit, base.battery_rate_max_discharge * getattr(base, "battery_rate_max_scaling_discharge", 1)) * 60 * base.inverter_loss
    days = collect(base, cheap, limit_kw)
    reports = [summarise(d, rows, base, threshold, start) for d, rows in days.items()]
    active = getattr(base, "scored_ev", base.end_record)
    target = start.date() + timedelta(days=1)
    rows, day = days[target], reports[1]
    tomorrow_coverage(day, rows, active, base.reserve)
    info = dict(
        days=reports,
        basis="Final household plan. EDF decides availability and settlement.",
        plan_time=base.plan_last_updated.isoformat(),
        plan_version=getattr(base, "plan_version", None),
        tomorrow=target.isoformat(),
        coverage=day["coverage"],
        forecast_daytime_minutes=day["observed_minutes"],
        scored_daytime_minutes=day["active_minutes"],
        required_minutes=day["required_minutes"],
        underlying=base.tariff_ev,
        scored_minutes=active,
        scored_until=base.plan_local_stamp(base.minutes_now + active).isoformat(),
        forecast_minutes=base.forecast_minutes,
        threshold_kwh=threshold,
        reserve_kwh=base.reserve,
        reserve_pct=round(base.reserve * 100 / base.soc_max, 1),
    )
    if base.tariff_ev.startswith("check_"):
        return base.tariff_ev, info
    try:
        issue = household_inputs(base, now, rows)
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError):
        issue = "invalid_household_inputs"
    if issue:
        return issue, {"plan_time": info["plan_time"], "tomorrow": info["tomorrow"]}
    return tomorrow_summary(base, day, rows, threshold, info), info


def profile_key(base, session, changes):
    """Invalidate a restored plan, a new plug session or a changed physical profile before reuse."""
    # For native unbounded slots the planner owns dispatch ageing. Only compare the physical profile.
    records = ()
    if base.ev_bounded:
        records = tuple((row["start"], row["end"], row["charge_in_kwh"], row.get("source"), row.get("location")) for row in base.octopus_slots_planned[0])
    return (session, records, tuple(changes["car_charging_soc"]), tuple(changes["car_charging_limit"]), tuple(changes["car_charging_battery_size"]), tuple(base.car_charging_rate), base.car_charging_loss)


def prediction_slots(slots, now):
    """Integrate partial dispatches into native five-minute steps without adding a full step at either edge."""
    bins = {}
    for slot in slots:
        start, end = slot["start"], slot["end"]
        if end <= start or not slot["kwh"]:
            continue
        for minute in range(max(now, start - start % STEP), end, STEP):
            overlap = min(end, minute + STEP) - max(start, minute)
            energy = slot["kwh"] * overlap / (end - start)
            part = bins.setdefault(minute, dict(slot, start=minute, end=minute + STEP, kwh=0.0, cost=0.0))
            part["kwh"] += energy
            part["cost"] += energy * slot.get("average", 0)
    # Keep long flat periods compact for the optimiser. Do not round fractional kWh.
    result = []
    for minute in sorted(bins):
        part = bins[minute]
        if result:
            last = result[-1]
            if last["end"] == part["start"] and last.get("octopus") == part.get("octopus") and last.get("average") == part.get("average") and abs(last["kwh"] * STEP - part["kwh"] * (last["end"] - last["start"])) < 1e-9:
                last["end"] = part["end"]
                last["kwh"] += part["kwh"]
                last["cost"] += part["cost"]
                continue
        result.append(part)
    return result


def model_slots(base, changes):
    """Credit a measured interval once. Its overlap with the next dispatch belongs to that dispatch."""
    scheduled, current = [], []
    for pos, slots in enumerate(base.car_charging_slots):
        measured = base.car_charging_now_slots[pos]
        if not base.ev_bounded and not (measured and slots) and all(slot["start"] % STEP == slot["end"] % STEP == 0 for slot in slots):
            current.append(measured)
            scheduled.append(slots)
            continue
        if measured and slots:
            start = min(slot["start"] for slot in slots)
            stop = min(start, measured[0]["end"])
            if stop > base.minutes_now:
                energy = (stop - base.minutes_now) * base.car_charging_rate[pos] / 60
                measured = [dict(measured[0], end=stop, kwh=energy)]
        parts = prediction_slots(measured + slots, base.minutes_now)
        current.append([part for part in parts if not part.get("octopus")])
        scheduled.append([part for part in parts if part.get("octopus")])
    changes.update(car_charging_slots=scheduled, car_charging_now_slots=current)


class EVHeadroomPlugin:
    """Advice with an optional forecast input step. EDF owns the Hypervolt schedule."""

    def __init__(self, base):
        """No state is persisted or reused as a vehicle assignment."""
        self.base = base
        self.cycle_started = None
        self.ml_publication = None
        self.model = (None, None, "not_run")
        self.traces = {}
        self.historical = False
        self.open = False
        self.account = None
        self.source_key = None
        self.confirmed_after = 0
        self.last_off = 0
        self.source_issue = None
        self.prepared = None
        self.dispatch_session = None
        self.dispatch_issue = None
        self.last_profile = None

    def register_hooks(self, system):
        """Subscribe once. Every hook also verifies literal opt-in on entry."""
        system.register_hook("on_ev_cycle", self.cycle)
        system.register_hook("on_ev_refused", self.refused)
        system.register_hook("on_ev_snapshot_start", self.start)
        system.register_hook("on_ev_series", self.series)
        system.register_hook("on_plan_executed", self.after_plan)
        system.register_hook("on_ev_dispatch", self.prepare_dispatch)
        system.register_hook("on_ev_plan_inputs", self.before_plan)

    def cycle(self, historical):
        """Discard all previous candidate data, including on a refused early plan."""
        self.cycle_started = monotonic()
        self.historical = historical
        if historical or self.base.args.get("ev_vehicle_model_enable") is not True:
            self.last_profile = None
        self.base._ev_dispatch_meter = None
        self.prepared = None
        self.dispatch_session = None
        self.dispatch_issue = None
        self.traces.clear()
        self.model = (None, None, "not_run")
        self.open = False
        self.source_issue = None

    def start(self):
        """A late calculation replaces all three scenarios together."""
        self.traces.clear()
        self.model = (None, None, "not_run")
        self.open = False
        b = self.base
        if self.historical or b.args.get("ev_headroom_advice_enable") is not True or not operational(b):
            return
        self.open = True
        # Advice-only does not consult telemetry before planning.
        self.source_issue = None
        cfg = b.args.get("ev_headroom_advice")
        if not isinstance(cfg, dict):
            self.source_issue = "check_configuration"
            self.open = False
            return
        self.source_key = (str(b.args.get("octopus_intelligent_slot")), b.args.get("kraken_provider"), cfg.get("device_id"))
        self.ml_publication = None
        if b.get_arg("load_ml_source", False):
            try:
                raw = Snapshot(b).get_state_wrapper("sensor." + b.prefix + "_load_ml_forecast")
                self.ml_publication = (raw.get("state"), dict(raw["attributes"]["results"]))
            except (KeyError, TypeError, AttributeError, ValueError):
                self.ml_publication = (None, {})

    def snapshot(self):
        """Bind a manual confirmation to the current supplier account and this insertion."""
        b = Snapshot(self.base)
        # Advice alone can validate a quiet plan but cannot retroactively change tariff assumptions.
        idle = b.args.get("ev_vehicle_model_enable") is not True and not any(getattr(b, "car_charging_now", [])) and not any(b.car_charging_slots) and not any(getattr(b, "car_charging_now_slots", []))
        b.ev_bounded = getattr(b, "octopus_intelligent_consider_full", False) and (self.prepared is not None or (idle and getattr(b, "octopus_slots_planned", {}).get(0) == []))
        cfg = b.args.get("ev_headroom_advice", {})
        entities = b.get_arg("octopus_intelligent_slot", indirect=False)
        account = (str(entities), b.args.get("kraken_provider"), cfg.get("device_id"))
        if self.account is not None and account != self.account:
            self.confirmed_after = b.now_utc_real.timestamp()
        if self.source_key is not None and self.source_key != account:
            self.source_issue = "supplier_changed_during_plan"
        self.account = account
        pilot = cfg.get("routing", {}).get("hypervolt_plug")
        if pilot:
            raw = b.get_state_wrapper(entity_id=pilot)
            if raw.get("state") == "off":
                self.last_off = max(self.last_off, aware_seconds(raw["last_changed"]))
                self.confirmed_after = max(self.confirmed_after, self.last_off)
        b.confirmed_after = self.confirmed_after
        b.last_off = self.last_off
        return b

    def series(self, scenario, prediction, scored_minutes):
        """Accept only published best runs while the current calculation is open."""
        b = self.base
        if self.open and not self.source_issue and b.args.get("ev_headroom_advice_enable") is True and scenario in ("best10", "best90", "best"):
            try:
                self.traces[scenario] = capture(b, prediction, scored_minutes)
            except Exception:
                self.source_issue = "missing_plan_series"
        if scenario == "best":
            self.open = False

    def clear_soc(self):
        """Expire existing connector displays if a failed or changed plan invalidates a private assignment."""
        b = self.base
        if b.args.get("ev_vehicle_model_enable") is not True:
            return
        for name in (".car_soc", ".car_soc_best"):
            for postfix in ("", "_1"):
                entity = b.prefix + name + postfix
                old = getattr(b, "dashboard_values", {}).get(entity)
                if old is None and hasattr(b, "components"):
                    old = (b.get_state_wrapper() or {}).get(entity)
                if old and old.get("state") != "unknown":
                    b.dashboard_item(entity, state="unknown", attributes={"reason": "unverified_vehicle"})

    def refused(self):
        """Revoke all previous advice immediately on a failed live refresh."""
        self.last_profile = None
        b = self.base
        self.traces.clear()
        if self.historical or b.args.get("ev_headroom_advice_enable") is not True:
            return
        self.open = False
        self.clear_soc()
        now = b.now_utc_real.isoformat()
        attrs = dict(issued=now, valid_until=now, recommendation="unknown", reason="expired", summary="Plan failed or was refused. Recheck after the next planning update.")
        b.dashboard_item("sensor." + b.prefix + "_ev_headroom_advice", state="unknown", attributes=attrs)

    def prepare_dispatch(self, inputs, configured_rate=None):
        """Resolve the physical position before the native decoder builds slots and surplus prices."""
        b = self.base
        if self.historical or b.args.get("ev_headroom_advice_enable") is not True or b.args.get("ev_vehicle_model_enable") is not True or not operational(b):
            return
        self.prepared = None
        self.dispatch_session = None
        self.dispatch_issue = "check_vehicle_inputs"
        try:
            base = self.snapshot()
            base.ev_bounded = b.octopus_intelligent_consider_full
            base.ev_preparing = True
            cfg = base.args["ev_headroom_advice"]
            now = b.now_utc_real
            issue = binding_warning(base, now, cfg, check_prices=False)
            if issue:
                self.dispatch_issue = issue
                return
            session = resolve_safe(base, cfg, now)
            if configured_rate is not None and abs(number(configured_rate, 0.5, 22) - float(cfg["ev_ac_kw"])) > 0.01:
                self.dispatch_issue = "check_live_meter"
                return
            if not base.ev_bounded:
                self.dispatch_session = session
                # Native slots remain unchanged. Only separate evidence from the two physical power meters.
                self.dispatch_issue = None
                if session.reason in ("inferred", "confirmed", "vw_on_granny", "unplugged") and not wiring_issue(base, cfg, session, now):
                    b._ev_dispatch_meter = base.get_arg("car_charging_now", None, indirect=False)[0]
                return
            reason, changes = model_inputs(base, cfg, session, now)
            if reason not in ("applied", "unplugged"):
                self.dispatch_issue = reason
                return
            b._ev_dispatch_meter = base.get_arg("car_charging_now", None, indirect=False)[0]
            if not session.hypervolt and base.octopus_slots_planned[0]:
                self.dispatch_issue = "unassigned_dispatch"
                return
            if abs(number(base.car_charging_rate[0], 0.5, 22) - float(cfg["ev_ac_kw"])) > 0.01:
                self.dispatch_issue = "check_live_meter"
                return
            self.prepared = profile_key(base, session, changes) if changes else (session,)
            if session.hypervolt:
                inputs[0] = dict(vehicle=(changes["car_charging_soc"][0], changes["car_charging_limit"][0], base.car_charging_rate[0]))
            self.dispatch_issue = None
        except (KeyError, ValueError, TypeError, AttributeError, IndexError, OverflowError):
            self.dispatch_issue = "check_vehicle_inputs"

    def before_plan(self, scope):
        """Substitute validated private vectors together, unwind before execution even on a failed plan."""
        b = self.base
        if self.historical or b.args.get("ev_headroom_advice_enable") is not True or b.args.get("ev_vehicle_model_enable") is not True:
            return
        now = b.now_utc_real
        self.model = (now, None, "inputs_unavailable")
        # A neutral connector is an energy input, never a vehicle SoC. Restrict publication to this calculation.
        if "_ev_unassigned" in vars(b):
            scope.callback(setattr, b, "_ev_unassigned", b._ev_unassigned)
        else:
            scope.callback(vars(b).pop, "_ev_unassigned", None)
        b._ev_unassigned = (0, 1)
        # A prepared tariff must never be optimised with a different or missing vehicle.
        scope.ev_abort = self.prepared is not None
        try:
            base = self.snapshot()
            if not operational(base):
                return
            cfg = base.args["ev_headroom_advice"]
            previous = self.last_profile
            self.last_profile = None
            scope.ev_recompute = previous is not None
            issue = self.dispatch_issue or self.source_issue or binding_warning(base, now, cfg, check_prices=False)
            if issue:
                self.confirmed_after = now.timestamp()
                self.model = (now, None, issue)
                return
            session = resolve_safe(base, cfg, now)
            if self.dispatch_session is not None and self.dispatch_session != session:
                self.source_issue = "vehicle_changed_since_fetch"
                return
            reason, changes = model_inputs(base, cfg, session, now)
            if self.prepared is not None:
                key = profile_key(base, session, changes) if changes else (session,)
                if not base.ev_bounded or self.prepared != key or reason not in ("applied", "unplugged"):
                    self.source_issue = "vehicle_changed_since_fetch"
                    return
                scope.ev_recompute = previous != key
                # A real draw at or above target contradicts telemetry. Keep the native
                # measured hold and the zero future supplier load, suppress private advice.
                if any(on and changes["car_charging_soc"][i] >= changes["car_charging_limit"][i] for i, on in enumerate(b.car_charging_now)):
                    self.source_issue = "charging_at_target"
                    scope.ev_recompute = True
                    scope.ev_abort = False
                    return
                self.last_profile = key
            if changes and (base.ev_bounded or hasattr(base, "components")):
                model_slots(base, changes)
            if changes:
                originals = {key: getattr(b, key) for key in changes}
                # No assignment until validation and all restoration callbacks are complete.
                for key, value in originals.items():
                    scope.callback(setattr, b, key, value)
                vars(b).update(changes)
                b._ev_unassigned = tuple(i for i, name in enumerate((session.hypervolt, session.granny)) if not name)
                if self.dispatch_session is not None:
                    self.last_profile = profile_key(base, session, changes)
                    scope.ev_recompute = previous != self.last_profile
            self.model = (now, session, reason)
            scope.ev_abort = False
        except Exception:
            return

    def add_connections(self, base, cfg, now, info):
        """Retain existing assignment diagnostics independently of household need."""
        session = resolve_safe(base, cfg, now)
        profiles = {v["key"]: v for v in cfg.get("vehicles", []) if isinstance(v, dict) and v.get("key") in ("vw", "audi")}
        model_status = "advisory_only"
        if base.args.get("ev_vehicle_model_enable") is True:
            stamp, original, result = self.model
            model_status = "no_matching_plan" if stamp != now else "connection_changed" if original and original != session else result
        info["vehicle_model"] = model_status
        info["connection_reason"] = session.reason
        info["granny_drawing"] = session.drawing
        info["granny_vehicle"] = "ID.3" if session.granny else None
        info["hypervolt_vehicle"] = None
        if session.hypervolt:
            v = profiles[session.hypervolt]
            info["hypervolt_vehicle"] = str(v["name"])[:32]
            try:
                pct = vehicle_soc(base, v, now)
                ceiling = vehicle_target(base, v, now)
                size = number(v["usable_kwh"], 1, 250)
                info["hypervolt_profile"] = dict(soc_pct=round(pct, 1), usable_kwh=size, ceiling_pct=ceiling)
            except (TypeError, ValueError, KeyError, AttributeError):
                info["vehicle_model"] = "check_vehicle_soc"
        if session.granny:
            v = profiles["vw"]
            try:
                pct = vehicle_soc(base, v, now)
                size = number(v["usable_kwh"], 1, 250)
                ceiling = vehicle_target(base, v, now)
                info["granny_profile"] = dict(soc_pct=pct, usable_kwh=size, ceiling_pct=ceiling)
            except (ValueError, TypeError, KeyError):
                info["granny_profile"] = {"status": "check_vehicle_soc"}
        self.describe_assignment(base, cfg, now, info, session, model_status)

    def describe_assignment(self, base, cfg, now, info, session, model_status):
        """Withhold vehicle diagnostics for a changed or uncertain assignment."""
        reason = None
        if model_status == "connection_changed" or session.reason not in ("confirmed", "inferred", "unplugged", "vw_on_granny"):
            reason = "check_assignment"
        elif model_status in ("scheduled_energy_exceeds_capacity", "scheduled_energy_exceeds_target", "scheduled_energy_exceeds_rate"):
            reason = model_status
        if hasattr(base, "components") and not reason:
            guard, checked = model_inputs(base, cfg, session, now)
            if checked and model_status == "applied" and self.last_profile and self.last_profile != profile_key(base, session, checked):
                reason = "vehicle_changed_since_fetch"
            elif model_status not in ("applied", "advisory_only", "unplugged"):
                reason = model_status
            if guard not in ("applied", "unplugged"):
                reason = guard
        if reason:
            for key in ("hypervolt", "granny"):
                info[key + "_vehicle"] = None
                info.pop(key + "_profile", None)
            info["vehicle_warning"] = reason

    def after_plan(self, **kwargs):
        """Publish only final live data. An obsolete snapshot cannot survive a new call."""
        b = self.base
        if self.historical or b.args.get("ev_headroom_advice_enable") is not True:
            return
        now = b.now_utc_real
        inputs = cfg = None
        try:
            if not operational(b):
                self.refused()
                return
            cfg = b.args.get("ev_headroom_advice", {})
            inputs = self.snapshot()
            inputs.series_ev = self.traces
            if self.ml_publication is not None:
                inputs.ml_publication = self.ml_publication
            if self.source_issue:
                state, info = self.source_issue, {}
            elif hasattr(b, "components") and not {"best", "best10"} <= self.traces.keys():
                state, info = "missing_plan_series", {}
            else:
                state, info = assess(inputs, cfg, now)
            # Vehicle validation still governs every label and connector SoC.
            # A quiet household plan has no dependency on an occupant or journey.
            if "routing" in cfg and not self.source_issue and not self.dispatch_issue and state not in ("no_valid_plan", "stale_plan", "missing_plan_series"):
                if not binding_warning(inputs, now, cfg):
                    diagnostics = {}
                    try:
                        self.add_connections(inputs, cfg, now, diagnostics)
                    except (ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError):
                        diagnostics = {"vehicle_warning": "check_vehicle_inputs"}
                    info.update(diagnostics)
            if self.dispatch_issue:
                info["vehicle_warning"] = self.dispatch_issue
            if info.get("vehicle_warning") and any(b.car_charging_slots):
                state = info["vehicle_warning"]
                info = {key: v for key, v in info.items() if key in ("vehicle_warning", "vehicle_model", "connection_reason", "granny_drawing", "plan_time", "tomorrow")}
        except Exception as exc:
            state, info = "inputs_unavailable", {"error_type": type(exc).__name__}
        finally:
            self.ml_publication = None
            self.traces.clear()
            self.open = False
        try:
            if info.get("vehicle_warning") or self.source_issue or self.model[2] != "applied" or info.get("vehicle_model") != "applied":
                self.clear_soc()
            expiry = advice_expiry(inputs, cfg, now, info)
            # Predbat samples now_utc_real near the start of the cycle. Include
            # elapsed planning and execution time when checking the deadline.
            elapsed = monotonic() - self.cycle_started if self.cycle_started is not None else 0
            if "days" in info and expiry <= now.astimezone(UTC) + timedelta(seconds=elapsed):
                state, info = "expired", {}
            if state not in ("green", "amber", "red"):
                info["reason"] = state
                state = "unknown"
                expiry = now.astimezone(UTC)
                messages = {
                    "estimated_tariff": "Tomorrow’s prices are unconfirmed. Recheck after the next planning update.",
                    "uncertain_import": "Tomorrow’s imports cannot be separated reliably from charging or power restrictions. Recheck the next plan.",
                }
                info.setdefault("summary", messages.get(info["reason"], "Tomorrow’s forecast is incomplete. Recheck after the next planning update."))
            info.update(friendly_name="Predbat EDF household advice", icon="mdi:home-battery", recommendation=state, issued=now.isoformat(), valid_until=expiry.isoformat())
            b.dashboard_item("sensor." + b.prefix + "_ev_headroom_advice", state=state, attributes=info)
        except Exception:
            self.refused()


def advice_expiry(inputs, cfg, now, info):
    """Expire at the earliest supplier, vehicle, pilot, manual or meter boundary."""
    expiry = now.astimezone(UTC) + timedelta(minutes=10 if "days" in info else 0)
    if "days" in info:
        supplier = inputs.get_arg("octopus_intelligent_slot", indirect=False)
        stamp = inputs.get_state_wrapper(entity_id=supplier[0] if isinstance(supplier, list) else supplier)["attributes"]["dispatches_fetched_at"]
        info["supplier_age_minutes"] = round((now.timestamp() - aware_seconds(stamp)) / 60, 1)
        expiry = min(expiry, datetime.fromtimestamp(aware_seconds(stamp) + 600, UTC))
        expiry = min(expiry, inputs.plan_last_updated.astimezone(UTC) + timedelta(minutes=max(15, 2 * inputs.calculate_plan_every)), getattr(inputs, "ml_expiry", expiry))
        if hasattr(inputs, "meter_expiry"):
            expiry = min(expiry, datetime.fromtimestamp(inputs.meter_expiry, UTC))
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        expiry = min(expiry, midnight.astimezone(UTC))
        if cfg.get("routing") and (info.get("hypervolt_vehicle") or info.get("granny_vehicle")):
            limits = list(inputs.vehicle_expiry)
            r = cfg["routing"]
            if info.get("hypervolt_vehicle"):
                pilot = inputs.get_state_wrapper(entity_id=r["hypervolt_plug"])
                limits.append(aware_seconds(pilot["last_changed"]) + 3600 * float(r.get("session_hours", 48)))
            if info.get("connection_reason") == "confirmed":
                selector = inputs.get_state_wrapper(entity_id=r["confirmation_entity"])
                limits.append(aware_seconds(selector["last_changed"]) + 12 * 3600)
            for entity in [r["hypervolt_activity"], r["granny_power"]] + list(inputs.get_arg("car_charging_now", [], indirect=False) or []):
                reading = inputs.get_state_wrapper(entity_id=entity)
                updated = reading.get("last_updated") or reading.get("last_changed")
                if fresh(updated, now, age_minutes(r)):
                    limits.append(aware_seconds(updated) + 60 * age_minutes(r))
            if limits:
                expiry = min(expiry, datetime.fromtimestamp(min(limits), UTC))
    return expiry
