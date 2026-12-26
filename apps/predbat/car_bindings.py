# -----------------------------------------------------------------------------
# Predbat Home Battery System
# Copyright Trefor Southwell 2026 - All Rights Reserved
# This application maybe used for personal use only and not for commercial use
# -----------------------------------------------------------------------------
"""Discovery car bindings: which car each discovered charger is, and what the car settings become.

Pure functions and constants only, as bindings.py is for inverters: nothing here reads Home Assistant, writes args, logs
or holds state. See docs/superpowers/specs/2026-12-22-discovery-car-chargers-design.md.

A source is a dict of one component's chargers: "name", "records" (its charger records), "keep_user_settings" and
"keep_resolved_user_settings" (the settings whose user value it keeps, by the apps.yaml value or by the resolved one),
"first" (its chargers lead) and "device_ids" (the records it offers, None for all).
"""

from bindings import CONNECTION_ORDER, MIN_SERIAL_LENGTH
from const import PREDBAT_MAX_CARS

# The per-car lists discovery writes, one entry per car
CAR_SETTINGS = ("car_charging_planned", "car_charging_plugged", "car_charging_now", "car_charging_energy", "car_charging_power")

# What a charger with no car still has: its entries follow the cars' in these lists
ENERGY_SETTINGS = ("car_charging_energy", "car_charging_power")


def place_chargers(sources: list[dict]) -> dict:
    """Sort every source's chargers into "cars" (in car number order), "energy_only", "standby", "waiting" and "over_limit".

    Each entry is {"source", "device_id", "entities": {setting: entity_id}}; a standby entry adds "active_source".
    """
    placement = {"cars": [], "energy_only": [], "standby": [], "waiting": [], "over_limit": []}
    complete = []
    for source in sorted(sources, key=lambda item: (not item.get("first"), item["name"])):
        wanted = source.get("device_ids")
        for record in source["records"]:
            if wanted is not None and record["device_id"] not in wanted:
                continue
            entities = _record_entities(record)
            entry = {"source": source["name"], "device_id": record["device_id"], "entities": entities}
            if not record.get("serves_cars"):
                entry["entities"] = {setting: entities[setting] for setting in ENERGY_SETTINGS if setting in entities}
                placement["energy_only"].append(entry)
                continue
            if "car_charging_power" in entities:
                entities.setdefault("car_charging_now", entities["car_charging_power"])
            # A car missing a setting would leave a gap in that list, so it takes no number until it has them all
            if all(setting in entities for setting in CAR_SETTINGS):
                complete.append((entry, record))
            else:
                placement["waiting"].append(entry)

    drivers = _serial_drivers(complete)
    for entry, record in complete:
        driver = drivers.get(_serial(record), entry["source"])
        if driver != entry["source"]:
            placement["standby"].append(dict(entry, active_source=driver))
        elif len(placement["cars"]) < PREDBAT_MAX_CARS:
            placement["cars"].append(entry)
        else:
            placement["over_limit"].append(entry)
    return placement


def assign_cars(placement, choices, reserved, known):
    """Number the active records after the usual completeness and serial checks.

    An unresolved choice reserves its position and prevents guessing with the spare chargers. Do not
    give an unanswered charger a negative answer either: that would tell it to release a held car.
    """
    warnings = []
    available = placement["cars"] + placement["over_limit"]
    placement["cars"], placement["over_limit"] = [], []
    if not isinstance(choices, list) or len(choices) > PREDBAT_MAX_CARS:
        return ["car_charger must be a list of at most {} entries".format(PREDBAT_MAX_CARS)]
    positions = {}
    free = []
    # Count a device still waiting for its entities too: a bare name cannot distinguish it from its peer.
    reported = available + placement["waiting"] + placement["standby"]
    if len({entry["device_id"] for entry in reported}) != len(reported):
        warnings.append("car_charger: duplicate Discovery id. Check the charger serials")
    for car in range(PREDBAT_MAX_CARS):
        choice = choices[car] if car < len(choices) else None
        if isinstance(choice, str):
            choice = choice.strip()
        if choice in (None, ""):
            if car not in reserved:
                free.append(car)
            continue
        if choice == "none":
            continue
        matches = [item for item in reported if choice in (item["source"], item["device_id"])]
        if len(matches) != 1 or matches[0] not in available:
            warnings.append("car_charger car {} needs one available charger. Check its id on Discovery".format(car))
            continue
        entry = matches[0]
        if entry["source"] == "ohme" and car != 0:
            warnings.append("car_charger: Ohme supplies settings for car 0 only")
            continue
        if choice == entry["source"] and known.get(choice, entry["device_id"]) != entry["device_id"]:
            warnings.append("car_charger car {} has a different charger. Set its full Discovery id".format(car))
            continue
        positions.setdefault(entry["device_id"], []).append(car)

    for entry in available:
        requested = positions.get(entry["device_id"], [])
        if len(requested) > 1:
            warnings.append("car_charger: cars {} name the same charger. Use a different id for each".format(requested))
        elif requested:
            placement["cars"].append(dict(entry, car=requested[0]))
    if not warnings:
        for entry in available:
            if entry["device_id"] in positions:
                continue
            if entry["source"] == "ohme" and 0 not in free:
                warnings.append("car_charger: Ohme needs car 0 free")
            elif free:
                placement["cars"].append(dict(entry, car=free.pop(0)))
            else:
                placement["over_limit"].append(entry)
    placement["cars"].sort(key=lambda entry: entry["car"])
    placement["count"] = max(len(choices), placement["cars"][-1]["car"] + 1 if placement["cars"] else 0)
    return warnings


def reserved_cars(slots, baseline):
    """Keep automatic choices out of supplier positions and cars wired by hand."""
    reserved = {n for n, slot in enumerate(_as_list(slots)) if slot and not str(slot).startswith("re:")}
    for setting in CAR_SETTINGS:
        reserved.update(n for n, value in enumerate(_as_list(baseline.get(setting))) if value)
    return reserved


def assigned_car_settings(placement, baseline, num_cars):
    """Fill gaps at the assigned index only. Leave missing entries in place, including before energy-only records."""
    count = min(PREDBAT_MAX_CARS, max(placement.get("count", 0), _as_int(num_cars)))
    desired = {}
    for setting in CAR_SETTINGS:
        manual = _as_list(baseline.get(setting))
        discovered = {entry["car"]: entry["entities"][setting] for entry in placement["cars"]}
        values = []
        for car in range(count):
            value = manual[car] if car < len(manual) else None
            # An old positional list may name a now relocated charger. Do not count it under its old car too.
            if value in (None, "") or value in discovered.values():
                value = discovered.get(car)
            values.append(None if setting in ENERGY_SETTINGS and value in values else value)
        if setting in ENERGY_SETTINGS:
            for value in manual[count:] + [entry["entities"].get(setting) for entry in placement["energy_only"]]:
                if value and value not in values:
                    values.append(value)
        if any(value not in (None, "") for value in values):
            desired[setting] = values
    return desired


def car_map(placement: dict) -> dict[str, int]:
    """{device_id: car number} for every charger given a car."""
    return {entry["device_id"]: entry.get("car", number) for number, entry in enumerate(placement["cars"])}


def kept_settings(placement: dict, sources: list[dict], raw: dict, resolved: dict, desired: dict) -> frozenset:
    """The car settings left as the user has them: those every placed charger binding them would keep.

    raw is apps.yaml as written and resolved the baseline with unmatched re: patterns dropped.
    """
    options = {source["name"]: source for source in sources}
    placed = placement["cars"] + placement["energy_only"]
    kept = set()
    resolved_energy = False
    for setting in CAR_SETTINGS:
        binders = {entry["source"] for entry in placed if setting in entry["entities"]}
        by_raw = {name for name in binders if setting in options[name].get("keep_user_settings", ()) and _written(raw.get(setting), desired.get(setting))}
        by_resolved = {name for name in binders if setting in options[name].get("keep_resolved_user_settings", ()) and _resolved_set(resolved.get(setting), desired.get(setting))}
        if binders and binders == by_raw | by_resolved:
            kept.add(setting)
            resolved_energy = resolved_energy or (setting == "car_charging_energy" and bool(by_resolved))
    # The energy and power readings have to describe the same chargers
    if resolved_energy:
        kept.add("car_charging_power")
    return frozenset(kept)


def desired_car_settings(placement: dict, resolved: dict, user_num_cars: int) -> dict[str, list[str]]:
    """The car lists: the chargers in car order, then the user's hand-wired cars, then the energy of the chargers with no car.

    user_num_cars is the num_cars apps.yaml gives: the resolved entries from the last charger up to it (at most
    PREDBAT_MAX_CARS) are cars the user wired by hand, ending at a blank or at an entity a charger binds. A setting no
    charger binds is left out, so it is not written.
    """
    cars = placement["cars"]
    user_cars = min(_as_int(user_num_cars), PREDBAT_MAX_CARS)
    desired = {}
    for setting in CAR_SETTINGS:
        charging = [entry["entities"][setting] for entry in cars if setting in entry["entities"]]
        others = [entry["entities"][setting] for entry in placement["energy_only"] if setting in entry["entities"]]
        if not charging and not others:
            continue
        hand_wired = []
        for value in _as_list(resolved.get(setting))[len(cars) : max(user_cars, len(cars))]:
            # Going past a blank or a charger's own entity would move the later cars to a lower number
            if value in (None, "") or value in charging + others:
                break
            hand_wired.append(value)
        desired[setting] = charging + hand_wired + others
    return desired


def hand_wired_entries(placement: dict, desired: dict) -> list[tuple[str, int, str]]:
    """(setting, car number, entry) for each hand-wired car entry desired_car_settings() carried over."""
    entries = []
    for setting, values in desired.items():
        start = len(placement["cars"])
        end = len(values) - sum(1 for entry in placement["energy_only"] if setting in entry["entities"])
        entries.extend((setting, number, values[number]) for number in range(start, end))
    return entries


def hand_wired_note(setting: str, chargers: int) -> str:
    """The log line for an apps.yaml list whose first `chargers` entries discovery replaced and whose hand-wired ones it kept.

    With none replaced, discovery only added the chargers with no car to the end of the list.
    """
    if not chargers:
        return "Note: your entries in the apps.yaml {} list for the cars you wired up by hand are kept, and discovery adds its own after them - leave the list as it is".format(setting)
    cars = "car 0" if chargers == 1 else "cars 0 to {}".format(chargers - 1)
    return "Note: discovery's own entries replace yours for {} in the apps.yaml {} list, and your entries after that for the cars you wired up by hand are kept - leave the list as it is".format(cars, setting)


def same_setting(value, desired: list) -> bool:
    """Whether an args value already says what discovery would write; a single value equals a list of that one value."""
    return value is not None and _as_list(value) == desired


def desired_num_cars(placement: dict, live) -> int | None:
    """The num_cars to set: the number of chargers with a car when that is more than the live value, else None to leave it alone."""
    count = placement.get("count", len(placement["cars"]))
    return count if count > _as_int(live) else None


def _record_entities(record):
    """{setting: entity_id} for the car settings a charger record binds."""
    entities = record.get("entities") or {}
    return {setting: entities[setting]["entity_id"] for setting in CAR_SETTINGS if (entities.get(setting) or {}).get("entity_id")}


def _serial(record):
    """A record's serial casefolded, None when it has none long enough to identify a charger."""
    serial = (record.get("hardware_ids") or {}).get("serial")
    return serial.casefold() if isinstance(serial, str) and len(serial) >= MIN_SERIAL_LENGTH else None


def _serial_drivers(complete):
    """{serial: the source that drives it}: local before cloud, then any that does not say, then by source name."""
    ranked = {}
    for entry, record in complete:
        serial = _serial(record)
        if serial:
            rank = (CONNECTION_ORDER.get(record.get("connection"), len(CONNECTION_ORDER)), entry["source"])
            ranked[serial] = min(rank, ranked.get(serial, rank))
    return {serial: source for serial, (_, source) in ranked.items()}


def _as_list(value):
    """An args value as a list: a single value is car 0's, None is no entries."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return [] if value is None else [value]


def _written(value, desired):
    """Whether apps.yaml writes something other than what discovery would, a blank included; a single value equals a list of that one value."""
    return value is not None and not same_setting(value, desired)


def _resolved_set(value, desired):
    """Whether the resolved value says something other than what discovery would write; here a blank is no value."""
    return any(entry not in (None, "") for entry in _as_list(value)) and _written(value, desired)


def _as_int(value):
    """value as a whole number, 0 when it is missing or not a number."""
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return 0
