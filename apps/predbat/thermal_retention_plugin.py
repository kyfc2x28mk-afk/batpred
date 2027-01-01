"""Optional, post-plan passive cooling diagnostic. No history fetch, storage or controls."""

import math
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from statistics import median
from zoneinfo import ZoneInfo

Point = namedtuple("Point", "time inside outside")
MIN_NIGHTS = 3
MIN_HOURS = 3
MAX_NIGHTS = 30
LONDON = ZoneInfo("Europe/London")


def utc_time(value):
    """Reject ambiguous wall times and do elapsed-time arithmetic in UTC."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("offset required")
    return value.astimezone(timezone.utc)


def hours(start, end):
    """Elapsed hours between UTC instants."""
    return (end - start).total_seconds() / 3600


def cooling_step(inside, outside, k, elapsed, gain=0.0):
    """Exact solution for a step with constant outdoor temperature and optional °C/h gain."""
    if elapsed <= 0:
        raise ValueError("non-increasing time")
    if k == 0:
        return inside + gain * elapsed
    return inside + (inside - outside - gain / k) * math.expm1(-k * elapsed)


def predheat_degrees(k):
    """Match PredHeat's passive five-minute Euler multiplier to exp(-k/12)."""
    return -12 * math.expm1(-k / 12)


def night_rate(points):
    """Fit one endpoint against evolving outdoor readings. Keep warming and flat nights in the median."""
    duration = hours(points[0].time, points[-1].time)
    if duration < MIN_HOURS or duration > 10 or min(p.inside - p.outside for p in points) < 3:
        raise ValueError("insufficient exposure")
    steps = [(left.outside, hours(left.time, right.time)) for left, right in zip(points, points[1:])]
    low, high = -0.08, 0.15
    for _ in range(23):
        mid = (low + high) / 2
        temperature = points[0].inside
        for outside, elapsed in steps:
            temperature = cooling_step(temperature, outside, mid, elapsed)
        if temperature > points[-1].inside:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def estimate_retention(rates):
    """One vote per independent night, with no suggestion for weak or inconsistent cooling."""
    if len(rates) < MIN_NIGHTS:
        return None
    k = median(rates)
    if not 0.002 <= k <= 0.10 or median(abs(r - k) for r in rates) > k * 0.75:
        return None
    return k


def cached_value(cache, entity, now, units, low, high):
    """Read a fresh, unit-checked numeric value without touching the HA mirror list."""
    item = cache[entity.lower()]
    stamp = item.get("last_reported") or item.get("last_updated") or item.get("last_changed")
    value = float(item["state"])
    unit = item.get("attributes", {}).get("unit_of_measurement")
    if not 0 <= hours(utc_time(stamp), now) <= 0.5 or unit not in units or not low <= value <= high:
        raise ValueError("unusable cached measurement")
    return value


def channels(config):
    """Limit the native pilot to explicitly mapped, distinct local inputs."""
    if set(config) - {"rooms", "demand", "power", "outdoor"}:
        raise ValueError("unsupported cached input")
    rooms = config["rooms"]
    demand = config["demand"]
    power = config.get("power", {})
    if not isinstance(rooms, dict) or not isinstance(demand, list) or not isinstance(power, dict):
        raise ValueError("mapping")
    if not (1 <= len(rooms) <= 8 and 1 <= len(demand) <= 8 and len(power) <= 8):
        raise ValueError("channel count")
    if any(not isinstance(r, str) or not 1 <= len(r) <= 24 or "." in r for r in rooms):
        raise ValueError("room alias")
    ids = [config["outdoor"], *rooms.values(), *demand, *power.values()]
    if any(not isinstance(i, str) or not i.startswith("sensor.") or len(i) > 128 for i in ids) or len(set(i.lower() for i in ids)) != len(ids):
        raise ValueError("sensor mapping")
    return rooms, demand, power


class ThermalRetentionPlugin:
    """Collect a single quiet three-hour window per room per night in memory."""

    def __init__(self, base):
        """Defer allocation and all sensor access until explicitly enabled."""
        self.base = base
        self.history = {}
        self.pending = {}
        self.mapping = None
        self.last = None

    def register_hooks(self, plugin_system):
        """Disabled installations have no per-cycle hook."""
        if getattr(self.base, "args", {}).get("thermal_retention_enable") is True:
            plugin_system.register_hook("on_plan_executed", self.on_plan_executed)

    def _sample(self, room, point, night):
        """Accumulate 90 minutes of quiet, then fit one passage. Never score against its own fit."""
        records = self.history.setdefault(room, [])
        records[:] = [r for r in records if 0 <= (night - r[0]).days <= 60][-MAX_NIGHTS:]
        prior = [r for r in records if r[0] < night]
        k = estimate_retention([r[1] for r in prior])
        points = self.pending.setdefault(room, [])
        if points and (hours(points[-1].time, point.time) > 0.25 or abs(points[-1].inside - point.inside) > 0.5):
            points.clear()
        points.append(point)
        del points[:-80]
        if not records or records[-1][0] != night:
            self._complete(points, records, night, k)
        result = {"prior_nights": len(prior), "status": "insufficient_evidence"}
        errors = [r[2] for r in records if r[2] is not None]
        if errors:
            result.update(mae_3h_c=round(sum(errors) / len(errors), 3), scored_nights=len(errors))
        if k:
            result.update(k_per_hour=round(k, 6), heat_loss_degrees=round(predheat_degrees(k), 6), status="exploratory")
            if points and hours(points[0].time, point.time) >= 1.5:
                result["passive_c"] = {str(h): round(cooling_step(point.inside, point.outside, k, h), 2) for h in (1, 3, 6, 9)}
        return result

    @staticmethod
    def _complete(points, records, night, k):
        """Use elapsed time even on a clock change and only aligned three-hour targets."""
        start = next((i for i, p in enumerate(points) if p.time.astimezone(LONDON).hour not in (21, 22) and hours(points[0].time, p.time) >= 1.5), None)
        if start is None or hours(points[start].time, points[-1].time) < 3:
            return
        if hours(points[start].time, points[-1].time) == 3:
            first, last = points[start], points[-1]
            error = abs(cooling_step(first.inside, first.outside, k, 3) - last.inside) if k else None
            records.append((night, night_rate(points[start:]), error))
            del records[:-MAX_NIGHTS]
        else:
            points.clear()

    def _observe(self, now, tick, config):
        """Take one small snapshot. Any mapped shared heat input vetoes every room."""
        local = now.astimezone(LONDON)
        if 8 <= local.hour < 21:
            self.pending.clear()
            return "outside_window", {}
        rooms, demand, power = channels(config)
        signature = (tuple(rooms.items()), config["outdoor"], tuple(demand), tuple(power.items()))
        if self.mapping != signature:
            self.history.clear()
            self.pending.clear()
            self.mapping = signature
        cache = self.base.ha_interface.state_data
        outside = cached_value(cache, config["outdoor"], now, ("°C", "C"), -40, 55)
        if any(cached_value(cache, name, now, ("%",), 0, 100) > 0 for name in demand) or any(cached_value(cache, name, now, ("W",), 0, 100000) > 10 for name in power.values()):
            self.pending.clear()
            return "heat_or_other_input", {}
        night = (local - timedelta(hours=12)).date()
        out = {}
        for alias, entity in rooms.items():
            try:
                inside = cached_value(cache, entity, now, ("°C", "C"), 0, 40)
                if inside - outside < 3:
                    raise ValueError("low contrast")
                out[alias] = self._sample(alias, Point(tick, inside, outside), night)
            except (KeyError, ValueError, TypeError):
                self.pending.pop(alias, None)
                out[alias] = {"status": "missing_stale_or_low_contrast"}
        return ("exploratory" if any("passive_c" in r for r in out.values()) else "insufficient_evidence"), out

    def on_plan_executed(self, **_plan):
        """A bounded informational publication after successful execution only."""
        base = self.base
        if base.args.get("thermal_retention_enable") is not True or getattr(base, "plan_valid", False) is not True:
            return
        if any(getattr(base, flag, False) for flag in ("debug_enable", "compare_active", "replay", "update_pending")):
            return
        try:
            now = utc_time(base.now_utc_real)
            tick = now.replace(minute=now.minute - now.minute % 5, second=0, microsecond=0)
            if self.last and self.last >= tick:
                return
            self.last = tick
        except (ValueError, AttributeError, TypeError):
            return
        try:
            status, results = self._observe(now, tick, base.args.get("thermal_retention", {}))
        except Exception:
            self.pending.clear()
            status, results = "missing_or_invalid_inputs", {}
        attributes = dict(friendly_name="Passive room cooling pilot", issued=now.isoformat(), valid_until=(now + timedelta(minutes=15)).isoformat(), assumption="No heat, constant outside. Demand is not delivery.", rooms=results)
        try:
            base.dashboard_item("sensor." + base.prefix + "_thermal_retention", state=status, attributes=attributes)
        except Exception:
            return
