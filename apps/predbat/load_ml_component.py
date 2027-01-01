# -----------------------------------------------------------------------------
# Predbat Home Battery System
# Copyright Trefor Southwell 2026 - All Rights Reserved
# This application maybe used for personal use only and not for commercial use
# -----------------------------------------------------------------------------
# ML Load Forecaster Component - ComponentBase wrapper for LoadPredictor
# -----------------------------------------------------------------------------
# fmt off
# pylint: disable=consider-using-f-string
# pylint: disable=line-too-long
# pylint: disable=attribute-defined-outside-init


"""ML load forecasting component integrating LoadPredictor with PredBat.

ComponentBase wrapper that manages the LoadPredictor lifecycle including
data fetching, periodic training/fine-tuning, prediction generation, and
status sensor publishing. Retrains every 2 hours by default and updates predictions
every 30 minutes.
"""

import asyncio
import math
import os
from datetime import datetime, timezone, timedelta
from component_base import ComponentBase
from utils import str2time, get_now_from_cumulative, dp2, dp4, minute_data, load_exclude_entity_ids, load_exclude_split, heat_pump_exclude_ids, heat_pump_forecast_applied, heat_pump_meters, is_entity_id, MinuteArray
from load_predictor import LoadPredictor, MODEL_VERSION, LOOKBACK_STEPS, CHUNK_MINUTES, PREDICT_HORIZON
from const import TIME_FORMAT, PREDICT_STEP
import json
import traceback
import numpy as np

# Training intervals
PREDICTION_INTERVAL_SECONDS = 30 * 60  # 30 minutes between predictions
FORECAST_DAYS = PREDICT_HORIZON * CHUNK_MINUTES // (24 * 60) + 1  # Days to read forecasts over: the prediction horizon plus a day of margin

# Database schema version - increment when the saved format changes to force a clean rebuild
DATABASE_VERSION = 1

# The least rate (kW) the car's meter must show before a gap in the load for the car to count as charging through it
GAP_CHARGING_MIN_KW = 1.0

# How far (minutes) a subtracted series can fall short of the load history before it is warned about
COVERAGE_WARN_MINUTES = 60


class _MeterCoverage:
    """Intersect usable raw histories before summation, held readings or the glitch filter hide outages."""

    def __init__(self, now, read_state, power=False):
        """Track depth and unsafe five-minute differences across the sensors of one channel."""
        self.now = now
        self.read_state = read_state
        self.power = power
        self.depth = float("inf")
        self.gaps = set()
        self.quiet = set()
        self.interrupted = set()
        self.resets = set()
        self.notes = []
        self.closed = 0
        self.label = None
        self.held = 0
        self.unconfirmed = False

    def channel(self, label):
        """Check each physical meter independently and keep bounded, anonymous evidence."""
        position = 0

        def check(entity, records):
            """Intersect numerical coverage before the native conversion combines meters."""
            nonlocal position
            meter = _MeterCoverage(self.now, self.read_state, power=self.power)
            meter.label = label
            ok = meter(entity, records)
            self.depth = min(self.depth, meter.depth)
            self.held = max(self.held, meter.held)
            self.gaps.update(meter.gaps)
            self.quiet.update(meter.quiet)
            self.interrupted.update(meter.interrupted)
            self.resets.update(meter.resets)
            gaps = sum(m < 1440 for m in meter.gaps)
            resets = sum(m < 1440 for m in meter.resets)
            if len(self.notes) < 8 and (gaps or resets or meter.quiet or meter.closed or meter.depth < 1440):
                self.notes.append(f"{label}[{position}] depth={meter.depth}m gaps={gaps} quiet={len(meter.quiet)} resets={resets} closed={meter.closed} unconfirmed={meter.unconfirmed}")
            position += 1
            return ok

        return check

    def _gap(self, newer, older):
        """Quarantine the affected differences only. Reconciliation checks its own window."""
        self.gaps.update(range(max(0, newer // PREDICT_STEP * PREDICT_STEP), max(older, newer + 1), PREDICT_STEP))

    def _still_current(self, entity, value):
        """A quiet cumulative meter can have no new recorder rows. Require a matching recent state."""
        current = self.read_state(entity, raw=True)
        if self.power or not isinstance(current, dict):
            return False
        try:
            stamp = current.get("last_updated") or current.get("last_changed")
            if not stamp or float(current["state"]) != value:
                return False
            return True if abs((self.now - str2time(stamp)).total_seconds()) <= PREDICT_STEP * 60 else None
        except (ValueError, TypeError, KeyError, AttributeError):
            return False

    def _closed_pause(self, records, start, end):
        """Trust a short, measured counter return. Keep uncertain timing out of training."""
        try:
            previous, lost, back = records[start - 1], records[start], records[end]
            before, off, on = (str2time(r["last_updated"]) for r in (previous, lost, back))
            if any(r["state"] not in ("unknown", "unavailable") for r in records[start:end]) or not (before < off < on and on - off <= timedelta(minutes=PREDICT_STEP)):
                return False
            unit = back["attributes"]["unit_of_measurement"]
            scale = {"Wh": 0.001, "kWh": 1}[unit]
            a, b = (float(r["state"]) for r in (previous, back))
            if previous["attributes"]["unit_of_measurement"] != unit or before.date() != on.date() or not 0 <= a <= b:
                return False
            if (a == b and self.label in ("load", "pv")) or (self.label == "immersion" and round((b - a) * scale, 8) <= 0.001):
                return True
            following = records[end + 1]
            after = str2time(following["last_updated"])
            c = float(following["state"])
            if following["attributes"]["unit_of_measurement"] != unit or not on < after or not b < c:
                return False
            if round(max(b - a, c - b) * scale, 8) <= 0.001:
                return a == b or self.label == "ev"
            # A larger recovered increment can support inference during
            # sustained consumption, never a measured five-minute target.
            if start < 2 or after - on > timedelta(minutes=PREDICT_STEP):
                return False
            prior = records[start - 2]
            t = str2time(prior["last_updated"])
            ticks = [a - float(prior["state"]), b - a, c - b]
            if prior["attributes"]["unit_of_measurement"] != unit or min(ticks) <= 0 or not t < before or on - before > timedelta(minutes=PREDICT_STEP):
                return False
            if self.label == "immersion":
                if max(before - t, on - before, after - on) > timedelta(minutes=2) or max(ticks) > 1.1 * min(ticks) or sum(ticks) * scale * 3600 > 5 * (after - t).total_seconds():
                    return False
            elif self.label == "ev" and before - t <= timedelta(minutes=PREDICT_STEP):
                rate = ticks[1] / (on - before).total_seconds()
                if ticks[2] / (after - on).total_seconds() > 1.1 * rate or rate > 1.1 * ticks[0] / (before - t).total_seconds():
                    return False
            else:
                return False
            for stamp in (before, on):
                m = int((self.now - stamp).total_seconds() // 60)
                block = m - (m - self.now.minute) % 30
                self.interrupted.update(range(max(0, block), block + 30, PREDICT_STEP))
            return True
        except (IndexError, TypeError, ValueError, KeyError, AttributeError):
            return False

    def __call__(self, entity, records):
        """Check the actual numeric endpoints, explicit outages and gaps in a changing counter."""
        if not is_entity_id(entity) or entity.startswith("re:"):
            return True
        last_age = last_value = last_stamp = lost = None
        quantum = float("inf")
        exclusion = self.label in ("ev", "immersion", "excluded")
        intervals = []
        last_change = None
        for idx, record in enumerate(records):
            try:
                stamp = str2time(record["last_updated"])
                age = int((self.now - stamp.replace(second=0, microsecond=0)).total_seconds() / 60)
                value = float(record["state"])
            except (TypeError, ValueError, KeyError, AttributeError):
                if lost is None:
                    lost = idx
                continue
            unit = (record.get("attributes") or {}).get("unit_of_measurement")
            if not math.isfinite(value) or (last_stamp and stamp < last_stamp) or (exclusion and (value < 0 or unit not in ("kWh", "Wh"))):
                self.depth = 0
                return False
            if last_age is None:
                self.depth = min(self.depth, max(age, 0))
            else:
                rise = round(value - last_value, 8)
                interval = round((stamp - last_stamp).total_seconds() / 60)
                if lost is not None:
                    if not self.power and self._closed_pause(records, lost, idx):
                        self.closed += 1
                    else:
                        self._gap(age, last_age)
                        if exclusion:  # The first difference after recovery shares its boundary.
                            self.gaps.add(max(0, age // PREDICT_STEP * PREDICT_STEP - PREDICT_STEP))
                elif self.power and interval > 30:
                    self._gap(age, last_age)
                elif not self.power and rise < 0:
                    local = stamp.astimezone(self.now.tzinfo)
                    if last_age - age > 30:
                        self.resets.update(range(max(0, age // PREDICT_STEP * PREDICT_STEP), last_age, PREDICT_STEP))
                    elif exclusion and not (value == 0 and local.hour == 0 and local.minute < PREDICT_STEP):
                        self._gap(age, last_age)
                elif interval > PREDICT_STEP and len(intervals) == 3:
                    # A gap in a periodic feed with repeated readings or a
                    # catch-up burst is different from one delayed change.
                    regular = min(intervals) >= PREDICT_STEP - 1 and max(intervals) - min(intervals) <= 2
                    if regular and interval >= max(intervals) + min(intervals) - 1 and (self.power or last_change != last_age or rise > quantum):
                        if idx + 1 == len(records) or (str2time(records[idx + 1]["last_updated"]) - stamp).total_seconds() < (interval - 1) * 60:
                            self._gap(age, last_age)
                if not self.power and interval > 30 and rise > (1000 if unit == "Wh" else 1) and (not math.isfinite(quantum) or rise > quantum):
                    self._gap(age, last_age)
                if rise:
                    last_change = age
                    if rise > 0:
                        quantum = min(quantum, rise)
                intervals = intervals[-2:] + [interval]
            last_age, last_value, last_stamp = age, value, stamp
            lost = None

        if last_age is None:
            self.depth = 0
            return False
        # Repeated reports of a stopped EV counter are still a hold.
        # Check for charging-sized residual demand even with a fresh timestamp.
        if self.label == "ev" and (last_change or 0) >= PREDICT_STEP:
            self.held = last_change
        if lost is not None:
            self._gap(0, last_age)
        elif last_age >= PREDICT_STEP:
            fresh = self._still_current(entity, last_value)
            if fresh is False:
                self.unconfirmed = True
                self._gap(0, last_age)
            elif fresh is None:
                # Recorder logs changes. A matched counter with a measured rise
                # is different from an entirely unobserved or frozen channel.
                if quantum < float("inf") and last_age < 1440:
                    self.held = max(self.held, last_age)
                else:
                    self.quiet.update(range(0, last_age, PREDICT_STEP))
        elif self.read_state:
            current = self.read_state(entity, raw=True)
            if isinstance(current, dict) and "state" in current:
                try:
                    if not math.isfinite(float(current["state"])):
                        self.gaps.add(0)
                except (TypeError, ValueError):
                    self.gaps.add(0)
        return True


class LoadMLComponent(ComponentBase):
    """
    ML Load Forecaster component that predicts household load for the next 48 hours.

    This component:
    - Fetches load history from configured sensor
    - Optionally fills gaps using load_power sensor
    - Subtracts configured sensors (e.g., car charging) from load
    - Trains/fine-tunes an MLP model on historical load data
    - Generates predictions in the same format as load_forecast
    - Falls back to empty predictions when validation fails or model is stale
    """

    def initialize(self, load_ml_enable, load_ml_source=True, load_ml_max_days_history=28, load_ml_database_days=90, load_ml_retrain_interval_hours=2):
        """
        Initialise the ML load forecaster component.

        Args:
            load_ml_enable: Whether ML forecasting is enabled
            load_ml_source: Whether using ML as the data source is enabled or not
            load_ml_max_days_history: Maximum number of days of load history to fetch
            load_ml_database_days: Number of days of historical data to store in the database, maximum length for training
            load_ml_retrain_interval_hours: Hours between training cycles, clamped to 1-48
        """

        self.ml_enable = load_ml_enable
        self.ml_source = load_ml_source
        self.ml_load_sensor = self.get_arg("load_today", default=[], indirect=False)
        self.ml_load_power_sensor = self.get_arg("load_power", default=[], indirect=False)
        self.ml_pv_sensor = self.get_arg("pv_today", default=[], indirect=False)
        self.ml_subtract_sensors = self.get_arg("car_charging_energy", default=[], indirect=False)
        self.car_charging_hold = self.get_arg("car_charging_hold", True)
        self.car_energy_reported_load = self.get_arg("car_energy_reported_load", True)
        if not self.car_energy_reported_load:
            self.car_charging_hold = False
        self.car_charging_threshold = float(self.get_arg("car_charging_threshold", 6.0)) / 60.0
        self.car_charging_energy_scale = self.get_arg("car_charging_energy_scale", 1.0)

        self.ml_learning_rate = 0.001
        self.ml_epochs_initial = 100
        self.ml_epochs_update = 30
        self.ml_patience_initial = 10
        self.ml_patience_update = 10
        self.ml_min_days = 1
        self.ml_validation_threshold = 2.0
        self.ml_time_decay_days = 30
        self.ml_max_load_kw = 50.0
        self.ml_max_model_age_hours = 48
        self.ml_retrain_interval_seconds = max(1, min(self.ml_max_model_age_hours, load_ml_retrain_interval_hours)) * 60 * 60
        self.ml_weight_decay = 0.01
        self.ml_dropout_rate = 0.1
        self.ml_max_days_history = load_ml_max_days_history
        # Curriculum learning, for the initial training only: expand training window from oldest week forward
        self.ml_curriculum_window_days = 7  # Initial window size in days
        self.ml_curriculum_step_days = 5  # Days added per subsequent pass
        self.ml_curriculum_max_passes = 8  # Max intermediate passes (0 = no limit)
        self.load_ml_database_days = load_ml_database_days
        self.ml_validation_holdout_hours = 48
        self.run_timeout = 2 * 60 * 60  # 2 hours timeout for the whole run to prevent runaway execution

        # Data state
        self.load_data = None
        self.load_data_age_days = 0
        self.pv_data = None
        self.temperature_data = None
        self.import_rates_data = None
        self.export_rates_data = None
        self.data_ready = False
        self.data_lock = asyncio.Lock()
        self.last_data_fetch = None
        # Days the first fetch after loading the saved history needs, None for a full fetch
        self.startup_fetch_days = None
        # The load_exclude_energy sensors last logged as removed, so the line is logged again only when they change
        self.load_exclude_logged = None
        # Estimates for the last day's load rows the last fetch could not store, only predicted from: never saved or trained on
        self.load_data_estimates = {}
        self.recovered_load = {}  # Closed counter totals, inference only
        # Rows of the last fetch where load_power filled a gap with car charging that no meter recorded
        self.load_unmetered = {}
        # The subtracted series last warned about as not covering the load history, so each is logged once until it recovers
        self.coverage_warned = set()
        self.load_ml_calculating = False
        # Cumulative load since local midnight, captured at fetch time along with the timestamp
        # it refers to so a stale snapshot can be detected if publishing is delayed across midnight
        self.load_minutes_now = 0
        self.load_minutes_now_time = None

        # Model state
        self.predictor = None
        self.model_valid = False
        self.model_status = "not_initialized"
        self.last_train_time = None
        self.initial_training_done = False
        self.database_history_loaded = False

        # Predictions cache
        self.current_predictions = {}

        # Model and database file paths
        self.model_filepath = None
        self.database_filepath = None

        # Validate configuration
        if self.ml_enable and not self.ml_load_sensor:
            self.log("Error: ML Component: ml_load_sensor must be configured when ml_enable is True")
            self.ml_enable = False

        # Initialise predictor
        self._init_predictor()

    def _init_predictor(self):
        """Initialise or reinitialise the predictor."""
        self.predictor = LoadPredictor(log_func=self.log, learning_rate=self.ml_learning_rate, max_load_kw=self.ml_max_load_kw, weight_decay=self.ml_weight_decay, dropout_rate=self.ml_dropout_rate)

        # Determine model save path
        if self.config_root:
            self.model_filepath = os.path.join(self.config_root, "predbat_ml_model.npz")
            self.database_filepath = os.path.join(self.config_root, "predbat_ml_history.npz")
        else:
            self.model_filepath = None
            self.database_filepath = None

        # Try to load existing model
        if self.model_filepath and os.path.exists(self.model_filepath):
            load_success = self.predictor.load(self.model_filepath)
            if load_success:
                self.log("ML Component: Loaded existing model")
                # Until it next trains the model only predicts: keep the float16 copy and free the rest, which train() reloads from the file
                self.predictor.release_training_state()
                # Check if model is still valid
                is_valid, reason = self.predictor.is_valid(validation_threshold=self.ml_validation_threshold, max_age_hours=self.ml_max_model_age_hours)
                if is_valid:
                    self.model_valid = True
                    self.model_status = "active"
                    self.initial_training_done = True
                    self.last_train_time = self.predictor.training_timestamp
                else:
                    self.log("ML Component: Loaded model is invalid ({}), will retrain".format(reason))
                    self.model_status = "fallback_" + reason
            else:
                # Model load failed (version mismatch, architecture change, etc.)
                # Reinitialise predictor to ensure clean state
                self.log("ML Component: Failed to load model, reinitialising predictor")
                self.predictor = LoadPredictor(log_func=self.log, learning_rate=self.ml_learning_rate, max_load_kw=self.ml_max_load_kw, weight_decay=self.ml_weight_decay, dropout_rate=self.ml_dropout_rate)

    def is_calculating(self):
        """Return whether the component is currently calculating predictions."""
        return self.load_ml_calculating

    def get_from_incrementing(self, data, index, step, backwards=True):
        """
        Get a single value from an incrementing series e.g. kWh today -> kWh this minute
        """
        while index < 0:
            index += 24 * 60
        if backwards:
            return max(data.get(index, 0) - data.get(index + step, 0), 0)
        else:
            return max(data.get(index + step, 0) - data.get(index, 0), 0)

    def car_subtraction(self, load_cumulative, car_cumulative, step=PREDICT_STEP, interpolate_gaps=True, max_gap_minutes=60, smoothing_window=3, other=(), gaps=None, interrupted=()):
        """Deduct each measured increment once. Reconcile meter timing within its clock hour.

        Keep the existing call signature. The old moving median and neighbour
        search could omit a rise or use the same rise in several intervals.
        """
        if not car_cumulative and not any(other):
            return load_cumulative
        if not load_cumulative:
            return load_cumulative

        # Step 1: Fill gaps in car charging data with interpolation
        car_filled = dict(car_cumulative)

        if interpolate_gaps:
            car_minutes = sorted(car_cumulative.keys())
            for i in range(len(car_minutes) - 1):
                current_minute = car_minutes[i]
                next_minute = car_minutes[i + 1]
                gap = next_minute - current_minute

                if gap > step and gap <= max_gap_minutes:
                    # Interpolate linearly between the two points
                    current_value = car_cumulative[current_minute]
                    next_value = car_cumulative[next_minute]

                    for m in range(current_minute + step, next_minute, step):
                        # Linear interpolation
                        alpha = (m - current_minute) / (next_minute - current_minute)
                        car_filled[m] = current_value + alpha * (next_value - current_value)

        result = {}
        total = 0.0
        oldest = max(load_cumulative) // step * step
        result[oldest] = total
        # Work from oldest to newest. Unlike per-step clipping, scaling
        # positive residuals to the net preserves each hour's metered total.
        alignment = self.minutes_now % 60 // step * step
        while oldest:
            end = max(0, oldest - ((oldest - alignment - 1) % 60 + 1))
            if oldest - step in interrupted or end in interrupted:
                end = max(end, oldest - ((oldest - alignment - 1) % 30 + 1))
            minutes = range(oldest - step, end - step, -step)
            net = [self.get_from_incrementing(load_cumulative, i, step) - sum(self.get_from_incrementing(series, i, step) for series in (car_filled, *other) if series) for i in minutes]
            available = sum(max(value, 0) for value in net)
            balance = sum(net)
            if gaps is not None and (balance < -1e-7 or (balance < available - 1e-7 and not gaps.isdisjoint(minutes))):
                gaps.update(minutes)
            factor = max(0, balance) / available if available else 0
            for i, value in zip(minutes, net):
                total += max(value, 0) * factor
                result[i] = dp4(total)
            oldest = end
        return result

    def iboost_subtraction(self, load_cumulative, iboost_cumulative, step=PREDICT_STEP):
        """
        Subtract iBoost/diverter energy from cumulative load, step by step, flooring each step at zero.

        Both inputs and the result are {minute: cumulative_kwh} in backwards format (minute 0 = now, highest value).
        """
        result = {}
        if not load_cumulative:
            return result
        max_minute = max(load_cumulative.keys())
        max_minute = (max_minute // step) * step
        total_energy = 0.0
        for minute in range(max_minute, -step, -step):
            load_delta = self.get_from_incrementing(load_cumulative, minute, step, backwards=True)
            iboost_delta = self.get_from_incrementing(iboost_cumulative, minute, step, backwards=True)
            total_energy += max(0.0, load_delta - iboost_delta)
            result[minute] = dp4(total_energy)
        return result

    def iboost_subtract_active(self):
        """True when iBoost/diverter energy is to be subtracted from load history, re-read so a switch change is picked up without a restart."""
        return bool(self.get_arg("iboost_energy_subtract", True) and self.get_arg("iboost_energy_today", default=None, indirect=False))

    def subtraction_covered(self, name, series, needed):
        """
        How many minutes back a series subtracted from the load really covers, warning once while that is short of needed.

        Load older than this still holds the energy that should have been taken out of it, so it must not be stored (GH#6263).
        A setting that names no sensor subtracts nothing, so it leaves all the load covered.
        """
        entities = self.load_exclude_ids() if name == "load_exclude_energy" else self.get_arg(name, None, indirect=False)
        if isinstance(entities, dict):
            entities = list(entities.values())
        elif not isinstance(entities, list):
            entities = [entities]
        # An re: pattern still here has matched no sensor, so like None it names none
        if not any(is_entity_id(entity) and not entity.startswith("re:") for entity in entities):
            return float("inf")

        if not series:
            covered = 0
        elif isinstance(series, MinuteArray) and series.covered_minutes is not None:
            covered = series.covered_minutes
        else:
            covered = max(series.keys())

        if needed - covered < COVERAGE_WARN_MINUTES:
            self.coverage_warned.discard(name)
        elif name not in self.coverage_warned:
            self.coverage_warned.add(name)
            self.log(
                "Warn: ML Component: {} ({}) covers {:.1f} of the {:.1f} days of load history, so the rest is not stored for training as that energy cannot be taken out of it. Check each sensor exists and is recorded".format(
                    name, entities, covered / (24 * 60), needed / (24 * 60)
                )
            )
        return covered

    def find_unmetered_charging(self, load_measured, load_filled, car_energy, max_minute):
        """
        Find the load that fill_load_from_power() put in a gap while the car was charging and its meter had stopped too (GH#6263).

        load_power includes the car, so when Home Assistant is down while the car charges the fill adds the charging, and the
        car series, as good as flat over the same gap, cannot take it out. A gap is a flat run of the measured load long
        enough for the fill to act on. It is unmetered from the step where the car's meter stops, through to its end, if the
        filled load does not drop with the meter: over the next half hour it still holds most of the charging seen just before
        the gap, on top of what the house was using then. A car whose meter kept going, or that had really stopped, is left
        alone. The steps at either side of the unmetered part are only partly in it, so go with it.

        Returns {minute: the charging in that step in kWh}.
        """

        def car_step(minute):
            """The car's metered energy in one step."""
            return self.get_from_incrementing(car_energy, minute, PREDICT_STEP)

        def other_load(minutes):
            """The mean energy a step in the filled load that the car's meter does not account for."""
            return sum(self.get_from_incrementing(load_filled, minute, PREDICT_STEP) - car_step(minute) for minute in minutes) / len(minutes)

        gap_size = max(self.get_arg("load_filter_threshold", self.plan_interval_minutes), PREDICT_STEP)
        unmetered = {}
        gap = []
        for minute in range(0, max_minute + PREDICT_STEP, PREDICT_STEP):
            if minute < max_minute and self.get_from_incrementing(load_measured, minute, PREDICT_STEP) == 0:
                gap.append(minute)
                continue
            # The gap can also take in part of the step at each end, which is then not flat
            if gap and (len(gap) + 2) * PREDICT_STEP > gap_size:
                newest, oldest = gap[0], gap[-1]
                # The half hour before the gap; a gap that reaches the oldest load has none, and is not filled either
                before = range(oldest + PREDICT_STEP, min(oldest + PREDICT_STEP + 30, max_minute), PREDICT_STEP)
                charging = max((car_step(step) for step in before), default=0.0)
                if charging >= GAP_CHARGING_MIN_KW * PREDICT_STEP / 60.0:
                    house = max(other_load(before), 0.0)
                    for step in reversed(gap):
                        # Only where the meter stops, so load the house adds later is not taken for a car that had stopped
                        meter_stops = car_step(step) < charging / 2 and (step == oldest or car_step(step + PREDICT_STEP) >= charging / 2)
                        if meter_stops and other_load(range(step, max(step - 30, newest - PREDICT_STEP), -PREDICT_STEP)) >= house + charging / 2:
                            for unmetered_step in range(max(newest - PREDICT_STEP, 0), step + 2 * PREDICT_STEP, PREDICT_STEP):
                                unmetered[unmetered_step] = charging
                            break
            gap = []
        return unmetered

    def keep_clean_load(self, load_energy, covered, load_minutes_now, gaps):
        """
        Leave out the load rows that still hold energy that should have been subtracted, so they are never stored (GH#6263).

        These are the rows older than covered and those in load_unmetered. Estimates of the last day's are kept to predict
        from, as the predictor reads a missing row as no load at all. The load so far today is worked out again if any of
        them are from today, using the row already stored where there is one.

        Returns (the rows to store, load_minutes_now).
        """
        clean = {}
        estimates = {}
        for minute, energy in load_energy.items():
            if minute in self.load_unmetered:
                estimates[minute] = dp4(max(energy - self.load_unmetered[minute], 0.0))
            elif minute + PREDICT_STEP > covered or minute in gaps:
                # Never pass gross charging through as a household estimate. The scheduler also
                # withholds the forecast if a recent row cannot be recovered from stored data.
                estimates[minute] = (self.load_data or {}).get(minute + 24 * 60, 0.0)
            else:
                clean[minute] = energy
        if not estimates:
            return clean, load_minutes_now

        # A cold database may still have a measured lag in this very read.
        for minute in estimates:
            if minute not in self.load_unmetered and minute + 24 * 60 in clean:
                estimates[minute] = clean[minute + 24 * 60]
        lookback_minutes = (LOOKBACK_STEPS + 1) * CHUNK_MINUTES
        self.load_data_estimates = {minute: energy for minute, energy in estimates.items() if minute < lookback_minutes}

        minutes_today = self.minutes_since_day_start()
        if min(estimates) < minutes_today:
            stored = {minute: energy for minute, energy in (self.load_data or {}).items() if minute not in self.load_unmetered}
            rows = {**estimates, **stored, **clean}
            load_minutes_now = dp4(sum(rows.get(minute, 0.0) for minute in range(0, minutes_today, PREDICT_STEP)))
        return clean, load_minutes_now

    def load_exclude_ids(self):
        """
        The entity ids taken out of the load history: load_exclude_energy's, and heat_pump_energy too while the heat-pump
        forecast adds it back on top (#6157), as Fetch.load_exclude_entities() does. Fetch warns about a badly formed
        setting, so it is read quietly here.
        """
        load_exclude = self.get_arg("load_exclude_energy", None, indirect=False)
        exclude_entities, _ = load_exclude_entity_ids(load_exclude)
        heat_pump_applied = heat_pump_forecast_applied(self.get_arg("heat_pump_forecast_enable", False), self.get_arg("heat_pump_forecast_shadow", True))
        heat_pump_ids = heat_pump_meters(self.get_arg("heat_pump_energy", None, indirect=False), load_exclude)
        return exclude_entities + heat_pump_exclude_ids(heat_pump_applied, heat_pump_ids, exclude_entities)

    def car_subtract_ids(self):
        """The car_charging_energy entity ids taken out of the load history, empty while car energy is not being subtracted."""
        if not self.get_arg("car_charging_hold", True) or not self.get_arg("car_energy_reported_load", True):
            return []
        return self.configured_entity_ids("car_charging_energy")

    def iboost_subtract_ids(self):
        """The iboost_energy_today entity ids taken out of the load history, empty while iBoost energy is not being subtracted."""
        return self.configured_entity_ids("iboost_energy_today") if self.iboost_subtract_active() else []

    def configured_entity_ids(self, name):
        """The entity ids in a setting that holds a sensor or a list of them."""
        value = self.get_arg(name, None, indirect=False)
        values = [value] if isinstance(value, str) else (value if isinstance(value, list) else [])
        return [entity for entity in values if isinstance(entity, str)]

    def load_exclude_changed(self, metadata):
        """
        The entity ids whose energy is in the saved load history but not in fresh fetches, or the other way round.

        A sensor also in car_charging_energy or iboost_energy_today is removed either way, so moving it between them and
        load_exclude_energy or heat_pump_energy is not a change. A file saved before this was recorded is only compared on
        the heat pump: that forecast is added back on top, so history that still holds the heat pump would count it twice.
        """
        current = set(self.load_exclude_ids())
        if "load_excluded" not in metadata:
            applied = heat_pump_forecast_applied(self.get_arg("heat_pump_forecast_enable", False), self.get_arg("heat_pump_forecast_shadow", True))
            already, _ = load_exclude_entity_ids(self.get_arg("load_exclude_energy", None, indirect=False))
            return sorted(current - set(already)) if applied else []
        saved = set(metadata["load_excluded"])
        current_all = current | set(self.car_subtract_ids()) | set(self.iboost_subtract_ids())
        saved_all = saved | set(metadata.get("load_car_subtracted", [])) | set(metadata.get("load_iboost_subtracted", []))
        return sorted((current - saved_all) | (saved - current_all))

    def discard_model(self):
        """Forget the trained model, so the next training starts afresh rather than fine-tuning weights learnt from other data."""
        self.predictor = LoadPredictor(log_func=self.log, learning_rate=self.ml_learning_rate, max_load_kw=self.ml_max_load_kw, weight_decay=self.ml_weight_decay, dropout_rate=self.ml_dropout_rate)
        self.initial_training_done = False
        self.model_valid = False
        self.model_status = "not_initialized"
        self.last_train_time = None

    def _pv_snapshot(self, entity, rows, now):
        """Check Recorder against the current reading, keeping the prefix at the calculation clock."""
        if not rows:
            return {}
        current = self.get_state_wrapper(entity, raw=True)
        try:
            last = str2time(rows[-1]["last_updated"])
            if not isinstance(current, dict) or not (last <= str2time(current.get("last_updated") or current["last_changed"]) <= max(last, now)):
                return {}
            if float(current["state"]) != float(rows[-1]["state"]):
                return {}
            if last <= now:
                return current
            # The recorder returned a later change. Do not use that change
            # or its timestamp as confirmation for the earlier calculation.
            return next((item for item in reversed(rows) if str2time(item["last_updated"]) <= now), {})
        except (KeyError, ValueError, TypeError, AttributeError):
            return {}

    def _pv_watts(self, entity, days, asof):
        """Read positive, zero and unavailable power separately up to the fetch cutoff."""
        history = self.get_history_wrapper(entity, days=days, required=False)
        if not history or not history[0]:
            return [], []
        if not self._pv_snapshot(entity, history[0], asof):
            return [], []
        times, watts = [], []
        for row in history[0]:
            stamp = str2time(row["last_updated"])
            if stamp > asof:
                continue
            if times and stamp <= times[-1]:
                return [], []
            times.append(stamp)
            try:
                value = float(row["state"]) * {"W": 1, "kW": 1000}[row["attributes"]["unit_of_measurement"]]
            except (ValueError, TypeError, KeyError):
                value = None
            # A restored identical state can close a brief interruption.
            if value == 0 and len(watts) >= 2 and watts[-2:] == [0, None] and stamp - times[-2] < timedelta(minutes=PREDICT_STEP):
                del times[-2]
                watts.pop()
            watts.append(value if value is not None and math.isfinite(value) and value >= 0 else None)
        return times, watts

    def _check_solar(self, check, records, power, days, asof, cumulative):
        """Distinguish a daily rollover after zero power from missing afternoon energy."""
        from bisect import bisect_right

        if not records or (not check.resets and not check.quiet and not check.held and cumulative.get(0, 0) > 0):
            return
        times, watts = self._pv_watts(power, days, asof)
        if not times or watts[-1] is None:
            if check.resets or check.quiet or check.held:
                check.gaps.add(0)
            return

        def below_tick(start, end):
            """Bound measured energy over a tail without replacing any counter increment."""
            left = bisect_right(times, start) - 1
            right = bisect_right(times, end)
            if left < 0 or None in watts[left:right] or not math.isfinite(quantum):
                return False
            ends = times[left + 1 : right] + [end]
            return sum(w * (b - max(start, a)).total_seconds() for a, w, b in zip(times[left:right], watts[left:right], ends)) < quantum * 3600

        # Use power only as a cross-check. Never replace a measured counter increment.
        last = previous_unit = None
        quantum = float("inf")
        today = asof.astimezone(self.local_tz).date()
        for row in records:
            stamp = str2time(row["last_updated"])
            try:
                value = float(row["state"])
            except (ValueError, TypeError):
                continue
            unit = row["attributes"].get("unit_of_measurement")
            if value < 0 or unit not in ("kWh", "Wh") or (previous_unit and previous_unit != unit):
                check.depth = 0
                return
            previous_unit = unit
            if last and value > last[1]:
                quantum = min(quantum, (value - last[1]) * (1000 if unit == "kWh" else 1))
            if last and value < last[1]:
                local = stamp.astimezone(self.local_tz)
                first = max(0, int((check.now - stamp.replace(second=0, microsecond=0)).total_seconds() // 300) * PREDICT_STEP)
                end = math.ceil((check.now - last[0]).total_seconds() / 60)
                right = bisect_right(times, stamp)
                left = right - 1
                while left > 0 and watts[left - 1] == 0:
                    left -= 1
                stop = right
                while stop < len(times) and watts[stop] == 0:
                    stop += 1
                inactive = left > 0 and watts[left] == 0 and watts[left - 1] and below_tick(last[0], stamp) and last[0] - times[left] <= timedelta(minutes=30)
                if inactive and times[left] > last[0]:
                    inactive = min(times[left] - last[0], stamp - times[left]) >= timedelta(minutes=PREDICT_STEP)
                elif inactive and stop == left + 1:
                    inactive = left >= 3 and last[0] - times[left] >= timedelta(minutes=PREDICT_STEP) and all(watts[left - 3 : left]) and 2 * watts[left - 1] <= min(watts[left - 3 : left - 1])
                    inactive = inactive and below_tick(times[left] - timedelta(minutes=PREDICT_STEP), times[left])
                if inactive and stop - left > 1 and times[left + 1] < stamp:
                    inactive = all(b - a <= timedelta(minutes=PREDICT_STEP + 1) for a, b in zip(times[left:stop], times[left + 1 : stop + 1]))
                if inactive:
                    until = times[stop] if stop < len(times) else asof
                    inactive = until - times[left] < timedelta(days=1)
                    # Do not overwrite previously observed generation in
                    # the interior of an apparently silent interval.
                    start = max(0, math.ceil((check.now - until).total_seconds() / 300) * PREDICT_STEP)
                    if any((self.pv_data or {}).get(m, 0) > 0 for m in range(start, end - 30, PREDICT_STEP)):
                        inactive = False
                if value or local.hour or local.minute >= PREDICT_STEP or not inactive or (stop < len(times) and watts[stop] is None):
                    check.gaps.update(range(first, end, PREDICT_STEP))
                else:
                    check.resets.difference_update(range(first, end, PREDICT_STEP))
                    if stop < len(times) and first in cumulative and start > 0:
                        self.pv_nights.append((start, first, cumulative[first]))
                    elif stop == len(times):
                        check.quiet.difference_update(range(0, first, PREDICT_STEP))
            last = stamp, value
        if last:
            # Even a fresh zero after midnight cannot override a positive
            # power reading before the first coarse counter tick.
            if last[1] > 0 and last[0].astimezone(self.local_tz).date() == today and times[-1].astimezone(self.local_tz).date() < today:
                check.gaps.add(0)
            if last[1] == 0 and any(w and t.astimezone(self.local_tz).date() == today for t, w in zip(times, watts)):
                check.gaps.add(0)
            elif watts[-1] == 0 and asof - times[-1] < timedelta(days=1) and times[-1] <= last[0]:
                # A single fall from generating a full tick per step is not
                # evidence of a quiet tail. Protect it even before the reset.
                if last[1] > 0 and len(watts) > 1 and watts[-2] and not below_tick(times[-1] - timedelta(minutes=PREDICT_STEP), times[-1]):
                    check.gaps.add(0)
                # Only certify the tail after a metered tick with power already zero.
                check.quiet.difference_update(range(0, int((check.now - last[0]).total_seconds() // 60) + 1, PREDICT_STEP))

    async def _fetch_load_data(self):
        """
        Fetch and process load data from configured sensors.

        Load that still holds energy that should have been subtracted is left out of load_minutes_dict, which can leave it
        empty. load_data_estimates and load_unmetered are set to describe those rows.

        Returns:
            Tuple of (load_minutes_dict, age_days, load_minutes_now, pv_data, temperature_data, import_rates_data, export_rates_data)
            or (None, 0, 0, None, None, None, None) on failure
        """
        self.load_data_estimates = {}
        self.load_unmetered = {}
        self.incomplete_pv = False
        self.pv_estimates = {}
        self.estimated_history = False
        self.recovered_load = {}
        self.history_notes = []
        self.history_missing = 0
        if not self.ml_load_sensor:
            self.log("Warn: ML Component: No load sensor configured, cannot fetch load data")
            return None, 0, 0, None, None, None, None

        try:
            # Determine how many days of history to fetch, up to N days back
            days_to_fetch = max(self.ml_max_days_history, self.ml_min_days)
            if self.startup_fetch_days:
                # The saved history already covers the older days, so only fetch what it is missing
                days_to_fetch = min(days_to_fetch, self.startup_fetch_days)
                self.startup_fetch_days = None

            # Fetch load sensor history
            self.log("ML Component: Fetching {} days of load history from {}".format(days_to_fetch, self.ml_load_sensor))

            # Use the same reference time for the load, its gap warnings and all that is subtracted from it, even if the main loop advances the clock during a read.
            load_time = self.now_utc
            load_check = _MeterCoverage(load_time, self.get_state_wrapper)
            load_minutes, load_minutes_age = self.base.minute_data_load(load_time, "load_today", days_to_fetch, required_unit="kWh", load_scaling=1.0, interpolate=True, pad=False, check_history=load_check.channel("load"))
            history_days_wanted = days_to_fetch
            self.history_notes = load_check.notes
            if not load_minutes:
                self.log("Warn: ML Component: Failed to convert load history to minute data")
                return None, 0, 0, None, None, None, None
            # An N day read starts just inside N days, so N-1 whole days of load are kept. What is subtracted from the load is read
            # a day deeper than that, as reading it to the same depth would fall just short
            subtract_days = int(min(days_to_fetch, load_minutes_age + 1))
            days_to_fetch = min(days_to_fetch, load_minutes_age)
            load_measured = load_minutes
            load_window = int(min(max(load_minutes.keys()), days_to_fetch * 24 * 60))
            load_window = (load_window // PREDICT_STEP) * PREDICT_STEP
            covered = float("inf")  # Minutes back that every series subtracted from the load covers

            load_power_data = None
            if self.get_arg("load_power", default=None, indirect=False) and self.get_arg("load_power_fill_enable", True):
                # clean_increment=False: power sensors report instantaneous W, not cumulative kWh.
                # clean_incrementing_reverse would distort fluctuating power readings into an
                # ever-growing cumulative series, inflating fill_load_from_power gap-fills.
                # As for PV, the second read must not lose another whole day on a displaced clock.
                power_check = _MeterCoverage(load_time, self.get_state_wrapper, power=True)
                load_power_data, _ = self.base.minute_data_load(load_time, "load_power", history_days_wanted, required_unit="W", interpolate=True, pad=False, clean_increment=False, check_history=power_check.channel("power"))
                self.history_notes.extend(power_check.notes)
                if power_check.depth < load_window or not load_power_data or max(load_power_data) < load_window or (power_check.gaps and not load_check.resets and not load_check.gaps):
                    load_power_data = None
                    self.history_notes.append("optional power skipped")
                else:
                    load_check.gaps.update(power_check.gaps)
                load_minutes = self.base.fill_load_from_power(load_minutes, load_power_data, load_time=load_time)
            # A load counter reset may have independent measured power over its outage.
            # Only that span can use the native fill and unmetered charging checks.
            power_backed = load_check.resets.copy() if load_power_data else set()
            if power_backed:
                load_check.resets.clear()
            load_filled = load_minutes  # Kept as it was before anything is subtracted

            # Subtract iBoost/diverter energy as the standard load forecast does (get_filtered_load_window),
            # whether or not Predbat controls the diverter. Apply measured exclusions together before the threshold test.
            iboost_energy = {}
            if self.iboost_subtract_active():
                iboost_energy = self.base.minute_data_import_export(subtract_days, load_time, "iboost_energy_today", required_unit="kWh", mark_covered=True, check_history=load_check.channel("immersion"), spread_held=False)
                covered = min(covered, self.subtraction_covered("iboost_energy_today", iboost_energy, load_window))
                if iboost_energy:
                    self.log("ML Component: Applying iBoost energy subtraction")

            # Re-read car charging settings dynamically so switch changes are picked up without a restart.
            # Note: car_charging_from_battery does not affect EV subtraction from load history; it only controls
            # whether the battery is allowed to discharge for car charging in the prediction model.
            car_charging_hold = self.get_arg("car_charging_hold", True)
            car_energy_reported_load = self.get_arg("car_energy_reported_load", True)
            if not car_energy_reported_load:
                # Car energy is not part of the house load (outside CT clamp), so don't subtract it
                car_charging_hold = False
            car_charging_energy_scale = self.get_arg("car_charging_energy_scale", 1.0)
            self.log("ML Component: Car charging hold {}, car energy reported load {}".format(car_charging_hold, car_energy_reported_load))

            car_charging_energy = {}
            if self.get_arg("car_charging_energy", default=None, indirect=False):
                car_check = _MeterCoverage(load_time, self.get_state_wrapper)
                check_car = car_check.channel("ev") if car_charging_hold else None
                car_charging_energy = self.base.minute_data_import_export(subtract_days, load_time, "car_charging_energy", scale=car_charging_energy_scale, required_unit="kWh", mark_covered=True, check_history=check_car, spread_held=False)
                if car_charging_hold:
                    self.history_notes.extend(car_check.notes)
                    load_check.gaps.update(car_check.gaps)
                    load_check.quiet.update(car_check.quiet)
                    load_check.interrupted.update(car_check.interrupted)
                    covered = min(covered, car_check.depth, self.subtraction_covered("car_charging_energy", car_charging_energy, load_window))
                    load_check.gaps.update(car_check.resets - power_backed)
                    if car_charging_energy and load_power_data:
                        # Whole-house power cannot repair a simultaneous EV
                        # counter reset. Only use it for a demonstrably stopped
                        # charge. A later rise could equally be an EV restart.
                        overlap = car_check.resets & power_backed
                        threshold = GAP_CHARGING_MIN_KW * PREDICT_STEP / 60
                        for start in overlap:
                            if start + PREDICT_STEP in overlap:
                                continue
                            before = range(start + PREDICT_STEP, min(start + 30 + PREDICT_STEP, load_window), PREDICT_STEP)
                            charging = any(self.get_from_incrementing(car_charging_energy, m, PREDICT_STEP) >= threshold for m in before)
                            end = start
                            while end - PREDICT_STEP in overlap:
                                end -= PREDICT_STEP
                            # The boundary step itself can contain part of the earlier charge.
                            if not charging or end == start or any(self.get_from_incrementing(load_filled, m, PREDICT_STEP) >= threshold for m in range(end, start, PREDICT_STEP)):
                                load_check.gaps.update(range(end, start + PREDICT_STEP, PREDICT_STEP))
                        self.load_unmetered = self.find_unmetered_charging(load_measured, load_filled, car_charging_energy, load_window)
                        if self.load_unmetered:
                            self.log("ML Component: Not storing {} minutes of load filled from load_power while the car was charging but its meter had stopped".format(len(self.load_unmetered) * PREDICT_STEP))

            # Other loads the user takes out of the load history (load_exclude_energy), whatever car_charging_hold
            # is set to, as get_filtered_load_window does.
            exclude_entities = self.load_exclude_ids()
            # A sensor also subtracted as car or iBoost energy is left to that, so it is removed once (Fetch logs it).
            # Decided on the history actually loaded: a car or iBoost list with none is not subtracted, so must not take the sensor
            exclude_entities, _ = load_exclude_split(
                exclude_entities,
                self.get_arg("car_charging_energy", None, indirect=False) if car_charging_hold and car_charging_energy else None,
                self.get_arg("iboost_energy_today", None, indirect=False) if iboost_energy else None,
            )
            exclude_energy = {}
            if exclude_entities:
                # Padded, so a sensor with less history than another holds its oldest value rather than leaving a step
                # in the summed series that would read as one interval's worth of excluded energy
                exclude_energy = self.base.minute_data_import_export(subtract_days, load_time, exclude_entities, required_unit="kWh", mark_covered=True, check_history=load_check.channel("excluded"), spread_held=False)
                covered = min(covered, self.subtraction_covered("load_exclude_energy", exclude_energy, load_window))
                if exclude_energy:
                    if exclude_entities != self.load_exclude_logged:
                        self.log("ML Component: Removing load_exclude_energy {} from the load history".format(exclude_entities))
                        self.load_exclude_logged = exclude_entities

            max_minute = max(load_minutes.keys()) if load_minutes else 0
            max_minute = (max_minute // 5) * 5  # Align to 5-minute intervals
            load_minutes_new = {}

            measured_ev = car_charging_energy if car_charging_hold else {}
            if measured_ev or iboost_energy or exclude_energy:
                load_minutes = self.car_subtraction(load_minutes, measured_ev, other=(iboost_energy, exclude_energy), gaps=load_check.gaps, interrupted=load_check.interrupted)
            if measured_ev:
                load_minutes_new = load_minutes
                self.log("ML Component: Car charging subtraction applied, {} data points after subtraction".format(len(load_minutes_new)))
            else:
                # Filter car charging based on threshold if enabled
                total_load_energy = 0
                car_rate_per_minute = 0.0
                if car_charging_hold:
                    # The estimated car load is the car's charging rate capped at its own maximum (car_charging_max_rate)
                    # as Fetch does; both are read now, as either can change at runtime
                    car_rate_per_minute = self.car_rate_capped(0, float(self.get_arg("car_charging_rate", 7.5))) / 60.0
                for minute in range(max_minute, -PREDICT_STEP, -PREDICT_STEP):
                    car_delta = 0.0
                    if car_charging_hold:
                        load_now = self.get_from_incrementing(load_minutes, minute, PREDICT_STEP, backwards=True)
                        if load_now >= self.car_charging_threshold * PREDICT_STEP:
                            car_delta = car_rate_per_minute * PREDICT_STEP

                    # Work out load delta and subtract car delta
                    load_delta = self.get_from_incrementing(load_minutes, minute, PREDICT_STEP, backwards=True)
                    load_delta = max(0.0, load_delta - car_delta)

                    # Store at 5-minute intervals (ML only uses PREDICT_STEP data)
                    load_minutes_new[minute] = dp4(total_load_energy + load_delta)
                    total_load_energy += load_delta

            # Get current cumulative load value (excludes car and iBoost) before converting to per-step
            # Back to the real start of the day: the history is keyed by real minutes back from now (GH#5760)
            load_minutes_now = get_now_from_cumulative(load_minutes_new, self.minutes_since_day_start(), backwards=True)

            # Convert cumulative load data to per-5-min energy for the predictor
            # Positive keys: historical, minute 0 = most recent; energy = delta per PREDICT_STEP interval
            load_max_minute = max(load_minutes_new.keys()) if load_minutes_new else 0
            load_energy_per_step = {}
            for m in range(0, load_max_minute, PREDICT_STEP):
                energy = self.get_from_incrementing(load_minutes_new, m, PREDICT_STEP, backwards=True)
                load_energy_per_step[m] = dp4(energy)
            # A silent EV counter cannot account for a charging-sized residual.
            # Reuse the normal Predbat threshold as a veto, never a deduction.
            if measured_ev and car_check.held and self.car_charging_threshold > 0:
                if any(load_energy_per_step.get(m, 0) >= self.car_charging_threshold * PREDICT_STEP for m in range(0, car_check.held, PREDICT_STEP)):
                    load_check.gaps.update(range(0, car_check.held, PREDICT_STEP))
            load_check.gaps.update(load_check.resets)
            covered = min(covered, load_check.depth)
            doubtful = load_check.quiet | load_check.interrupted
            load_minutes_new, load_minutes_now = self.keep_clean_load(load_energy_per_step, covered, load_minutes_now, load_check.gaps | doubtful)
            for m in load_check.interrupted & self.load_data_estimates.keys():
                if m not in (self.load_data or {}) and m not in load_check.gaps and m + PREDICT_STEP <= covered:
                    if m < self.minutes_since_day_start():
                        load_minutes_now += load_energy_per_step[m] - self.load_data_estimates[m]
                    self.load_data_estimates[m] = load_energy_per_step[m]
            # A single fully reconciled half hour with a bracketed sub-step
            # interruption has measured net energy. Its internal timing is
            # adequate for inference only. Never mix in lag or stored rows.
            # Check the entire block even as its oldest steps leave the lookback.
            recent = load_check.interrupted & self.load_data_estimates.keys()
            if recent:
                start = min(recent)
                block = range(start, start + 30, PREDICT_STEP)
                clean = all(m in load_check.interrupted and m not in load_check.gaps and m not in load_check.quiet and m not in self.load_unmetered and m not in (self.load_data or {}) for m in block)
                if clean and max(recent) < start + 30 <= covered and start % 30 == load_time.minute % 30:
                    net = self.get_from_incrementing(load_filled, start, 30) - sum(self.get_from_incrementing(series, start, 30) for series in (measured_ev, iboost_energy, exclude_energy) if series)
                    # The two cumulative endpoints are rounded to four decimal places.
                    if net >= 0 and dp4(abs(sum(load_energy_per_step[m] for m in block) - net)) <= 0.0001:
                        self.recovered_load = {m: load_energy_per_step[m] for m in recent}
                        for m in recent:
                            del self.load_data_estimates[m]
            self.estimated_history = any(m in doubtful and m not in (self.load_data or {}) for m in self.load_data_estimates)

            # PV Data
            self.pv_nights = []
            if self.ml_pv_sensor:
                # Ask for the same days as the load. A history age is in whole days and can read a day short, so asking for
                # the load's age here would lose a second day, leaving none of the two fetched after a restart
                # The fetch clock can be a few minutes past the aligned
                # prediction step. Use the same observation cutoff on both streams.
                asof = getattr(self.base, "now_utc_real", None)
                if not isinstance(asof, type(load_time)) or not load_time <= asof < load_time + timedelta(minutes=PREDICT_STEP):
                    asof = load_time
                pv_states = {}
                pv_check = _MeterCoverage(load_time, lambda entity, raw: pv_states.get(entity, {}))
                pv_records = []
                check_pv = pv_check.channel("pv")

                def check_solar(entity, records):
                    """Retain original readings before minute_data modifies its working copy."""
                    pv_states[entity] = self._pv_snapshot(entity, records, asof)
                    # Fetch supplies a disposable list, just as for minute_data's glitch filter.
                    while records and str2time(records[-1]["last_updated"]) > asof:
                        records.pop()
                    pv_records.append([dict(r) for r in records])
                    return check_pv(entity, records)

                pv_data_hist, pv_minutes_age = self.base.minute_data_load(load_time, "pv_today", history_days_wanted, required_unit="kWh", load_scaling=1.0, interpolate=False, pad=False, check_history=check_solar)
                power = self.configured_entity_ids("pv_power")
                if pv_data_hist and len(power) == 1 and len(pv_records) == 1 and is_entity_id(power[0]):
                    if not all(pv_states.values()):
                        pv_check.gaps.add(0)
                    else:
                        self._check_solar(pv_check, pv_records[0], power[0], history_days_wanted, asof, pv_data_hist)
                elif pv_check.held:
                    # No paired power evidence for this stale PV tail.
                    pv_check.quiet.update(range(0, pv_check.held, PREDICT_STEP))
                self.history_notes.extend(pv_check.notes)
                pv_check.gaps.update(pv_check.resets)
                self.estimated_history |= any(m < 1440 and m not in (self.pv_data or {}) for m in pv_check.quiet)
                self.incomplete_pv = not pv_minutes_age or not pv_data_hist or 0 in pv_check.gaps or pv_check.depth < PREDICT_STEP
                # A history under a whole day old reads back empty, so none of the saved series is replaced
                pv_max_minute = min(max_minute, (max(pv_data_hist.keys()) // PREDICT_STEP) * PREDICT_STEP) if pv_data_hist and pv_minutes_age else 0
            else:
                pv_data_hist = {}
                pv_max_minute = 0
                self.pv_data = None  # The sensor was taken out of apps.yaml, so drop the PV history saved with it

            # Build per-minute cumulative PV history resampled to 30-min aligned boundaries.
            # This normalises the data regardless of how frequently the sensor is sampled.
            # Only the minutes the PV history covers are built: it can be shorter than the load's, and zeros for the rest
            # would replace the saved PV history when the two are merged.
            pv_data_cumulative = {}
            alignment = self.minutes_now % 30  # e.g. we are 17 minutes past a 30 minute boundary
            current_value = 0
            for minute_align in range(pv_max_minute - alignment, -30, -30) if pv_max_minute else []:
                new_value = pv_data_hist.get(minute_align, current_value)
                delta_per_minute = max(new_value - current_value, 0) / 30.0
                for m in range(29, -1, -1):
                    minute = minute_align + m
                    if 0 <= minute <= pv_max_minute:
                        pv_data_cumulative[minute] = dp4(new_value - (delta_per_minute * m))
                current_value = new_value

            for finish, first, baseline in self.pv_nights:
                # The normal smoother can otherwise spread the first morning
                # increment back to midnight, even after a subsequent fetch.
                lower = max(0, finish - (finish - alignment) % 30)
                if finish not in pv_data_cumulative or lower not in pv_data_cumulative:
                    continue
                edge = pv_data_hist.get(lower, baseline)
                for m in range(lower, first + 1, PREDICT_STEP):
                    pv_data_cumulative[m] = dp4(baseline + (edge - baseline) * max(finish - m, 0) / max(1, finish - lower))
            # Convert cumulative per-minute PV history to per-5-min energy
            # Positive keys: historical; minute 0 = most recent
            pv_data = {}
            pv_hist_max = max(pv_data_cumulative.keys()) if pv_data_cumulative else 0
            for m in range(0, pv_hist_max, PREDICT_STEP):
                if m in pv_check.gaps or m + PREDICT_STEP > pv_check.depth:
                    if m < 24 * 60 and m not in (self.pv_data or {}):
                        self.incomplete_pv = True
                    continue
                energy = self.get_from_incrementing(pv_data_cumulative, m, PREDICT_STEP, backwards=True)
                if m in pv_check.quiet:
                    if m < 1440 and energy > 0:
                        self.pv_estimates[m] = dp4(energy)
                    continue
                pv_data[m] = dp4(energy)

            pv_forecast_minute, pv_forecast_minute10, _ = self.base.fetch_pv_forecast()
            # Add future PV forecast as per-5-min energy with negative keys (negative = future)
            # key -5 = first future step (minutes_now .. minutes_now+4), -10 = second, etc.
            # pv_forecast_minute holds kWh per minute, so each step sums the PREDICT_STEP minutes it covers
            if pv_forecast_minute:
                max_minute = max(pv_forecast_minute.keys()) + PREDICT_STEP + 1
                for minute in range(self.minutes_now + PREDICT_STEP, max_minute, PREDICT_STEP):
                    step_energy = sum(pv_forecast_minute.get(step_minute, 0.0) for step_minute in range(minute - PREDICT_STEP, minute))
                    pv_data[-(minute - self.minutes_now)] = dp4(step_energy)

            # minute_data covers as many days ahead as back, so the temperature and rate forecasts are read over the prediction
            # horizon at least, however little history was fetched
            forecast_days = max(days_to_fetch, FORECAST_DAYS)

            # Temperature predictions
            temp_entity = "sensor." + self.prefix + "_temperature"
            temperature_info = self.get_state_wrapper(temp_entity, attribute="results")
            temperature_data = {}
            if isinstance(temperature_info, dict):
                data_array = []
                for key, value in temperature_info.items():
                    data_array.append({"state": value, "last_updated": key})

                # Load data from past and future predictions, base backwards around now_utc
                # We also get the last N days in the past to help the model learn the daily pattern
                temperature_data, _ = minute_data(
                    data_array,
                    forecast_days,
                    self.now_utc,
                    "state",
                    "last_updated",
                    backwards=True,
                    clean_increment=False,
                    smoothing=True,
                    divide_by=1.0,
                    scale=1.0,
                )
                self.log("ML Temperature data points: {}".format(len(temperature_data)))

            # Import and export prices
            # The results attribute only starts at yesterday's midnight, so it is not padded back over the rest of the
            # window: older minutes come from the rate history below or the stored database instead (#6147)
            import_entity = self.prefix + ".rates"
            export_entity = self.prefix + ".rates_export"
            import_rates_future = self.get_state_wrapper(import_entity, attribute="results")
            import_rates_data = {}
            if import_rates_future:
                data_array = []
                for key, value in import_rates_future.items():
                    data_array.append({"state": value, "last_updated": key})
                import_rates_data, _ = minute_data(
                    data_array,
                    forecast_days,
                    self.now_utc,
                    "state",
                    "last_updated",
                    backwards=True,
                    clean_increment=False,
                    smoothing=False,
                    divide_by=1.0,
                    scale=1.0,
                    pad=False,
                )
            export_rates_future = self.get_state_wrapper(export_entity, attribute="results")
            export_rates_data = {}
            if export_rates_future:
                data_array = []
                for key, value in export_rates_future.items():
                    data_array.append({"state": value, "last_updated": key})
                export_rates_data, _ = minute_data(
                    data_array,
                    forecast_days,
                    self.now_utc,
                    "state",
                    "last_updated",
                    backwards=True,
                    clean_increment=False,
                    smoothing=False,
                    divide_by=1.0,
                    scale=1.0,
                    pad=False,
                )

            # try to retrieve import and export rate history to detect rate-based load patterns
            # This is optional - it only adds features to the model, and Home Assistant has no history
            # for these entities unless its recorder is configured to store them
            import_rates_history = self.base.minute_data_import_export(days_to_fetch, self.now_utc, import_entity, scale=1.0, increment=False, smoothing=False, pad=False, required=False)
            export_rates_history = self.base.minute_data_import_export(days_to_fetch, self.now_utc, export_entity, scale=1.0, increment=False, smoothing=False, pad=False, required=False)

            # Merge import_rates_history with import_rates_data
            if import_rates_history is None:
                import_rates_history = {}
            if export_rates_history is None:
                export_rates_history = {}

            # Merge the two dicts, with import_rates_data (from minute_data) taking priority over import_rates_history (raw import)
            for minute in range(int(days_to_fetch * 24 * 60) - PREDICT_STEP, -PREDICT_STEP, -PREDICT_STEP):
                value = import_rates_history.get(max(minute - 3, 0), None)
                if value is not None and minute not in import_rates_data:
                    import_rates_data[minute] = value
                value = export_rates_history.get(max(minute - 3, 0), None)
                if value is not None and minute not in export_rates_data:
                    export_rates_data[minute] = value

            self.log("ML Component: Fetched {} load data points, {:.1f} days of history".format(len(load_minutes_new), days_to_fetch))
            if 0:
                with open("ml_load_debug.json", "w") as f:
                    json.dump(
                        {
                            "now_utc": self.now_utc.isoformat(),
                            "midnight_utc": self.midnight_utc.isoformat(),
                            "minutes_now": self.minutes_now,
                            "age_days": days_to_fetch,
                            "load_minutes_now": load_minutes_now,
                            "load_minutes": load_minutes_new,
                            "load_power": load_power_data,
                            "original_load_minutes": load_minutes,
                            "car_charging_energy": car_charging_energy,
                            "pv_data": pv_data,
                            "temperature_data": temperature_data,
                            "import_rates": import_rates_data,
                            "export_rates": export_rates_data,
                        },
                        f,
                        indent=2,
                    )
            # Only quiet, matching cumulative states may borrow stored lags. An absent
            # or broken series cannot be excused by a quiet meter on another path.
            self.history_missing = sum(m not in (self.load_data or {}) for m in self.load_data_estimates)
            if self.estimated_history and (0 in load_check.gaps or covered < PREDICT_STEP):
                # Quiet on one meter must not legitimise a failed sibling even
                # on a second read of the very same five-minute slot.
                self.estimated_history = False
            if self.estimated_history:
                for minute in self.load_data_estimates:
                    lag = minute + 24 * 60
                    measured_lag = lag in load_minutes_new or lag in (self.load_data or {})
                    if minute not in (self.load_data or {}) and (minute not in doubtful or minute in load_check.gaps or minute + PREDICT_STEP > covered or (not measured_lag and minute not in load_check.interrupted)):
                        self.estimated_history = False
                        break
            return load_minutes_new, days_to_fetch, load_minutes_now, pv_data, temperature_data, import_rates_data, export_rates_data

        except Exception as e:
            self.log("Error: ML Component: Failed to fetch load data: {}".format(e))
            self.log("Error: ML Component: {}".format(traceback.format_exc()))
            return None, 0, 0, None, None, None, None

    @staticmethod
    def _shift_channel(d, elapsed_minutes, max_minutes):
        """
        Shift historical {minute: value} keys (k >= 0) forward by elapsed time, dropping entries
        that fall beyond max_minutes. Negative keys (future data) are not shifted to avoid
        promoting future entries into persisted history.
        """
        if not d or elapsed_minutes <= 0:
            return d
        shift = round(elapsed_minutes / PREDICT_STEP) * PREDICT_STEP
        shifted = {}
        for k, v in d.items():
            # Only shift historical entries; future (negative) keys are ignored here and should be re-fetched
            if k < 0:
                continue
            new_k = k + shift
            if new_k < max_minutes:
                shifted[new_k] = v
        return shifted

    @staticmethod
    def _merge_channel(old, new):
        """Merge two channel dicts, with new values taking priority over old."""
        if old:
            merged = dict(old)
            merged.update(new)
            return merged
        return new

    def _recompute_age_days(self):
        """Recompute load_data_age_days from the actual extent of load_data keys."""
        if self.load_data:
            self.load_data_age_days = max(self.load_data.keys()) // (24 * 60)

    def _shift_fetch_data(self):
        """
        Shift existing in-memory channel dicts by the time elapsed since the last fetch to keep keys anchored to 'minutes ago from now'.
        """
        max_history_minutes = self.load_ml_database_days * 24 * 60 if self.load_ml_database_days else self.ml_max_days_history * 24 * 60

        if self.last_data_fetch:
            elapsed = (self.now_utc - self.last_data_fetch).total_seconds() / 60.0
            self.load_data = self._shift_channel(self.load_data, elapsed, max_history_minutes)
            self.pv_data = self._shift_channel(self.pv_data, elapsed, max_history_minutes)
            self.temperature_data = self._shift_channel(self.temperature_data, elapsed, max_history_minutes)
            self.import_rates_data = self._shift_channel(self.import_rates_data, elapsed, max_history_minutes)
            self.export_rates_data = self._shift_channel(self.export_rates_data, elapsed, max_history_minutes)
            self._recompute_age_days()
            # Update the reference time so the same elapsed interval is not applied more than once
            self.last_data_fetch = self.now_utc

    def _merge_fetch_data(self, load_data, age_days, load_minutes_now, pv_data, temperature_data, import_rates_data, export_rates_data):
        """
        Merge newly fetched data with existing in-memory data
        """
        self.load_data = self._merge_channel(self.load_data, load_data)
        self.pv_data = self._merge_channel(self.pv_data, pv_data) if pv_data else self.pv_data
        self.temperature_data = self._merge_channel(self.temperature_data, temperature_data) if temperature_data else self.temperature_data
        self.import_rates_data = self._merge_channel(self.import_rates_data, import_rates_data) if import_rates_data else self.import_rates_data
        self.export_rates_data = self._merge_channel(self.export_rates_data, export_rates_data) if export_rates_data else self.export_rates_data
        self._recompute_age_days()
        self.load_minutes_now = load_minutes_now
        self.load_minutes_now_time = self.now_utc
        self.last_data_fetch = self.now_utc
        self.data_ready = True

    async def _do_fetch(self):
        """
        Shift the in-memory data to 'now', fetch fresh sensor history and merge the two.

        Re-anchors every channel plus the load_minutes_now baseline to the current time,
        so anything computed afterwards (predictions, published entity) uses data that
        belongs to the same moment as self.minutes_now.
        """
        async with self.data_lock:
            self._shift_fetch_data()
            anchor = self.now_utc
            load_data, age_days, load_minutes_now, pv_data, temperature_data, import_rates_data, export_rates_data = await self._fetch_load_data()
            if self.now_utc != anchor:
                # A single retry prevents a slow read from persisting a
                # mixed-time snapshot one step later than its measurements.
                self._shift_fetch_data()
                anchor = self.now_utc
                load_data, age_days, load_minutes_now, pv_data, temperature_data, import_rates_data, export_rates_data = await self._fetch_load_data()
                if self.now_utc != anchor:
                    return False
            usable = False
            if load_data is not None:
                # Store verified rows independently of prediction eligibility. Keep
                # previously accepted rows if the latest read cannot be used.
                complete = (0 in load_data or 0 in self.recovered_load) and self.load_data_estimates.keys() <= (self.load_data or {}).keys()
                usable = not getattr(self, "incomplete_pv", False) and (getattr(self, "estimated_history", False) or complete)
                if not usable:
                    load_data = {m: v for m, v in load_data.items() if m not in (self.load_data or {})}
                    pv_data = {} if self.incomplete_pv else {m: v for m, v in (pv_data or {}).items() if m not in (self.pv_data or {})}
                if self.load_data and self.load_unmetered:
                    # Nothing ever measured these, so a row an earlier fetch stored for one holds the charging too
                    self.load_data = {minute: energy for minute, energy in self.load_data.items() if minute not in self.load_unmetered}
                self._merge_fetch_data(load_data, age_days, load_minutes_now, pv_data, temperature_data, import_rates_data, export_rates_data)
                if not usable and load_data and self.load_ml_database_days and self.database_history_loaded:
                    await self.save_database_history()
            else:
                self.log("Warn: ML Component: Failed to fetch load data, no data was returned.")
        self.log("ML Component: Data fetch completed, load data age {:.1f} days, {} data points".format(self.load_data_age_days, len(self.load_data) if self.load_data else 0))

        ready = bool(usable and (not self.load_unmetered or min(self.load_unmetered) >= 24 * 60))
        if not ready or getattr(self, "estimated_history", False):
            status = "estimated" if ready else "incomplete"
            details = " ".join(getattr(self, "history_notes", []))
            missing = getattr(self, "history_missing", 0)
            pv = getattr(self, "incomplete_pv", False)
            self.log(f"ML Component: {status} recent unstored={missing} incomplete_pv={pv} unmetered={len(self.load_unmetered)} {details}")
        return ready

    def _withdraw_forecast(self, reason):
        """Clear both the internal result and the sensor consumed by Fetch before returning."""
        entity = "sensor." + self.prefix + "_load_ml_forecast"
        clear = self.current_predictions or self.initial_training_done or self.get_state_wrapper(entity, raw=True)
        self.current_predictions = {}
        self.model_valid = False
        self.model_status = reason
        self.log("Warn: ML Component: Withholding forecast ({})".format(reason))
        if clear:
            self.dashboard_item(entity, state=reason, attributes={"results": {}, "friendly_name": "ML Load Forecast"}, app="load_ml")
            self.dashboard_item("sensor." + self.prefix + "_load_ml_stats", state="unavailable", attributes={"status": reason, "friendly_name": "ML Load Stats", "unit_of_measurement": "kWh"}, app="load_ml")
        self.update_success_timestamp()
        return True

    def get_current_prediction(self):
        """
        Returns the current ML load predictions.

        Output format:
            Dict of {minute: cumulative_kwh}
        """
        return self.current_predictions

    def _log_prediction_input_table(self, now_utc):
        """
        Log a compact table of the last 288 five-minute samples (24 hours) used as input to the prediction.

        Each row shows: datetime | load(kWh) | pv(kWh) | temp(°C) | import(p/kWh) | export(p/kWh)
        Keys in the data dicts are minutes-ago from now (0 = most recent, 5 = 5 min ago, etc.).
        """
        LOOKBACK_ROWS = 288  # 24 hours at 5-min resolution
        STEP = 5

        self.log("ML Component: Prediction input table (last 24h, oldest first):")
        self.log("  {:<20} {:>10} {:>10} {:>8} {:>14} {:>14}".format("datetime", "load(kWh)", "pv(kWh)", "temp(C)", "import(p/kWh)", "export(p/kWh)"))

        for i in range(LOOKBACK_ROWS - 1, -1, -1):
            minutes_ago = i * STEP
            row_time = now_utc - timedelta(minutes=minutes_ago)
            load_val = self.load_data.get(minutes_ago, 0.0) if self.load_data else 0.0
            pv_val = self.pv_data.get(minutes_ago, 0.0) if self.pv_data else 0.0
            temp_val = self.temperature_data.get(minutes_ago, 0.0) if self.temperature_data else 0.0
            import_val = self.import_rates_data.get(minutes_ago, 0.0) if self.import_rates_data else 0.0
            export_val = self.export_rates_data.get(minutes_ago, 0.0) if self.export_rates_data else 0.0
            self.log("  {:<20} {:>10.4f} {:>10.4f} {:>8.1f} {:>14.4f} {:>14.4f}".format(row_time.strftime("%Y-%m-%d %H:%M"), load_val, pv_val, temp_val, import_val, export_val))

    def _get_predictions(self, now_utc, midnight_utc, exog_features=None):
        """
        Get current predictions for integration with load_forecast.

        Called from fetch.py to retrieve ML predictions.

        Args:
            now_utc: Current UTC timestamp
            midnight_utc: Today's midnight UTC timestamp
            exog_features: Optional dict with future exogenous data

        Returns:
            Dict of {minute: cumulative_kwh} or empty dict on fallback
        """
        self.current_predictions = {}
        if not self.ml_enable:
            self.log("ML Component: ML forecasting disabled, returning empty predictions")
            return {}

        if not self.data_ready:
            self.log("ML Component: No load data available for prediction")
            return {}

        if not self.model_valid:
            self.log("ML Component: Model not valid ({}), returning empty predictions".format(self.model_status))
            return {}

        # Generate predictions using current model
        try:
            self.log("ML Component: Generating predictions load data age {:.1f} days, {} data points".format(self.load_data_age_days, len(self.load_data) if self.load_data else 0))
            if 0:
                self._log_prediction_input_table(now_utc)
            # Stored rows win, the estimates only fill recent rows that could not be stored
            predictions = self.predictor.predict(
                self._merge_channel({**self.load_data_estimates, **self.recovered_load}, self.load_data),
                now_utc,
                midnight_utc,
                pv_minutes=self._merge_channel(getattr(self, "pv_estimates", {}), self.pv_data or {}),
                temp_minutes=self.temperature_data,
                import_rates=self.import_rates_data,
                export_rates=self.export_rates_data,
                exog_features=exog_features,
            )

            if predictions:
                self.current_predictions = predictions
                self.log("ML Component: Generated {} predictions (total {:.2f} kWh over 48h)".format(len(predictions), max(predictions.values()) if predictions else 0))
            else:
                self.log("ML Component: Predictor returned no predictions")

            return self.current_predictions

        except Exception as e:
            self.log("Error: ML Component: Prediction failed: {}".format(e))
            return {}

    async def run(self, seconds, first):
        """
        Main component loop - handles data fetching, training and prediction cycles.

        Args:
            seconds: Seconds since component start
            first: True if this is the first run

        Returns:
            True if successful, False otherwise
        """
        if not self.ml_enable:
            self.api_started = True
            return True

        # While a due fit is deferred, keep the normal refresh cadence.
        deferred = bool(self.recovered_load) or self.model_status in ("fallback_incomplete_history", "estimated_history") or (self.model_status == "fallback_stale" and self.initial_training_done)
        if deferred and not first and seconds % PREDICTION_INTERVAL_SECONDS:
            if self.model_status in ("active", "estimated_history"):
                valid, reason = self.predictor.is_valid(validation_threshold=self.ml_validation_threshold, max_age_hours=self.ml_max_model_age_hours)
                if not valid:
                    return self._withdraw_forecast("fallback_" + reason)
            self.update_success_timestamp()
            return True

        # Determine if training is needed
        is_initial = not self.initial_training_done

        # Retrain if the model is older than the retrain interval (rather than on a fixed tick)
        retrain_age_seconds = (self.now_utc - self.last_train_time).total_seconds() if self.last_train_time else self.ml_retrain_interval_seconds
        should_train = not first and (retrain_age_seconds >= self.ml_retrain_interval_seconds)

        # Fetch fresh load data periodically (every N minutes)
        should_fetch = first or should_train or ((seconds % PREDICTION_INTERVAL_SECONDS) == 0)

        # Load database
        if not self.database_history_loaded and self.load_ml_database_days:
            async with self.data_lock:
                await self.load_database_history()
            is_initial = not self.initial_training_done  # loading can discard the model with the history
            should_fetch = True
            # A saved history that already spans the whole window needs only the days since it was saved, plus one of overlap
            if self.data_ready and self.last_data_fetch and self.load_data_age_days >= max(self.ml_max_days_history, self.ml_min_days):
                self.startup_fetch_days = max(0, (self.now_utc - self.last_data_fetch).days) + 2

        if should_fetch:
            # Shift existing data to keep it anchored to 'minutes ago from now' before fetching new data, so that we can merge them and preserve historical depth even if the fetch returns limited history
            if await self._do_fetch() is False:
                self.log("ML Component: Waiting for load data from sensors")
                return self._withdraw_forecast("fallback_incomplete_history")

        if getattr(self, "estimated_history", False) or self.recovered_load:
            should_train = should_train and not is_initial and self._new_training_window()
            if self.estimated_history:
                self.model_status = "estimated_history"

        # Check if we have data
        if not self.data_ready:
            self.log("ML Component: Waiting for load data from sensors")
            return True  # Not an error, just waiting

        # Check if we have enough data
        if self.load_data_age_days < self.ml_min_days:
            self.model_status = "insufficient_data"
            self.model_valid = False
            self.log("ML Component: Insufficient data ({:.1f} days, need {})".format(self.load_data_age_days, self.ml_min_days))
            return self._withdraw_forecast(self.model_status)

        if is_initial:
            if should_train:
                self.log("ML Component: Starting initial training")
            else:
                if getattr(self, "estimated_history", False):
                    return self._withdraw_forecast("fallback_incomplete_history")
                self.log("ML Component: Initial training is required, delaying until component has started")
                if self.model_status == "fallback_stale":
                    return self._withdraw_forecast(self.model_status)
                # Deferring is healthy: without a success timestamp components.is_alive() reads the
                # component as dead and the next plan run reports it as a component error until
                # training starts on the following tick (e.g. after a MODEL_VERSION bump).
                self.update_success_timestamp()
                return True
        elif should_train:
            self.log("ML Component: Starting fine-tune training ({:g}h interval), model age is {} hours".format(self.ml_retrain_interval_seconds / 3600.0, retrain_age_seconds / 3600.0))
        elif should_fetch:
            # If not training either then no need to print anything
            self.log("ML Component: No training needed, model age is {} hours".format(dp2(retrain_age_seconds / 3600.0)))

        if should_train or should_fetch:
            # Set load_ml_calculating across all NumPy-heavy work (training + predict + save). This used
            # to gate the plan's multiprocessing pool off while NumPy threads were active (fork() is
            # unsafe with live threads); the pool is gone, so this is now purely a status flag surfaced
            # via is_calculating() and logged by calculate_plan().
            if self.base.prediction_started:
                self.log("ML Component: Waiting for current prediction cycle to complete before running ML work")
                while self.base.prediction_started:
                    await asyncio.sleep(0.5)
            try:
                self.load_ml_calculating = True

                if should_train:
                    self.log("ML Component: Doing training...")
                    await self._do_training(is_initial)

                    # Training can run for many minutes, during which the data fetched above
                    # goes stale - both the lookback window feeding the prediction and the
                    # load_minutes_now baseline still refer to the pre-training time. Re-fetch
                    # so everything is anchored to the current time again. Without this a
                    # training run that straddles midnight publishes yesterday's daily total
                    # as today's baseline, inflating the forecast by a whole day of load.
                    stale_minutes = (self.now_utc - self.last_data_fetch).total_seconds() / 60.0 if self.last_data_fetch else 0
                    if stale_minutes >= PREDICT_STEP:
                        self.log("ML Component: Data is {:.0f} minutes stale after training, re-fetching before prediction".format(stale_minutes))
                        if await self._do_fetch() is False:
                            return self._withdraw_forecast("fallback_incomplete_history")

                # Update model validity status
                self._update_model_status()

                if should_fetch:
                    # Get predictions for the current cycle (will be used by fetch.py to publish forecast entity)
                    if self.model_valid and getattr(self, "estimated_history", False):
                        self.model_status = "estimated_history"
                    if self._get_predictions(self.now_utc, self.midnight_utc):
                        self._publish_entity()
                    else:
                        self._withdraw_forecast("fallback_prediction" if self.model_valid else self.model_status)
                    self.log("ML Component: Prediction cycle completed")

                    # Write database if enabled (uses np.savez_compressed - keep inside guard)
                    # The two estimate dictionaries are inference-only. The
                    # database already represents holes explicitly with NaN.
                    if self.load_ml_database_days and (not getattr(self, "estimated_history", False) or any(0 <= m < PREDICTION_INTERVAL_SECONDS // 60 for m in self.load_data)):
                        await self.save_database_history()

            except Exception:
                self.log("Error: ML Component: Failed during ML work: {}".format(traceback.format_exc()))
                self._withdraw_forecast("fallback_prediction")
            finally:
                self.load_ml_calculating = False
        else:
            # Update model validity status when no ML work needed
            self.load_ml_calculating = False
            self._update_model_status()

        self.update_success_timestamp()
        return True

    async def save_database_history(self):
        """Save historical channel data to a compact compressed binary file.

        Each channel (load, pv, temp, import_rate, export_rate) is stored as a dense
        float32 array indexed by step number (index i = minute i*PREDICT_STEP from now).
        A JSON metadata blob captures the save timestamp and schema version so that on
        reload we can shift the arrays to align them with the current time.

        Only historical (positive-key) data is persisted; future forecast values
        (negative keys in pv_data) are always re-fetched fresh.
        """
        if not self.database_filepath or not self.load_data:
            return

        max_steps = self.load_ml_database_days * 24 * 60 // PREDICT_STEP

        def dict_to_array(data_dict):
            """Convert sparse {minute: value} dictionary into a fixed-size numpy array."""
            arr = np.full(max_steps, np.nan, dtype=np.float32)
            if data_dict:
                for minute, value in data_dict.items():
                    # Only persist historical data (non-negative integer keys)
                    if isinstance(minute, int) and minute >= 0:
                        idx = minute // PREDICT_STEP
                        if 0 <= idx < max_steps and value is not None:
                            try:
                                val = float(value)
                                if np.isfinite(val):
                                    arr[idx] = val
                            except (ValueError, TypeError):
                                pass
            return arr

        total_steps = len(self.load_data) if self.load_data else 0

        metadata = json.dumps(
            {
                "version": DATABASE_VERSION,
                "saved_utc": (self.last_data_fetch or self.now_utc).isoformat(),
                "step_minutes": PREDICT_STEP,
                "n_steps": total_steps,
                "age_days": float(self.load_data_age_days),
                "nan_sentinel": True,
                "iboost_subtracted": self.iboost_subtract_active(),
                "load_excluded": self.load_exclude_ids(),
                "load_car_subtracted": self.car_subtract_ids(),
                "load_iboost_subtracted": self.iboost_subtract_ids(),
            }
        )

        save_kwargs = dict(
            metadata_json=np.array(metadata),
            load=dict_to_array(self.load_data),
            pv=dict_to_array(self.pv_data),
            temp=dict_to_array(self.temperature_data),
            import_rate=dict_to_array(self.import_rates_data),
            export_rate=dict_to_array(self.export_rates_data),
        )
        np.savez_compressed(self.database_filepath, **save_kwargs)
        self.log("ML Component: Saved {} steps ({} days) of history to {}".format(total_steps, self.load_data_age_days, self.database_filepath))

    async def load_database_history(self):
        """Load and time-shift historical channel data from the compressed binary database.

        The arrays are shifted rightward by the number of 5-min steps that have elapsed
        since the file was saved, so that old data appears at the correct historical offset
        relative to the current time.  The fresh sensor fetch that follows will overwrite
        the most recent portion of each channel.
        """
        self.database_history_loaded = True

        if not self.database_filepath or not os.path.exists(self.database_filepath):
            self.log("ML Component: No database history file found, starting fresh")
            return

        try:
            # np.load is blocking disk IO - run in executor so the event loop stays alive
            with np.load(self.database_filepath, allow_pickle=False) as data:
                metadata = json.loads(str(data["metadata_json"]))

                version = metadata.get("version", 0)
                if version != DATABASE_VERSION:
                    self.log("Warn: ML Component: Database version mismatch (saved={}, current={}), discarding".format(version, DATABASE_VERSION))
                    return

                step_minutes = metadata.get("step_minutes", PREDICT_STEP)
                if step_minutes != PREDICT_STEP:
                    self.log("Warn: ML Component: Database step size mismatch (saved={}min, current={}min), discarding".format(step_minutes, PREDICT_STEP))
                    return

                # The saved load channel is already prepped; if it was saved with a different iBoost subtraction
                # (including any database from before LoadML subtracted iBoost at all) old rows would keep or lose the
                # diverter's energy unlike every fresh fetch, so discard it rather than train on a mixed series.
                # The model learnt from those rows, so it starts again too rather than forecasting that load until it unlearns it
                saved_iboost_subtracted = metadata.get("iboost_subtracted", False)
                iboost_subtracted = self.iboost_subtract_active()
                if saved_iboost_subtracted != iboost_subtracted:
                    self.log("Warn: ML Component: Database iBoost subtraction mismatch (saved={}, current={}), discarding the saved history and model".format(saved_iboost_subtracted, iboost_subtracted))
                    self.discard_model()
                    return

                # The same for loads taken out of the history: rows saved before a sensor was excluded still hold its energy
                changed = self.load_exclude_changed(metadata)
                if changed:
                    self.log("Warn: ML Component: The loads taken out of the history have changed ({}), discarding the saved history and model".format(", ".join(changed)))
                    self.discard_model()
                    return

                saved_utc = datetime.fromisoformat(metadata["saved_utc"])
                age_days = float(metadata.get("age_days", 0))
                use_nan_sentinel = metadata.get("nan_sentinel", False)

                def array_to_dict(arr):
                    """Reconstruct a sparse {minute: value} dict with keys as stored"""
                    result = {}
                    nan_format = use_nan_sentinel or np.isnan(arr).any()
                    for i in range(len(arr)):
                        val = float(arr[i])
                        if nan_format:
                            if not np.isnan(val) and np.isfinite(val):
                                result[i * PREDICT_STEP] = val
                        else:
                            if val != 0.0:
                                result[i * PREDICT_STEP] = val
                    return result

                self.load_data = array_to_dict(data["load"])
                self.pv_data = array_to_dict(data["pv"])
                self.temperature_data = array_to_dict(data["temp"])
                self.import_rates_data = array_to_dict(data["import_rate"])
                self.export_rates_data = array_to_dict(data["export_rate"])
                self.load_data_age_days = age_days
                # Restore last_data_fetch to the save time so that run()'s _shift() will
                # compute the correct elapsed time and apply the shift exactly once.
                self.last_data_fetch = saved_utc

                if self.load_data:
                    self.data_ready = True

                elapsed_minutes = (self.now_utc - saved_utc).total_seconds() / 60.0
                self.log("ML Component: Loaded database history: {} load points, {:.1f}h elapsed since save, age {:.1f} days (shift will be applied on next fetch)".format(len(self.load_data), elapsed_minutes / 60.0, self.load_data_age_days))

        except Exception as e:
            self.log("Warn: ML Component: Failed to load database history: {} - {}".format(e, traceback.format_exc()))
            # Reset any partial state
            self.load_data = None
            self.pv_data = None
            self.temperature_data = None
            self.import_rates_data = None
            self.export_rates_data = None
            self.data_ready = False

    def _new_training_window(self):
        """Require an entirely measured lookback and a new aligned target since the last fit."""
        if not self.last_train_time or not self.load_data:
            return False
        elapsed = min((self.now_utc - self.last_train_time).total_seconds() / 60, 24 * 60)
        start = self.now_utc.minute % CHUNK_MINUTES
        run = 0
        for minute in range(start, int(elapsed) + LOOKBACK_STEPS * CHUNK_MINUTES, PREDICT_STEP):
            if minute not in self.load_data or (self.ml_pv_sensor and minute not in (self.pv_data or {})):
                run = 0
                continue
            run += PREDICT_STEP
            if run >= (LOOKBACK_STEPS + 1) * CHUNK_MINUTES and (minute + PREDICT_STEP - start) % CHUNK_MINUTES == 0:
                return True
        return False

    async def _do_training(self, is_initial):
        """
        Perform model training.

        Args:
            is_initial: True for full training, False for fine-tuning
        """
        # Snapshot data under the lock so we can release it before the CPU-bound
        # training call.  predictor.train() can take 30-120 seconds on slow hardware
        # and must NOT run while holding data_lock or the asyncio event loop will freeze.
        async with self.data_lock:
            if not self.load_data:
                self.log("Warn: ML Component: No data for training")
                return

            if self.load_data_age_days < 3:
                self.log("Warn: ML Component: Training with only {} days of data, recommend 3+ days for better accuracy".format(self.load_data_age_days))

            # Shallow copies are sufficient - predictor.train() only reads the dicts
            load_data_snap = dict(self.load_data)
            pv_data_snap = dict(self.pv_data) if self.pv_data else {}
            if getattr(self, "ml_pv_sensor", None):
                # LoadPredictor drops windows with missing load but defaults
                # missing PV to zero. Require both measured channels together.
                load_data_snap = {m: value for m, value in load_data_snap.items() if m in pv_data_snap}
            temp_data_snap = dict(self.temperature_data) if self.temperature_data else {}
            import_rates_snap = dict(self.import_rates_data) if self.import_rates_data else {}
            export_rates_snap = dict(self.export_rates_data) if self.export_rates_data else {}
            now_utc_snap = self.now_utc
            epochs = self.ml_epochs_initial if is_initial else self.ml_epochs_update
            time_decay = min(self.ml_time_decay_days, self.load_data_age_days)
            holdout_hours = self.ml_validation_holdout_hours
            patience = self.ml_patience_initial if is_initial else self.ml_patience_update
            max_intermediate_passes = self.ml_curriculum_max_passes
            window_days = self.ml_curriculum_window_days
            step_days = self.ml_curriculum_step_days
        # Lock released - event loop is free during training

        try:
            if is_initial:
                # Curriculum: progressively expand the training window from oldest week
                # forward so the model learns gradually from historical structure.
                val_mae = self.predictor.train_curriculum(
                    load_data_snap,
                    now_utc_snap,
                    pv_minutes=pv_data_snap,
                    temp_minutes=temp_data_snap,
                    import_rates=import_rates_snap,
                    export_rates=export_rates_snap,
                    epochs=epochs,
                    time_decay_days=time_decay,
                    validation_holdout_hours=holdout_hours,
                    patience=patience,
                    curriculum_window_days=window_days,
                    curriculum_step_days=step_days,
                    max_intermediate_passes=max_intermediate_passes,
                    progress_callback=self.update_success_timestamp,
                )
            else:
                # One pass over the full dataset. The weights are already trained, so there is nothing for a
                # curriculum to build up: its windows leave out the newest days, which are what a fine-tune is
                # for, and each costs as much as this whole pass (GH#3896)
                val_mae = self.predictor.train(
                    load_data_snap,
                    now_utc_snap,
                    pv_minutes=pv_data_snap,
                    temp_minutes=temp_data_snap,
                    import_rates=import_rates_snap,
                    export_rates=export_rates_snap,
                    is_initial=False,
                    epochs=epochs,
                    time_decay_days=time_decay,
                    validation_holdout_hours=holdout_hours,
                    patience=patience,
                    progress_callback=self.update_success_timestamp,
                )

            if val_mae is not None:
                self.last_train_time = datetime.now(timezone.utc)
                self.initial_training_done = True

                # Check validation threshold
                if val_mae <= self.ml_validation_threshold:
                    self.model_valid = True
                    self.model_status = "active"
                    self.log("ML Component: Training successful, val_mae={:.4f} kWh".format(val_mae))
                else:
                    self.model_valid = False
                    self.model_status = "fallback_validation"
                    self.log("Warn: ML Component: Validation MAE ({:.4f}) exceeds threshold ({:.4f})".format(val_mae, self.ml_validation_threshold))

                # Save model (fast - no lock needed), then free the training state until the next training reloads it from the file
                if self.model_filepath and self.predictor.save(self.model_filepath):
                    self.predictor.release_training_state()
            else:
                self.log("Warn: ML Component: Training failed")

        except Exception as e:
            self.log("Error: ML Component: Training exception: {}".format(e))
            self.log("Error: " + traceback.format_exc())

    def _update_model_status(self):
        """Update model validity status based on current state."""
        if not self.predictor or not self.predictor.model_initialized:
            self.model_valid = False
            self.model_status = "not_initialized"
            return

        is_valid, reason = self.predictor.is_valid(validation_threshold=self.ml_validation_threshold, max_age_hours=self.ml_max_model_age_hours)

        if is_valid:
            self.model_valid = True
            self.model_status = "active"
        else:
            self.model_valid = False
            self.model_status = "fallback_" + reason

    def _load_baseline_now(self):
        """
        Return the cumulative load since local midnight to use as the forecast baseline.

        Normally this is the snapshot captured during the last data fetch. If that snapshot
        was taken on a previous day then the daily counter has since reset, and carrying it
        forward would add a whole day of load on top of every forecast point, so in that case
        it is re-derived from the per-step load history instead.

        Returns:
            Cumulative load in kWh since local midnight
        """
        if self.load_minutes_now_time is None or self.load_minutes_now_time.date() == self.now_utc.date():
            return self.load_minutes_now

        derived_baseline = 0.0
        if self.load_data:
            for minute in range(0, self.minutes_since_day_start(), PREDICT_STEP):
                derived_baseline += self.load_data.get(minute, 0.0)
        derived_baseline = dp4(derived_baseline)
        self.log(
            "Warn: ML Component: Load baseline of {} kWh was captured on {} which is a previous day, " "re-derived load so far today as {} kWh".format(dp2(self.load_minutes_now), self.load_minutes_now_time.strftime("%Y-%m-%d %H:%M"), dp2(derived_baseline))
        )
        return derived_baseline

    def _publish_entity(self):
        """Publish the load_forecast_ml entity with current predictions."""
        # Convert predictions to timestamp format for entity
        results = {}
        reset_amount = 0
        load_today_h1 = 0
        load_today_h8 = 0
        power_today_now = 0
        power_today_h1 = 0
        power_today_h8 = 0
        # The predictor's values are numpy, and round() keeps them numpy: publish plain floats, as a numpy
        # scalar in an attribute reaches the debug yaml as a pickled object
        load_minutes_now = float(self._load_baseline_now())
        # Future predictions
        if self.current_predictions:
            prev_value = 0
            for minute, value in self.current_predictions.items():
                value = float(value)
                timestamp = self.midnight_utc + timedelta(minutes=minute + self.minutes_now)
                timestamp_str = timestamp.strftime(TIME_FORMAT)
                # Reset at midnight
                if minute > 0 and ((minute + self.minutes_now) % (24 * 60) == 0):
                    reset_amount = value + load_minutes_now
                output_value = round(value - reset_amount + load_minutes_now, 4)
                results[timestamp_str] = output_value
                delta_value = (value - prev_value) / PREDICT_STEP * 60.0
                if minute == 0:
                    power_today_now = delta_value
                if minute == 60:
                    load_today_h1 = output_value
                    power_today_h1 = delta_value
                if minute == 60 * 8:
                    load_today_h8 = output_value
                    power_today_h8 = delta_value
                prev_value = value

        # Get model age
        model_age_hours = self.predictor.get_model_age_hours() if self.predictor else None

        # Calculate total predicted load
        total_kwh = float(max(self.current_predictions.values())) if self.current_predictions else 0

        self.dashboard_item(
            "sensor." + self.prefix + "_load_ml_forecast",
            state=self.model_status,
            attributes={
                "results": results,
                "friendly_name": "ML Load Forecast",
                "icon": "mdi:chart-line",
            },
            app="load_ml",
        )
        self.dashboard_item(
            "sensor." + self.prefix + "_load_ml_stats",
            state=round(total_kwh, 2),
            attributes={
                "load_today": dp2(load_minutes_now),
                "load_today_h1": dp2(load_today_h1),
                "load_today_h8": dp2(load_today_h8),
                "load_total": dp2(total_kwh),
                "power_today_now": dp2(power_today_now),
                "power_today_h1": dp2(power_today_h1),
                "power_today_h8": dp2(power_today_h8),
                "mae_kwh": round(float(self.predictor.validation_mae), 4) if self.predictor and self.predictor.validation_mae is not None else None,
                # Multi-step rollout error and the daily-pattern baseline it is scored against.
                # mae_kwh above is teacher-forced and stays small even when the rollout collapses.
                "rollout_mae_kwh": round(float(self.predictor.rollout_mae), 4) if self.predictor and self.predictor.rollout_mae is not None else None,
                "pattern_mae_kwh": round(float(self.predictor.pattern_mae), 4) if self.predictor and self.predictor.pattern_mae is not None else None,
                "bias_kwh": round(self.predictor.validation_bias, 4) if self.predictor and self.predictor.validation_bias is not None else None,
                "last_trained": self.last_train_time.isoformat() if self.last_train_time else None,
                "model_age_hours": round(model_age_hours, 1) if model_age_hours is not None else None,
                "training_days": self.load_data_age_days,
                "status": self.model_status,
                "load_ml_source": self.ml_source,
                "model_version": MODEL_VERSION,
                "epochs_trained": self.predictor.epochs_trained if self.predictor else 0,
                "friendly_name": "ML Load Stats",
                "state_class": "measurement",
                "unit_of_measurement": "kWh",
                "icon": "mdi:chart-line",
            },
            app="load_ml",
        )
