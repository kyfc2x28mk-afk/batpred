# fmt: off
# pylint: disable=line-too-long
"""End-to-end tests for the discovery catalogue: coordinator.py plus the five reporters from Tasks 5-9.

Task 1-9 built the coordinator, its typed containers, the redactor and five reporters (GivTCP, GE
Cloud, Octopus, Ohme, Solcast) in isolation, each with its own unit tests. This module is the one
place that wires several of them together against a SHARED base object and proves three things no
single-reporter test can: the assembled catalogue tags records from different components by
source and surfaces the conflicts a mixed fleet actually creates; a seeded corpus publishes with
only its credential and email withheld, every identifier left readable; and - the release's central
promise - that running the whole discovery path changes not one byte of apps.yaml configuration.

Kraken and Axle also exist in the codebase but report nothing in v1 (see coordinator.py's
SECTION_SPEC docstring), so they are not part of this fleet - a component with no build_discovery()
would only prove Coordinator._component_status()'s "no_report" path, which test_coordinator.py's
test_assemble_component_status already covers directly and more cheaply than constructing one here
would.
"""

import copy
import json

import yaml

from coordinator import Coordinator
from gecloud import GECloudDirect
from givtcp import GivTCPComponent
from mock_base import MockBase
from octopus import OctopusAPI
from ohme import CAR_DISCOVERY_ENTITY_SPEC, CHARGER_DISCOVERY_ENTITY_SPEC, OhmeAPI
from solcast import SolarAPI
from tests.test_givtcp_component import _rest_data_blob
from tests.test_infra import run_async

# A registry name deliberately never constructed by _build_reporting_fleet(), so the assembly test
# can assert that a component the user never configured is absent from the catalogue's components
# map entirely - its absence is its status, rather than a "not_configured" line restating a static
# registry on every dump.
UNCONFIGURED_REGISTRY_NAME = "solis"

# The five registry keys the fleet's reporters are filed under - the same strings
# components.py's COMPONENT_LIST registers each class against, so a report lands in the catalogue
# under exactly the source name a real install would show.
REPORTER_NAMES = ("givtcp", "gecloud", "octopus", "ohme", "solar")


class _StubComponents:
    """Stand-in for components.Components: the real Coordinator plus a per-name status lookup.

    Coordinator.assemble() reads get_all()/is_active()/is_alive()/load_error() to build a status
    entry for every component the registry knows about, and report_discovery() reaches the
    coordinator via base.components.coordinator - this stub supplies both surfaces without
    pulling in the real component lifecycle/health-monitoring machinery, which build_discovery()
    never touches.
    """

    def __init__(self, coordinator, active, all_names):
        """Hold `coordinator`; every name in `active` is both active and alive, `all_names` is the full registry (a superset, so an extra name that was never constructed still gets a status)."""
        self.coordinator = coordinator
        self._active = set(active)
        self._all = list(all_names)

    def get_all(self):
        """Every component name this registry knows about."""
        return list(self._all)

    def is_active(self, name):
        """Whether the named component was constructed."""
        return name in self._active

    def is_alive(self, name):
        """Whether the named component is running and fresh - every active name, in this stub."""
        return name in self._active

    def load_error(self, name):
        """Why the named component failed to construct - never, in this stub."""
        return None

    def get_component(self, name):
        """The stub component registered under this name - none, in this stub (no Storage)."""
        return None


def _build_reporting_fleet():
    """One shared MockBase, wired to a real Coordinator and five real reporters via a registry stub.

    Returns (base, components): `base` is the shared MockBase, seeded with a handful of apps.yaml
    keys representative of a real install so the observe-only invariant test has something
    non-trivial to snapshot; `components` is the list of five constructed reporter instances, each
    already carrying enough fixture state for build_discovery() to produce a non-empty report.

    Every component is the REAL reporter class from its own module (GivTCPComponent, GECloudDirect,
    OctopusAPI, OhmeAPI, SolarAPI), constructed directly against the shared base exactly as
    Components.initialize() would - only the network/websocket layer underneath each one is
    skipped, since build_discovery() never touches it. component_name is set explicitly to the
    registry key each is filed under in components.py's COMPONENT_LIST, matching what a real
    install does, so report_discovery() files every report under that name.

    Nothing here calls run() or automatic_config() on any component: constructing a component and
    calling build_discovery() directly is the exact discovery-only path production takes (see
    each reporter's own run(), which calls build_discovery()/report_discovery() independently of
    its automatic_config() call), so there is nothing here that would legitimately write to
    self.args in the first place - not just an automatic_config() call this fixture happens not to
    make.
    """
    base = MockBase()
    base.args.update(
        {
            "givtcp_rest": ["http://givtcp:6345"],
            "num_inverters": 2,
            "inverter_type": ["GE", "GEC"],
            "octopus_api_key": "should-never-be-read-or-written-by-discovery",
            "octopus_api_account": "A-1234ABCD",
            "ohme_login": "driver@example.com",
            "num_cars": 1,
        }
    )
    coordinator = Coordinator(base)
    base.components = _StubComponents(coordinator, active=REPORTER_NAMES, all_names=REPORTER_NAMES + (UNCONFIGURED_REGISTRY_NAME,))

    givtcp = GivTCPComponent(base, rest_urls=["http://givtcp:6345"], automatic=True)
    givtcp.component_name = "givtcp"
    givtcp.rest[0].inverter.rest_data = _rest_data_blob()
    givtcp.discovered = [0]
    givtcp.discovery_done = True
    run_async(givtcp.publish_data())

    gecloud = GECloudDirect(base, ge_cloud_direct=True, api_key="test-ge-cloud-key", automatic=True)
    gecloud.component_name = "gecloud"
    gecloud.info = {"pv001": {"info": {"model": "GIV-PV"}}}
    gecloud.devices_dict = {"ems": None, "gateway": None, "battery": ["battery001"], "pv": ["pv001"], "battery_meters": {}}

    octopus = OctopusAPI(base, key="test-octopus-key", account_id="A-1234ABCD", automatic=True)
    octopus.component_name = "octopus"
    octopus.mpan = "1200023305967"
    octopus.tariffs = {"import": {"tariffCode": "E-1R-AGILE-24-10-01-A", "productCode": "AGILE-24-10-01", "deviceID": "meter-1"}}
    octopus.intelligent_devices = {"smart-charge-9001": {"suspended": False}}

    ohme = OhmeAPI(base, email="driver@example.com", password="hunter2", ohme_automatic=True)
    ohme.component_name = "ohme"
    ohme.client.serial = "OHME-SERIAL-1"
    for descriptor in list(CHARGER_DISCOVERY_ENTITY_SPEC.values()) + list(CAR_DISCOVERY_ENTITY_SPEC.values()):
        base.set_state_wrapper(descriptor["entity_id"], "on")

    solar = SolarAPI(
        base,
        solcast_host=None,
        solcast_api_key=None,
        solcast_sites=None,
        solcast_poll_hours=None,
        forecast_solar=False,
        forecast_solar_max_age=None,
        forecast_solar_open_meteo_backup=False,
        forecast_solar_open_meteo_first=False,
        pv_forecast_today=None,
        pv_forecast_tomorrow=None,
        pv_forecast_d3=None,
        pv_forecast_d4=None,
        pv_scaling=None,
        open_meteo_forecast=False,
        open_meteo_forecast_max_age=None,
    )
    solar.component_name = "solar"
    solar.discovered_sites = ["site-one"]

    return base, [givtcp, gecloud, octopus, ohme, solar]


def test_discovery_writes_no_config(my_predbat=None):
    """Discovery is observe-only: nothing it does may change a single apps.yaml key.

    This is the release's central promise. A prior task's test let a real automatic_config() run
    against a shared base and corrupt an unrelated later test - the fix there was to stub whatever
    would legitimately write args. Here nothing needs stubbing: build_discovery()/report_discovery()
    is the actual discovery-only code path every reporter's run() takes independently of its own
    automatic_config() call (see _build_reporting_fleet()'s own docstring), so calling exactly that
    - and never run() or automatic_config() itself - proves discovery writes nothing without
    dodging the thing that would.
    """
    base, components = _build_reporting_fleet()
    before = copy.deepcopy(base.args)
    for component in components:
        component.report_discovery(component.build_discovery())
    base.components.coordinator.assemble()
    base.components.coordinator.catalogue()
    base.components.coordinator.publish()
    assert base.args == before, "discovery must not write configuration in v1"
    print("PASS: discovery changed no configuration")
    return 0


def test_discovery_assembles_across_sections_and_sources(my_predbat=None):
    """Several reporters into one coordinator: records land in the right section tagged by
    source, the conflicts a mixed fleet actually creates are recorded, every registry entry gets
    a status, and the assembled catalogue survives both JSON and YAML serialisation."""
    base, components = _build_reporting_fleet()
    for component in components:
        component.report_discovery(component.build_discovery())

    catalogue = base.components.coordinator.assemble()

    inverter_sources = {record["source"] for record in catalogue["inverters"]}
    assert inverter_sources == {"givtcp", "gecloud"}, inverter_sources

    meter_sources = {record["source"] for record in catalogue["meters"]}
    assert meter_sources == {"octopus"}, meter_sources

    charger_sources = {record["source"] for record in catalogue["chargers"]}
    assert charger_sources == {"ohme"}, charger_sources

    car_sources = {record["source"] for record in catalogue["cars"]}
    assert car_sources == {"octopus", "ohme"}, car_sources

    forecast_sources = {record["source"] for record in catalogue["forecasts"]}
    assert forecast_sources == {"solar"}, forecast_sources

    pv_record = next(record for record in catalogue["inverters"] if record["device_id"] == "gecloud:pv001")
    assert pv_record["source"] == "gecloud"
    assert pv_record["functions"] == ["solar"], pv_record
    assert "inverter_type" not in pv_record, "a PV-only device has no inverter_type"

    conflicts = {entry["kind"]: entry for entry in catalogue["observations"]["conflicts"]}
    assert "multiple_inverter_sources" in conflicts, conflicts
    assert sorted(conflicts["multiple_inverter_sources"]["claimed_by"]) == ["gecloud", "givtcp"]
    assert "contested_car_slots" in conflicts, conflicts

    for name in REPORTER_NAMES:
        assert name in catalogue["components"], catalogue["components"]
        assert catalogue["components"][name]["status"] == "ok", catalogue["components"][name]
    assert UNCONFIGURED_REGISTRY_NAME not in catalogue["components"], "a component that was never configured must not appear in the map at all"

    # The document every consumer actually gets (the debug dump, the sensor) is the redacted one -
    # that is what has to round-trip through both serialisers a debug dump and its YAML export use.
    redacted = base.components.coordinator.catalogue()
    json.dumps(redacted)
    yaml.safe_dump(redacted)

    print("PASS: records from five reporters assemble into tagged sections, conflicts are recorded, only configured components get a status, and the catalogue serialises cleanly")
    return 0


def test_discovery_independent_car_slots():
    """A supplier car and an explicitly mapped charger can coexist. Recheck the effective slots on every read."""
    from kraken import KrakenAPI
    from mock_base import CoordinatorHarness
    from tests import test_hypervolt as hv

    charger = hv._make_component(hypervolt_car_index=1, hypervolt_control=True)
    base = charger.base
    base.args["num_cars"] = 2
    supplier = KrakenAPI(base, provider="edf", account_id="test", auth_method="api_key")
    supplier.current_tariff = {"tariff_code": "test"}
    supplier.intelligent_devices = {"ev": {"is_charger": False}}
    supplier._publish_dispatch_sensors()
    assert run_async(charger.run(0, True))
    assert charger.explicit_car_assignment[:2] == (1, hv.V3_ID)
    registry = CoordinatorHarness(base, {"kraken": supplier, "hypervolt": charger})
    coordinator = registry.coordinator
    coordinator.report("kraken", supplier.build_discovery())
    coordinator.report("hypervolt", charger.build_discovery())

    def conflicts():
        """Read the same catalogue used by the web page."""
        return coordinator.catalogue()["observations"]["conflicts"]

    warning = [{"kind": "contested_car_slots", "claimed_by": ["hypervolt", "kraken"]}]
    before = copy.deepcopy(base.args)
    calls = list(charger.transport.calls)
    assert conflicts() == [], "Kraken on Car 0 and Hypervolt on Car 1 are independent"
    assert base.args == before and charger.transport.calls == calls

    # The supplier can change its wiring between charger polls, with neither report changing.
    dispatch = base.args["octopus_intelligent_slot"][0]
    for slots in ([None, dispatch], [], [dispatch, dispatch], [dispatch, None, dispatch], ["binary_sensor.other"]):
        base.args["octopus_intelligent_slot"] = slots
        assert conflicts() == warning, slots
    base.args["octopus_intelligent_slot"] = [dispatch]
    assert conflicts() == []
    base.args["car_charging_planned"].reverse()
    assert conflicts() == warning, "Stale charger wiring"
    base.args["car_charging_planned"].reverse()

    # Check that a genuine reassignment changes the result even without a new hardware report.
    charger.car_mapping.value = 0
    charger.configure_explicit_car(hv.CONTROL_NOW)
    assert charger.car_mapping.error and conflicts() == warning
    charger.car_mapping.value = 1
    charger.configure_explicit_car(hv.CONTROL_NOW)
    assert conflicts() == []

    # A replacement component must establish its own assignment before the old report is trusted.
    charger.update_car_order([])
    charger.configure_explicit_car(hv.CONTROL_NOW)
    assert conflicts() == warning, "Removed charger"
    replacement = hv.HypervoltAPI(base, username="test", password="test", hypervolt_car_index=1)
    replacement.transport = hv._StubTransport([hv._charger(hv.V2_ID)])
    replacement.component_name = "hypervolt"
    registry.register("hypervolt", replacement)
    assert conflicts() == warning, "Restart before validation"
    replacement.update_car_order(replacement.transport.listed)
    replacement.configure_explicit_car(hv.CONTROL_NOW)
    assert replacement.explicit_car_assignment[:2] == (1, hv.V2_ID)
    assert conflicts() == warning, "The previous hardware is still in the catalogue"
    run_async(replacement.publish_data())
    replacement.refresh_discovery()
    assert conflicts() == []
    registry.register("hypervolt", hv._make_component())
    assert conflicts() == warning, "Positional control cannot inherit an explicit assignment"
    print("PASS: independent supplier and charger slots, overlap, stale wiring and replacement")
    return 0


def test_discovery_mixed_car_slots():
    """Two supplier slots, two Hypervolt chargers and a Wallbox must all be accounted for, regardless of report order."""
    from kraken import KrakenAPI
    from mock_base import CoordinatorHarness
    from tests import test_hypervolt as hv, test_wallbox as wb

    chargers = hv._make_component([hv._charger(hv.V3_ID), hv._charger(hv.V2_ID)], hypervolt_car_index={hv.V3_ID: 3, hv.V2_ID: 2})
    base = chargers.base
    base.args["num_cars"] = 5
    supplier = KrakenAPI(base, provider="edf", account_id="test", auth_method="api_key")
    supplier.current_tariff = {"tariff_code": "test"}
    supplier.intelligent_devices = {"first": {}, "second": {}}
    supplier._publish_dispatch_sensors()
    wallbox = wb.WallboxAPI(base, username="test", password="test", wallbox_car_index=4)
    wallbox.transport = wb._StubTransport()
    assert run_async(chargers.run(0, True))
    assert run_async(wallbox.run(0, True))
    fleet = {"wallbox": wallbox, "hypervolt": chargers, "kraken": supplier}
    coordinator = CoordinatorHarness(base, fleet).coordinator
    warning = [{"kind": "contested_car_slots", "claimed_by": sorted(fleet)}]
    for name, component in fleet.items():
        coordinator.report(name, component.build_discovery())
    assert coordinator.assemble()["observations"]["conflicts"] == []
    base.args["octopus_intelligent_slot"].append("binary_sensor.pending")
    assert coordinator.assemble()["observations"]["conflicts"] == warning
    base.args["octopus_intelligent_slot"].pop()

    planned = base.args["car_charging_planned"]
    planned[2], planned[3] = planned[3], planned[2]
    assert coordinator.assemble()["observations"]["conflicts"] == warning, "Swapped charger wiring"
    planned[2], planned[3] = planned[3], planned[2]

    # A partial report, or a changed device behind an unchanged planning sensor, proves too little.
    report = chargers.build_discovery()
    report["chargers"].pop()
    coordinator.report("hypervolt", report)
    assert coordinator.assemble()["observations"]["conflicts"] == warning
    coordinator.report("hypervolt", chargers.build_discovery())
    report = wallbox.build_discovery()
    report["chargers"][0]["hardware_ids"]["charger_id"] = "202"
    coordinator.report("wallbox", report)
    assert coordinator.assemble()["observations"]["conflicts"] == warning
    coordinator.report("wallbox", wallbox.build_discovery())
    assert coordinator.assemble()["observations"]["conflicts"] == []
    print("PASS: multiple chargers and suppliers require complete, matching hardware assignments")
    return 0


def _corpus_coordinator():
    """A fresh Coordinator on a bare MockBase."""
    return Coordinator(MockBase())


def test_redaction_corpus_withholds_only_credentials_and_emails(my_predbat=None):
    """A report seeded with a credential-named field, an email, a 13-digit MPAN, an account id echoed
    into an entity id, a postcode and a coordinate pair - spread across
    hardware_ids/info/ratings/entities/account_ids/tariff - publishes with only the credential and the
    email withheld. Identifiers and location are not secret (maintainer decision, 2 Nov 2026), so every
    one of them, the echoed entity id included, stays readable alongside the serial, firmware and tariff code.
    """
    coordinator = _corpus_coordinator()
    coordinator.report(
        "givtcp",
        {
            "inverters": [
                {
                    "device_id": "givtcp:SN-CORPUS-1",
                    "hardware_ids": {"serial": "SA2242G123"},
                    "info": {"firmware": "D0.451", "api_key": "sk-should-never-reach-the-catalogue", "postcode": "SW1A 1AA"},
                    "ratings": {"latitude": 51.5074, "longitude": -0.1278},
                    "entities": {"login": {"entity_id": "sensor.givtcp_owner_user@example.com", "domain": "sensor", "access": "r"}},
                }
            ]
        },
    )
    coordinator.report(
        "octopus",
        {
            "meters": [
                {
                    "device_id": "octopus:m1",
                    "direction": "import",
                    "account_ids": {"mpan": "1234567890123"},
                    "tariff": {"info": {"tariff_code": "E-1R-AGILE-24-10-01-A"}},
                }
            ],
            "cars": [
                {
                    "device_id": "octopus:dev1",
                    "account_ids": {"account": "A-1234ABCD"},
                    "entities": {"slot": {"entity_id": "binary_sensor.predbat_octopus_a_1234abcd_intelligent_dispatch_1", "domain": "binary_sensor", "access": "r"}},
                }
            ],
        },
    )

    catalogue = coordinator.catalogue()
    text = str(catalogue)

    for withheld in ("sk-should-never-reach-the-catalogue", "user@example.com"):
        assert withheld not in text, "{} must not reach the published catalogue".format(withheld)

    for readable in ("1234567890123", "A-1234ABCD", "binary_sensor.predbat_octopus_a_1234abcd_intelligent_dispatch_1", "SW1A 1AA", "51.5074", "-0.1278", "SA2242G123", "D0.451", "E-1R-AGILE-24-10-01-A"):
        assert readable in text, "{} is not secret and must stay readable".format(readable)

    print("PASS: the redaction corpus withholds only the credential and the email; identifiers, location, serials, firmware and tariff codes stay readable")
    return 0


def test_discovery_catalogue_all(my_predbat=None):
    """Run every discovery catalogue end-to-end test, returning the number of failures."""
    failures = 0
    failures += test_discovery_writes_no_config()
    failures += test_discovery_assembles_across_sections_and_sources()
    failures += test_discovery_independent_car_slots()
    failures += test_discovery_mixed_car_slots()
    failures += test_redaction_corpus_withholds_only_credentials_and_emails()
    return failures
