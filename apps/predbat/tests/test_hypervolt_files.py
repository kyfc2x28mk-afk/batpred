"""Exercise the Hypervolt ownership document through the local storage backend."""

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from stat import S_ISDIR
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from storage import StorageLocalFiles
from tests.test_infra import run_async

DOCUMENT = ("hypervolt", "control_state")
META = "hypervolt_control_state.meta"
DATA = "hypervolt_control_state.yaml"
PAUSED = {"control_enabled": True, "released": [], "manual_pauses": ["charger"], "manual_stop_due": ["charger"]}
OWNED = {"control_enabled": True, "released": ["charger"], "held_cars": {"charger": 1}}


async def _reject(storage, reason):
    """A damaged record must be distinguishable from an empty cache."""
    try:
        await storage.load(*DOCUMENT)
    except (OSError, ValueError, yaml.YAMLError):
        return
    raise AssertionError(f"Ownership read silently accepted {reason}")


async def _strict_reads(storage, cache):
    """Read a legacy pair, damage one part at a time, then restore the original bytes."""
    assert await storage.load(*DOCUMENT) is None
    header = {"format": "yaml", "expiry": None, "module": "hypervolt", "created": "2026-01-01T00:00:00+00:00"}
    meta, data = cache / META, cache / DATA
    descriptor = json.dumps(header).encode()
    original = yaml.safe_dump(PAUSED).encode()
    meta.write_bytes(descriptor)
    data.write_bytes(original)
    assert await storage.load(*DOCUMENT) == PAUSED
    for path in (meta, data):
        saved = path.read_bytes()
        path.unlink()
        await _reject(storage, f"missing {path.name}")
        path.mkdir()
        await _reject(storage, f"unreadable {path.name}")
        path.rmdir()
        path.write_bytes(saved)
    for field in header:
        meta.write_text(json.dumps({k: v for k, v in header.items() if k != field}))
        await _reject(storage, f"missing {field}")
    for field, value in (("format", "json"), ("module", "other"), ("expiry", "2099-01-01T00:00:00+00:00"), ("created", "invalid"), ("created", "2026-01-01T00:00:00")):
        meta.write_text(json.dumps({**header, field: value}))
        await _reject(storage, f"bad {field}")
    for invalid in (b"", b"{", b"[]", b"\xff", b'{"module":"other",' + descriptor[1:]):
        meta.write_bytes(invalid)
        await _reject(storage, "invalid or duplicate metadata")
    meta.write_bytes(descriptor)
    for invalid in (
        b"",
        b"\xff",
        b"released: [",
        b"[]",
        b"control_enabled: true\n",
        b"released: []\n",
        b"control_enabled: 'false'\nreleased: []\n",
        b"control_enabled: true\nreleased: {}\n",
        b"control_enabled: true\nreleased: []\nmanual_pauses: [charger]\nmanual_pauses: []\n",
        b"control_enabled: true\nreleased: [charger]\nheld_cars: {charger: 0, charger: 1}\n",
    ):
        data.write_bytes(invalid)
        await _reject(storage, f"damaged YAML {invalid!r}")
        assert data.read_bytes() == invalid and meta.read_bytes() == descriptor
    data.write_bytes(original)
    assert await storage.load(*DOCUMENT) == PAUSED


async def _atomic_updates(storage, cache):
    """Restart from copies taken at each real replacement, including the first incomplete pair."""
    replace = os.replace
    images = []

    def capture(source, destination):
        """Snapshot both visible names on either side of the replacement."""
        source, destination = Path(source), Path(destination)
        assert source.parent == destination.parent == cache and source != destination
        before = {name: (cache / name).read_bytes() for name in (META, DATA) if (cache / name).exists()}
        replace(source, destination)
        images.append((destination.name, before, destination.read_bytes()))

    with patch("storage.os.replace", side_effect=capture):
        assert await storage.save(*DOCUMENT, OWNED) is True
        assert await storage.save(*DOCUMENT, PAUSED) is True
    assert [name for name, _, _ in images] == [META, DATA, DATA], "only the YAML should change after commissioning"
    descriptor, first, second = [content for _, _, content in images]
    assert yaml.safe_load(first) == OWNED and yaml.safe_load(second) == PAUSED
    assert images[0][1] == {}
    assert images[1][1] == {META: descriptor}
    assert images[2][1] == {META: descriptor, DATA: first}
    assert (cache / META).read_bytes() == descriptor and (cache / DATA).read_bytes() == second
    for image, expected in ((images[1][1], None), (images[2][1], OWNED), ({META: descriptor, DATA: second}, PAUSED)):
        with TemporaryDirectory() as root:
            restart = StorageLocalFiles(root, print)
            for name, content in image.items():
                (Path(root) / "cache" / name).write_bytes(content)
            if expected is None:
                await _reject(restart, "metadata without committed ownership")
            else:
                assert await restart.load(*DOCUMENT) == expected


async def _failed_writes(storage, cache):
    """Fail publication of each initial file and an update of a durable pause."""
    replace = os.replace
    sync = os.fsync

    def fail_data(source, destination):
        """Allow publication of the descriptor only."""
        if Path(destination).name == DATA:
            raise OSError("replacement failed")
        replace(source, destination)

    def fail_directory(descriptor):
        """Flush the private file but reject the directory sync after replacement."""
        if S_ISDIR(os.stat(descriptor).st_mode):
            raise OSError("directory flush failed")
        sync(descriptor)

    with patch("storage.os.replace", side_effect=OSError("metadata write failed")):
        assert await storage.save(*DOCUMENT, OWNED) is False
    assert not list(cache.iterdir())
    with patch("storage.os.replace", side_effect=fail_data):
        assert await storage.save(*DOCUMENT, OWNED) is False
    assert list(cache.iterdir()) == [cache / META]
    await _reject(storage, "interrupted initial save")
    with TemporaryDirectory() as root:
        existing = StorageLocalFiles(root, print)
        folder = Path(root) / "cache"
        assert await existing.save(*DOCUMENT, PAUSED) is True
        saved = {path.name: path.read_bytes() for path in folder.iterdir()}
        with patch("storage.os.replace", side_effect=fail_data):
            assert await existing.save(*DOCUMENT, OWNED) is False
        with patch("storage.os.fsync", side_effect=OSError("staged file flush failed")):
            assert await existing.save(*DOCUMENT, OWNED) is False
        assert {path.name: path.read_bytes() for path in folder.iterdir()} == saved
        assert await StorageLocalFiles(root, print).load(*DOCUMENT) == PAUSED
        assert await existing.save(*DOCUMENT, OWNED) is True
        assert await StorageLocalFiles(root, print).load(*DOCUMENT) == OWNED
        # The rename may already be visible even when durability could not be acknowledged.
        with patch("storage.os.fsync", side_effect=fail_directory):
            assert await existing.save(*DOCUMENT, PAUSED) is False
        assert await StorageLocalFiles(root, print).load(*DOCUMENT) == PAUSED


async def _cache_boundaries(storage, cache):
    """Cleanup preserves damaged ownership while ordinary cache entries still expire."""
    past = datetime.now(timezone.utc) - timedelta(days=1)
    assert await storage.save(*DOCUMENT, PAUSED) is True
    meta = cache / META
    meta.write_text(json.dumps({**json.loads(meta.read_bytes()), "expiry": past.isoformat()}))
    saved = {path.name: path.read_bytes() for path in cache.iterdir()}
    for key in (("hypervolt", "other"), ("other", "control_state")):
        assert await storage.save(*key, {"ordinary": True}, expiry=past) is True
        assert await storage.load(*key) is None
    await storage.cleanup()
    assert {path.name: path.read_bytes() for path in cache.iterdir()} == saved
    await _reject(storage, "expired ownership")


def run_hypervolt_file_tests(my_predbat):
    """Run only local file tests in a fresh cache for each case."""
    for case in (_strict_reads, _atomic_updates, _failed_writes, _cache_boundaries):
        with TemporaryDirectory() as root:
            run_async(case(StorageLocalFiles(root, print), Path(root) / "cache"))
    return False
