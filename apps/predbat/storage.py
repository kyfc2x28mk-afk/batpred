# -----------------------------------------------------------------------------
# Predbat Home Battery System
# Copyright Trefor Southwell 2026 - All Rights Reserved
# This application maybe used for personal use only and not for commercial use
# -----------------------------------------------------------------------------
# fmt: off
# pylint: disable=consider-using-f-string
# pylint: disable=line-too-long
# pylint: disable=attribute-defined-outside-init

"""Storage component for Predbat.

Provides an abstract base class StorageBase and a local filesystem implementation
StorageLocalFiles, wrapped in StorageComponent for lifecycle management.

Files are stored under config_root/cache/ as:
  {module}_{filename}.{ext}   — data file (yaml/json/txt)
  {module}_{filename}.meta    — JSON sidecar with format, expiry, module, created
"""

import asyncio
import json
import os
import re
import tempfile
from abc import ABC, abstractmethod
from datetime import datetime, timezone

import aiofiles
import yaml

from component_base import ComponentBase


STORAGE_FORMATS = ("yaml", "json", "text")
STORAGE_EXTENSIONS = {"yaml": "yaml", "json": "json", "text": "txt"}


def _parse_dt_utc(value):
    """Parse an ISO-format datetime string and return a timezone-aware UTC datetime.

    If the parsed value is naive (no tzinfo), it is assumed to be UTC.
    Returns None if parsing fails.
    """
    try:
        dt = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_\-]")


def _safe_name(value):
    """Sanitise a module or filename identifier for safe use in a file path.

    Replaces any character that is not alphanumeric, underscore, or hyphen with
    an underscore. This prevents path-traversal attacks via ``..`` or path
    separators embedded in the identifier.
    """
    return _SAFE_NAME_RE.sub("_", value)


class StorageBase(ABC):
    """Abstract base class for storage backends."""

    @abstractmethod
    async def save(self, module, filename, data, format="yaml", expiry=None, indent=None):
        """Save data for a given module and filename.

        Args:
            module: The calling module name (e.g. 'solis')
            filename: Logical filename identifier
            data: Data to save (will be serialised according to format)
            format: One of 'yaml', 'json', or 'text'
            expiry: Optional datetime (timezone-aware) after which the data is considered stale

        Returns:
            True on success, False on failure
        """
        pass

    @abstractmethod
    async def load(self, module, filename):
        """Load data for a given module and filename.

        Args:
            module: The calling module name
            filename: Logical filename identifier

        Returns:
            Deserialised data, or None if missing or expired
        """
        pass

    @abstractmethod
    async def age(self, module, filename):
        """Return the age of stored data in minutes since it was created.

        Args:
            module: The calling module name
            filename: Logical filename identifier

        Returns:
            Age in minutes as a float, or None if the entry does not exist
        """
        pass

    @abstractmethod
    async def cleanup(self):
        """Delete all expired cached files."""
        pass

    async def save_debug_copy(self, filename, text):
        """Write a plain-text mirror of already-serialised text for a human to find on disk.

        Default no-op: a backend with no real filesystem (there may not be one - see
        debug_history.py) has nothing sensible to do here, and a caller must not have to
        know or care which kind of backend it is talking to before calling this.

        Args:
            filename: Name of the file to write, including its extension
            text: Already-serialised text to write verbatim

        Returns:
            True on success, False otherwise (including "not supported by this backend")
        """
        return False

    async def delete_debug_copy(self, filename):
        """Remove a file previously written by save_debug_copy(). Default no-op.

        Args:
            filename: Name of the file to remove
        """
        return None

    async def load_debug_copy(self, filename):
        """Load text previously written by save_debug_copy(). Default no-op.

        Args:
            filename: Name of the file to read

        Returns:
            The file's text, or None if missing or unsupported by this backend
        """
        return None

    async def _acquire_refresh_lock(self, module, filename):
        """Try to acquire a refresh lock for a key. Default: always succeeds (no coordination).

        Args:
            module: The calling module name
            filename: Logical filename identifier

        Returns:
            True if the caller should perform the refresh.
        """
        return True

    async def _release_refresh_lock(self, module, filename):
        """Release a refresh lock. Default: no-op.

        Args:
            module: The calling module name
            filename: Logical filename identifier
        """
        return None

    async def fetch_cached(self, module, filename, fetch_fn, fresh_minutes=30, stale_minutes=35, format="yaml"):
        """Return cached data if fresh; serve stale while one caller refreshes; else fetch and store.

        Args:
            module: The calling module name
            filename: Logical filename identifier
            fetch_fn: Zero-arg coroutine function that fetches fresh data
            fresh_minutes: Below this age the cached value is returned without refresh
            stale_minutes: Between fresh_minutes and this, serve stale while one caller refreshes
            format: One of 'yaml', 'json', or 'text'

        Returns:
            Cached or freshly fetched data, or None if nothing could be obtained
        """
        age_minutes = await self.age(module, filename)

        if age_minutes is not None and age_minutes < fresh_minutes:
            cached = await self.load(module, filename)
            if cached is not None:
                return cached
            # Entry exists but is expired/unreadable; treat as a miss and re-fetch.
            age_minutes = None
        if age_minutes is not None and age_minutes < stale_minutes:
            cached = await self.load(module, filename)
            if await self._acquire_refresh_lock(module, filename):
                try:
                    data = await fetch_fn()
                    if data is not None:
                        await self.save(module, filename, data, format=format)
                        return data
                except Exception as e:  # pylint: disable=broad-except
                    if hasattr(self, "log") and callable(getattr(self, "log")):
                        self.log("Storage: Warn: refresh failed for {}/{}, serving cached: {}".format(module, filename, e))
                finally:
                    await self._release_refresh_lock(module, filename)
            return cached

        try:
            data = await fetch_fn()
        except Exception as e:  # pylint: disable=broad-except
            if hasattr(self, "log") and callable(getattr(self, "log")):
                self.log("Storage: Warn: fetch failed for {}/{}: {}".format(module, filename, e))
            data = None
        if data is not None:
            await self.save(module, filename, data, format=format)
            return data
        return await self.load(module, filename)


def _unique_fields(pairs):
    """Never let a later duplicate silently cancel a pause or enable control."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate ownership field")
    return result


class _OwnershipLoader(yaml.SafeLoader):
    """Reject ambiguous mappings without changing the loader for ordinary caches."""

    def construct_mapping(self, node, deep=False):
        """Check nested mappings too, including per-device holds."""
        return _unique_fields(self.construct_pairs(node, deep=deep))


def _sync_directory(path):
    """Make a completed rename durable before the caller can send a command."""
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))  # cspell:ignore RDONLY
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


async def _replace_ownership(path, text):
    """Flush a private sibling first. Only the owning task can publish it, never a cancelled worker."""
    directory = os.path.dirname(path)
    descriptor, temporary = tempfile.mkstemp(dir=directory, prefix=".hypervolt-")
    os.close(descriptor)
    try:
        async with aiofiles.open(temporary, "w") as stream:
            await stream.write(text)
            await stream.flush()
            await asyncio.to_thread(os.fsync, stream.fileno())
        os.replace(temporary, path)
        await asyncio.to_thread(_sync_directory, directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class StorageLocalFiles(StorageBase):
    """Local filesystem storage backend.

    Stores files in config_root/cache as {module}_{filename}.{ext} with a JSON
    sidecar {module}_{filename}.meta containing format, expiry, module, and created.
    """

    def __init__(self, config_root, log):
        """Initialise the local file storage backend.

        Args:
            config_root: Root configuration directory path
            log: Logging function
        """
        self.loaded_vetoes = {}
        self.cache_path = os.path.join(config_root, "cache")
        self.debug_path = os.path.join(config_root, "debug")
        self.log = log
        os.makedirs(self.cache_path, exist_ok=True)

    def _data_path(self, module, filename, fmt):
        """Return the full path for a data file."""
        ext = STORAGE_EXTENSIONS.get(fmt, fmt)
        return os.path.join(self.cache_path, "{}_{}.{}".format(_safe_name(module), _safe_name(filename), ext))

    def _meta_path(self, module, filename):
        """Return the full path for the metadata sidecar."""
        return os.path.join(self.cache_path, "{}_{}.meta".format(_safe_name(module), _safe_name(filename)))

    async def _read_vetoes(self, path):
        """An outstanding recovery file can only add restrictions."""
        try:
            async with aiofiles.open(path, "r") as stream:
                values = json.loads(await stream.read(), object_pairs_hook=_unique_fields)
        except FileNotFoundError:
            return {}
        if not isinstance(values, dict) or not values or any(not key.strip() or action not in ("pause", "stop", "disable") or (key == "control") != (action == "disable") for key, action in values.items()):
            raise ValueError("invalid ownership recovery file")
        return values

    async def _save_ownership(self, filename, data):
        """The non-expiring format descriptor is immutable. YAML alone commits a generation."""
        path = self._data_path("hypervolt", "control_state", "yaml")
        meta = self._meta_path("hypervolt", "control_state")
        veto = path[:-5] + ".veto"
        try:
            if filename == "control_veto":
                # While the original pair cannot be read, never replace it with an empty ledger.
                items = await self._read_vetoes(veto)
                for key, action in data.items():
                    if items.get(key) != "pause":
                        items[key] = action
                await _replace_ownership(veto, json.dumps(items))
                return True
            # A pending restriction must be read and reconciled by the controller before it can be retired.
            if await self._read_vetoes(veto) != self.loaded_vetoes:
                raise ValueError("unreconciled Hypervolt restriction")
            text = yaml.safe_dump(data)
            if not os.path.exists(meta):
                if os.path.exists(path):
                    raise ValueError("missing ownership metadata")
                descriptor = {"format": "yaml", "expiry": None, "module": "hypervolt", "created": datetime.now(timezone.utc).isoformat()}
                # An interrupted first creation leaves only metadata, never a usable empty state.
                await _replace_ownership(meta, json.dumps(descriptor))
            await _replace_ownership(path, text)
            if self.loaded_vetoes:
                os.unlink(veto)
                self.loaded_vetoes = {}
                await asyncio.to_thread(_sync_directory, self.cache_path)
            return True
        except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
            self.log("Storage: Error: Hypervolt ownership commit failed ({})".format(type(exc).__name__))
            return False

    async def _load_ownership(self):
        """Absence is never an empty ledger. Reject damage before any state reaches the controller."""
        meta = self._meta_path("hypervolt", "control_state")
        path = self._data_path("hypervolt", "control_state", "yaml")
        try:
            async with aiofiles.open(meta, "r") as stream:
                descriptor = json.loads(await stream.read(), object_pairs_hook=_unique_fields)
        except FileNotFoundError:
            if not os.path.exists(path):
                return None
            raise
        if not isinstance(descriptor, dict) or descriptor.get("module") != "hypervolt" or descriptor.get("format") != "yaml" or descriptor.get("expiry", False) is not None:
            raise ValueError("invalid ownership metadata")
        created = descriptor.get("created")
        if not isinstance(created, str) or datetime.fromisoformat(created).tzinfo is None:
            raise ValueError("invalid ownership timestamp")
        async with aiofiles.open(path, "r") as stream:
            state = yaml.load(await stream.read(), Loader=_OwnershipLoader)
        if not isinstance(state, dict) or not isinstance(state.get("control_enabled"), bool) or not isinstance(state.get("released"), list) or "_veto" in state:
            raise ValueError("incomplete ownership record")
        vetoes = await self._read_vetoes(path[:-5] + ".veto")
        self.loaded_vetoes = vetoes
        if vetoes:
            state["_veto"] = vetoes
        return state

    async def save(self, module, filename, data, format="yaml", expiry=None, indent=None):
        """Save data to disk with a JSON metadata sidecar.

        Args:
            module: The calling module name
            filename: Logical filename identifier
            data: Data to serialise and write
            format: One of 'yaml', 'json', or 'text'
            expiry: Optional timezone-aware datetime after which data is stale

        Returns:
            True on success, False on failure
        """
        if module == "hypervolt" and filename in ("control_state", "control_veto"):
            return await self._save_ownership(filename, data)

        if format not in STORAGE_FORMATS:
            self.log("Storage: Warn: Unknown format '{}' for {}/{}, defaulting to yaml".format(format, module, filename))
            format = "yaml"

        try:
            if format == "yaml":
                text = yaml.safe_dump(data)
            elif format == "json":
                # indent is opt-in rather than always on: most JSON here is machine-only cache
                # (the docs index, API responses) where pretty-printing only inflates the file.
                # Callers that write something a person may open - saved chat conversations - ask
                # for it explicitly.
                text = json.dumps(data, indent=indent) if indent else json.dumps(data)
            else:
                text = str(data)
        except (yaml.YAMLError, TypeError, ValueError) as e:
            self.log("Storage: Error: Failed to serialise {}/{}: {}".format(module, filename, e))
            return False

        data_path = self._data_path(module, filename, format)
        try:
            async with aiofiles.open(data_path, "w") as f:
                await f.write(text)
        except IOError as e:
            self.log("Storage: Error: Failed to write {}: {}".format(data_path, e))
            return False

        if expiry is not None and expiry.tzinfo is None:
            self.log("Storage: Warn: Naive expiry datetime for {}/{} — assuming UTC".format(module, filename))
            expiry = expiry.replace(tzinfo=timezone.utc)

        meta = {
            "format": format,
            "expiry": expiry.isoformat() if expiry is not None else None,
            "module": module,
            "created": datetime.now(timezone.utc).isoformat(),
        }
        meta_path = self._meta_path(module, filename)
        try:
            async with aiofiles.open(meta_path, "w") as f:
                await f.write(json.dumps(meta))
        except IOError as e:
            self.log("Storage: Error: Failed to write metadata {}: {}".format(meta_path, e))
            # Remove the data file so we don't leave an unreadable orphan
            try:
                os.remove(data_path)
            except OSError:
                pass
            return False

        return True

    async def load(self, module, filename):
        """Load data from disk, checking metadata for expiry.

        Args:
            module: The calling module name
            filename: Logical filename identifier

        Returns:
            Deserialised data, or None if missing or expired
        """
        if module == "hypervolt" and filename == "control_state":
            return await self._load_ownership()
        if module == "hypervolt" and filename == "control_veto":
            # A receipt alone can restrict control, never authorise retiring the receipt.
            return await self._read_vetoes(self._data_path(module, "control_state", "yaml")[:-5] + ".veto")

        meta_path = self._meta_path(module, filename)

        if not os.path.exists(meta_path):
            return None

        try:
            async with aiofiles.open(meta_path, "r") as f:
                meta_text = await f.read()
            meta = json.loads(meta_text)
        except (IOError, json.JSONDecodeError) as e:
            self.log("Storage: Warn: Failed to read metadata {}: {}".format(meta_path, e))
            return None

        expiry_str = meta.get("expiry")
        if expiry_str is not None:
            expiry_dt = _parse_dt_utc(expiry_str)
            if expiry_dt is not None and datetime.now(timezone.utc) > expiry_dt:
                return None

        fmt = meta.get("format", "yaml")
        if fmt not in STORAGE_FORMATS:
            self.log("Storage: Warn: Unknown format '{}' in metadata for {}/{}, defaulting to yaml".format(fmt, module, filename))
            fmt = "yaml"
        data_path = self._data_path(module, filename, fmt)

        if not os.path.exists(data_path):
            return None

        try:
            async with aiofiles.open(data_path, "r") as f:
                text = await f.read()
        except IOError as e:
            self.log("Storage: Warn: Failed to read {}: {}".format(data_path, e))
            return None

        try:
            if fmt == "yaml":
                return yaml.safe_load(text)
            elif fmt == "json":
                return json.loads(text)
            else:
                return text
        except (yaml.YAMLError, json.JSONDecodeError) as e:
            self.log("Storage: Warn: Failed to deserialise {}: {}".format(data_path, e))
            return None

    async def age(self, module, filename):
        """Return the age of stored data in minutes since it was created.

        Args:
            module: The calling module name
            filename: Logical filename identifier

        Returns:
            Age in minutes as a float, or None if the entry does not exist
        """
        meta_path = self._meta_path(module, filename)

        if not os.path.exists(meta_path):
            return None

        try:
            async with aiofiles.open(meta_path, "r") as f:
                meta_text = await f.read()
            meta = json.loads(meta_text)
        except (IOError, json.JSONDecodeError):
            return None

        created_str = meta.get("created")
        if not created_str:
            return None

        try:
            created_dt = _parse_dt_utc(created_str)
            if created_dt is None:
                return None
            return (datetime.now(timezone.utc) - created_dt).total_seconds() / 60.0
        except (ValueError, TypeError):
            return None

    async def cleanup(self):
        """Delete expired data and metadata files from the cache directory."""
        if not os.path.exists(self.cache_path):
            return

        now = datetime.now(timezone.utc)
        for entry in os.scandir(self.cache_path):
            if not entry.name.endswith(".meta") or entry.name == "hypervolt_control_state.meta":
                continue

            meta_path = entry.path
            try:
                async with aiofiles.open(meta_path, "r") as f:
                    meta_text = await f.read()
                meta = json.loads(meta_text)
            except (IOError, json.JSONDecodeError):
                continue

            expiry_str = meta.get("expiry")
            if expiry_str is None:
                continue

            try:
                expiry_dt = _parse_dt_utc(expiry_str)
                if expiry_dt is None:
                    continue
            except (ValueError, TypeError):
                continue

            if now <= expiry_dt:
                continue

            module = meta.get("module", "")
            fmt = meta.get("format", "yaml")
            if fmt not in STORAGE_FORMATS:
                fmt = "yaml"
            stem = entry.name[: -len(".meta")]
            ext = STORAGE_EXTENSIONS.get(fmt, fmt)
            data_path = os.path.join(self.cache_path, "{}.{}".format(stem, ext))

            try:
                if os.path.exists(data_path):
                    os.remove(data_path)
            except OSError as e:
                self.log("Storage: Warn: Failed to delete {}: {}".format(data_path, e))

            try:
                os.remove(meta_path)
            except OSError as e:
                self.log("Storage: Warn: Failed to delete {}: {}".format(meta_path, e))

            self.log("Storage: Cleaned up expired cache file {} (module={})".format(stem, module))

    async def save_debug_copy(self, filename, text):
        """Write a plain-text mirror of already-serialised text into config_root/debug/.

        No metadata sidecar and no format envelope - this is both a human-facing file for
        someone to find with File Editor/Samba and the rolling history's primary stored
        content, read back through load_debug_copy(). It is written exactly as given under
        its real filename alongside the raw predbat_debug_*.yaml files that
        switch.predbat_debug_enable already writes to this directory (see #4720).

        Args:
            filename: Name of the file to write, including its extension
            text: Already-serialised text to write verbatim

        Returns:
            True on success, False on failure
        """
        data_path = os.path.join(self.debug_path, os.path.basename(filename))
        try:
            os.makedirs(self.debug_path, exist_ok=True)
            async with aiofiles.open(data_path, "w") as f:
                await f.write(text)
        except IOError as e:
            self.log("Storage: Warn: Failed to write debug copy {}: {}".format(data_path, e))
            return False
        return True

    async def delete_debug_copy(self, filename):
        """Remove a file previously written by save_debug_copy(). Best-effort - a missing file is not an error.

        Args:
            filename: Name of the file to remove
        """
        data_path = os.path.join(self.debug_path, os.path.basename(filename))
        try:
            if os.path.exists(data_path):
                os.remove(data_path)
        except OSError as e:
            self.log("Storage: Warn: Failed to delete debug copy {}: {}".format(data_path, e))

    async def load_debug_copy(self, filename):
        """Load text previously written by save_debug_copy() from config_root/debug/.

        Args:
            filename: Name of the file to read

        Returns:
            The file's text, or None if it does not exist
        """
        data_path = os.path.join(self.debug_path, os.path.basename(filename))
        try:
            async with aiofiles.open(data_path, "r") as f:
                return await f.read()
        except IOError:
            return None


class StorageComponent(ComponentBase):
    """Storage component providing save/load access to a cache backend.

    All other components can access it via self.storage from ComponentBase.
    """

    def initialize(self, **kwargs):
        """Initialise the storage component with a local filesystem backend."""
        self.backend = StorageLocalFiles(self.config_root, self.log)

    async def save(self, module, filename, data, format="yaml", expiry=None, indent=None):
        """Save data via the storage backend.

        Args:
            module: The calling module name
            filename: Logical filename identifier
            data: Data to save
            format: One of 'yaml', 'json', or 'text'
            expiry: Optional timezone-aware expiry datetime

        Returns:
            True on success, False on failure
        """
        return await self.backend.save(module, filename, data, format=format, expiry=expiry, indent=indent)

    async def load(self, module, filename):
        """Load data via the storage backend.

        Args:
            module: The calling module name
            filename: Logical filename identifier

        Returns:
            Deserialised data, or None if missing or expired
        """
        return await self.backend.load(module, filename)

    async def age(self, module, filename):
        """Return the age of stored data in minutes since it was created.

        Args:
            module: The calling module name
            filename: Logical filename identifier

        Returns:
            Age in minutes as a float, or None if the entry does not exist
        """
        return await self.backend.age(module, filename)

    async def fetch_cached(self, module, filename, fetch_fn, fresh_minutes=30, stale_minutes=35, format="yaml"):
        """Fetch-or-cache via the storage backend's stale-while-revalidate helper.

        Args:
            module: The calling module name
            filename: Logical filename identifier
            fetch_fn: Zero-arg coroutine function that fetches fresh data
            fresh_minutes: Below this age the cached value is returned without refresh
            stale_minutes: Between fresh_minutes and this, serve stale while one caller refreshes
            format: One of 'yaml', 'json', or 'text'

        Returns:
            Cached or freshly fetched data, or None if nothing could be obtained
        """
        return await self.backend.fetch_cached(module, filename, fetch_fn, fresh_minutes=fresh_minutes, stale_minutes=stale_minutes, format=format)

    async def save_debug_copy(self, filename, text):
        """Write a plain-text debug-directory mirror via the storage backend.

        Args:
            filename: Name of the file to write, including its extension
            text: Already-serialised text to write verbatim

        Returns:
            True on success, False otherwise
        """
        return await self.backend.save_debug_copy(filename, text)

    async def delete_debug_copy(self, filename):
        """Remove a file previously written by save_debug_copy() via the storage backend.

        Args:
            filename: Name of the file to remove
        """
        return await self.backend.delete_debug_copy(filename)

    async def load_debug_copy(self, filename):
        """Load text previously written by save_debug_copy() via the storage backend.

        Args:
            filename: Name of the file to read

        Returns:
            The file's text, or None if missing
        """
        return await self.backend.load_debug_copy(filename)

    async def run(self, seconds, first):
        """Run the storage component, cleaning up expired files every hour.

        Args:
            seconds: Elapsed seconds since component started
            first: True on first call

        Returns:
            True always
        """
        if seconds % 3600 == 0:
            await self.backend.cleanup()
        self.update_success_timestamp()
        return True
