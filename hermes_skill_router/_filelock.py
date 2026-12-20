"""Portable advisory file locks for the private state and association files.

POSIX uses ``fcntl.flock``; Windows uses ``msvcrt.locking`` on one byte of a dedicated lock file.
Both are OS-level locks, so a process that dies releases them without leaving a stale lock file.
A handle passed here must be opened for binary reading and writing (``a+b`` is the usual choice).
"""

from __future__ import annotations

import hashlib
import os
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised on Windows
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - exercised on POSIX
    msvcrt = None  # type: ignore[assignment]


def backend() -> str:
    """Return the active lock backend name: ``fcntl``, ``msvcrt`` or ``none``."""
    if fcntl is not None:
        return "fcntl"
    if msvcrt is not None:
        return "msvcrt"
    return "none"


def _prepare_windows_lock(handle: Any) -> None:
    """Make sure the one-byte lock region exists and start at offset zero."""
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"\0")
        handle.flush()
    handle.seek(0)


def try_lock(handle: Any) -> bool:
    """Try to take an exclusive non-blocking lock on *handle*; never waits.

    Returns ``True`` when the lock is held, ``False`` when another holder has it. On a platform
    with neither backend the call returns ``True`` (there is no cross-process lock to take) so the
    caller's own thread lock remains the only serialisation.
    """
    if fcntl is not None:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False
    if msvcrt is not None:
        _prepare_windows_lock(handle)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    return True


def unlock(handle: Any) -> None:
    """Release a lock taken by :func:`try_lock`. Best effort; closing *handle* also releases it."""
    if fcntl is not None:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        return
    if msvcrt is not None:
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass


def mutex_supported() -> bool:
    """Whether named kernel mutexes are available on this platform."""
    return os.name == "nt"


def _mutex_name(key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    return f"Local\\hermes-skill-router-{digest}"


def acquire_mutex(key: str) -> Any:
    """Block until the named Windows mutex for *key* is held; return its handle.

    Kernel mutexes leave no file behind and are released by the OS when the process exits, which
    makes them a directory-level lock replacement where no lock file may be created. Raises
    ``OSError`` when the mutex cannot be created or waited for.
    """
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.ReleaseMutex.argtypes = [wintypes.HANDLE]
    kernel32.ReleaseMutex.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.CreateMutexW(None, False, _mutex_name(key))
    if not handle:
        raise OSError(f"CreateMutexW failed: {ctypes.get_last_error()}")
    result = kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
    if result not in (0x00000000, 0x00000080):  # WAIT_OBJECT_0 or WAIT_ABANDONED
        kernel32.CloseHandle(handle)
        raise OSError(f"WaitForSingleObject failed: {result}")
    return (kernel32, handle)


def release_mutex(token: Any) -> None:
    """Release a mutex token returned by :func:`acquire_mutex`; best effort."""
    if not token:
        return
    kernel32, handle = token
    try:
        kernel32.ReleaseMutex(handle)
    except Exception:
        pass
    try:
        kernel32.CloseHandle(handle)
    except Exception:
        pass
