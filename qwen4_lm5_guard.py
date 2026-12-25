"""Sampled macOS watchdog for the standalone LM5 parity process group."""
import ctypes
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

STOP_BYTES = 10 << 30
FREE_FLOOR = 30


class Usage(ctypes.Structure):
    _fields_ = [('uuid', ctypes.c_ubyte * 16)] + [
        (name, ctypes.c_uint64) for name in (
            'user', 'system', 'package_wakes', 'interrupt_wakes', 'pageins',
            'wired', 'resident', 'footprint', 'start', 'exit', 'child_user',
            'child_system', 'child_package', 'child_interrupt', 'child_pageins',
            'child_elapsed', 'disk_read', 'disk_write')]


def footprint(pid):
    usage = Usage()
    lib = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
    lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    if lib.proc_pid_rusage(pid, 2, ctypes.byref(usage)):
        raise OSError(ctypes.get_errno(), f'Cannot read physical footprint of {pid}')
    return usage.footprint


def system_state():
    pressure = int(subprocess.check_output(
        ['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], text=True, timeout=2))
    text = subprocess.check_output(['memory_pressure', '-Q'], text=True, timeout=2)
    match = re.search(r'System-wide memory free percentage:\s*(\d+)%', text)
    if not match:
        raise RuntimeError('Cannot establish system memory headroom')
    return pressure, int(match[1])


def safe(total, pressure, free_percent):
    return 0 <= total < STOP_BYTES and pressure == 1 and FREE_FLOOR <= free_percent <= 100


def group_pids(group):
    rows = subprocess.check_output(['ps', '-axo', 'pid=,pgid='], text=True, timeout=2)
    return [int(pid) for pid, pgid in (line.split() for line in rows.splitlines())
            if int(pgid) == group]


def check_lane(group=None):
    power = subprocess.check_output(['pmset', '-g', 'batt'], text=True, timeout=2)
    if 'AC Power' not in power:
        raise RuntimeError('AC power required')
    rows = subprocess.check_output(['ps', '-axww', '-o', 'pid=,pgid=,args='],
                                   text=True, timeout=2)
    for line in rows.splitlines():
        pid, pgid, *command = line.split(None, 2)
        args = command[0] if command else ''
        if int(pid) == os.getpid() or int(pgid) == group:
            continue
        if re.search(r'(^|[/\s])(?:[\w.-]*qwen4[\w.-]*\.py|llama-(?:server|bench|cli|completion)'
                     r'|bench-native-target-checkpoint|qualify_ssd_actual_query_ranked\.py'
                     r'|mlx_lm\.(?:server|generate)|bench_inkling_inference\.py)(?:\s|$)', args):
            raise RuntimeError(f'GPU lane occupied by pid {pid}')


def confirm_exit(child):
    # macOS may release the footprint just before waitpid reports exit.
    # No further work is allowed with a missing sample.
    try:
        child.wait(timeout=.02)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('Missing group footprint') from exc
    if group_pids(child.pid):
        raise RuntimeError('Active descendants after missing group footprint')


def stop(child):
    if child.poll() is not None and not group_pids(child.pid):
        return
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        if child.poll() is None:
            child.kill()
    child.wait(timeout=5)
    if group_pids(child.pid):
        raise RuntimeError('Worker group did not drain')


def supervise(command, report, *, stderr=None):
    with (Path.home() / '.qwen4-gpu.lock').open('a') as lock, report.open('x') as out:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        child = None
        peak, minimum, completed = 0, 100, False
        try:
            while True:
                check_lane(child.pid if child else None)
                pressure, free = system_state()
                total = 0
                if child:
                    pids = group_pids(child.pid)
                    for pid in pids:
                        try:
                            total += footprint(pid)
                        except OSError:
                            if pid in group_pids(child.pid) and child.poll() is None:
                                raise
                    if not total and child.poll() is None:
                        if not peak or not safe(peak, pressure, free):
                            raise RuntimeError('Missing group footprint')
                        confirm_exit(child)
                peak, minimum = max(peak, total), min(minimum, free)
                if not safe(total, pressure, free):
                    raise RuntimeError(f'Unsafe memory: {total=} {pressure=} {free=}')
                if not child:
                    env = dict(os.environ, QWEN4_MEMORY_GUARD_PID=str(os.getpid()),
                               QWEN4_LOCK_FD=str(lock.fileno()))
                    child = subprocess.Popen(command, env=env, stderr=stderr, start_new_session=True,
                                             pass_fds=(lock.fileno(),))
                elif child.poll() is not None:
                    if child.returncode or not peak:
                        raise RuntimeError(f'Parity worker failed or unsampled: {child.returncode}')
                    completed = True
                    break
                time.sleep(.1)
        finally:
            try:
                if child:
                    stop(child)
            except BaseException:
                completed = False
                raise
            finally:
                json.dump(dict(completed=completed, limit_bytes=16 << 30, stop_bytes=STOP_BYTES,
                               peak_sampled_footprint_bytes=peak, minimum_free_percent=minimum,
                               free_floor_percent=FREE_FLOOR, required_pressure=1), out, indent=2)
