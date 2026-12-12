"""Isolated runner for method codecs (visible train-slice copy; eval/test has its own).

Started by eval/train/evaluate.py as
    python -I codec_worker.py <config.json>
with CUDA hidden.  It reads one JSON task per line on stdin and answers one
JSON line per task on stdout.  Every task runs in a fresh child forked from
this process, so nothing a codec does while handling one cache (one encode or
one decode) is visible while it handles another.

The child:
  * replaces stdin/stdout/stderr (the protocol pipes) with /dev/null and the
    entry log,
  * gets a CPU-time limit (RLIMIT_CPU) and no core dumps,
  * installs an audit-hook sandbox: reads are limited to the codec code
    directories, the entry directory, the Python installation and the task's
    own input; writes to the task's own outputs; no subprocesses, sockets,
    ctypes, environment changes, gc introspection or rlimit changes, and no
    model-loading packages (transformers, safetensors, ...),
  * imports the codec module, calls load(entry_dir), then encode() or decode(),
  * writes the outputs and exits.
"""
from __future__ import annotations

import importlib.util
import json
import math  # noqa: F401  (pre-imported for codecs)
import os
import resource
import signal
import struct  # noqa: F401
import sys
import threading
import time
import traceback
import zlib  # noqa: F401

import numpy as np
import torch

BLOCKED_MODULES = frozenset({
    "transformers", "safetensors", "accelerate", "huggingface_hub", "tokenizers", "vllm",
    "sglang", "optimum", "peft", "bitsandbytes", "llama_cpp", "auto_gptq", "awq", "deepspeed",
    "flash_attn", "xformers", "urllib3", "requests",
})
BLOCKED_EVENTS = frozenset({
    "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "os.kill",
    "os.killpg", "os.putenv", "os.unsetenv", "os.remove", "os.rename", "os.rmdir", "os.mkdir",
    "os.symlink", "os.link", "os.truncate", "os.chmod", "os.chown", "os.chflags", "os.lchflags",
    "os.utime", "os.setxattr", "os.removexattr", "os.chdir", "pty.spawn", "subprocess.Popen",
    "gc.get_objects", "gc.get_referrers", "gc.get_referents", "sys._current_frames",
    "sys.addaudithook", "resource.setrlimit", "resource.prlimit", "sqlite3.connect",
    "urllib.Request", "http.client.connect", "webbrowser.open", "shutil.copyfile",
    "shutil.copymode", "shutil.copystat", "shutil.copytree", "shutil.rmtree", "shutil.move",
    "shutil.chown", "shutil.make_archive", "shutil.unpack_archive",
})
BLOCKED_PREFIXES = ("ctypes.", "socket.", "_posixsubprocess", "winreg.", "sys.remote_exec")


def _install_sandbox(read_roots, read_files, write_files):
    realpath, fsdecode, sep = os.path.realpath, os.fsdecode, os.sep
    roots = tuple(realpath(r) for r in read_roots)
    rfiles = frozenset(realpath(f) for f in read_files)
    wfiles = frozenset(realpath(f) for f in write_files)
    wmask = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def readable(p: str) -> bool:
        if p in rfiles or p in wfiles:
            return True
        for r in roots:
            if p == r or p.startswith(r + sep):
                return True
        return False

    def check(path, writing: bool) -> None:
        p = realpath(fsdecode(path))
        if writing:
            if p not in wfiles:
                raise PermissionError(f"sandbox: write to {p} denied")
        elif not readable(p):
            raise PermissionError(f"sandbox: read of {p} denied")

    def hook(event, args):
        if event == "open":
            path, mode, flags = args
            if path is None or isinstance(path, int):
                return
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags > 0 and bool(flags & wmask))
            check(path, writing)
            return
        if event in BLOCKED_EVENTS or event.startswith(BLOCKED_PREFIXES):
            raise PermissionError(f"sandbox: {event} denied")
        if event == "import":
            name = args[0] or ""
            if name.split(".")[0] in BLOCKED_MODULES:
                raise ImportError(f"sandbox: import of {name} denied")

    # Native file entry points that bypass the "open" audit event.
    orig_from_file = torch.from_file
    orig_ustorage_from_file = torch.UntypedStorage.from_file
    orig_writer = torch._C.PyTorchFileWriter
    orig_reader = torch._C.PyTorchFileReader
    orig_save = torch.save

    def from_file(filename, *a, **k):
        check(filename, bool(k.get("shared", a[0] if a else False)))
        return orig_from_file(filename, *a, **k)

    def ustorage_from_file(filename, *a, **k):
        check(filename, bool(k.get("shared", a[0] if a else False)))
        return orig_ustorage_from_file(filename, *a, **k)

    def writer(arg, *a, **k):
        if isinstance(arg, (str, bytes, os.PathLike)):
            check(arg, True)
        return orig_writer(arg, *a, **k)

    def reader(arg, *a, **k):
        if isinstance(arg, (str, bytes, os.PathLike)):
            check(arg, False)
        return orig_reader(arg, *a, **k)

    def save(obj, f, *a, **k):
        if isinstance(f, (str, bytes, os.PathLike)):
            check(f, True)
        return orig_save(obj, f, *a, **k)

    torch.from_file = from_file
    torch.UntypedStorage.from_file = staticmethod(ustorage_from_file)
    torch._C.PyTorchFileWriter = writer
    torch._C.PyTorchFileReader = reader
    torch.save = save
    sys.addaudithook(hook)


# ----------------------------------------------------------------------------
# OS-level filesystem/network sandbox (Linux Landlock), applied before the
# audit hooks.  It covers what audit hooks cannot see: native code paths inside
# torch/numpy that open files, spawn helpers or use sockets.  Best effort: when
# the kernel lacks Landlock the audit-hook sandbox alone applies and the
# worker log says so.
# ----------------------------------------------------------------------------
_LL_FS_ALL = [(1 << 13) - 1, (1 << 14) - 1, (1 << 15) - 1, (1 << 15) - 1, (1 << 16) - 1, (1 << 16) - 1]
_LL_EXECUTE, _LL_WRITE_FILE, _LL_READ_FILE, _LL_READ_DIR = 1, 2, 4, 8
_LL_TRUNCATE, _LL_IOCTL_DEV = 1 << 14, 1 << 15


def _landlock(read_dirs, list_dirs, read_files, write_files) -> str:
    import ctypes

    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        abi = libc.syscall(444, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
        if abi < 1:
            return f"landlock unavailable (errno {ctypes.get_errno()})"
        abi = int(abi)
        fs_all = _LL_FS_ALL[min(abi, 6) - 1]

        class RulesetAttr(ctypes.Structure):
            _fields_ = [("fs", ctypes.c_uint64), ("net", ctypes.c_uint64), ("scoped", ctypes.c_uint64)]

        class PathBeneath(ctypes.Structure):
            _pack_ = 1
            _fields_ = [("allowed", ctypes.c_uint64), ("fd", ctypes.c_int32)]

        attr = RulesetAttr(fs_all, 3 if abi >= 4 else 0, 3 if abi >= 6 else 0)
        size = 24 if abi >= 6 else (16 if abi >= 4 else 8)
        rs = libc.syscall(444, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
        if rs < 0:
            return f"landlock_create_ruleset failed (errno {ctypes.get_errno()})"
        file_mask = _LL_EXECUTE | _LL_WRITE_FILE | _LL_READ_FILE | (_LL_TRUNCATE if abi >= 3 else 0) | (
            _LL_IOCTL_DEV if abi >= 5 else 0)

        def add(path, access):
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                return
            try:
                if not os.path.isdir(path):
                    access &= file_mask
                rule = PathBeneath(access & fs_all, fd)
                if libc.syscall(445, ctypes.c_int(rs), ctypes.c_int(1), ctypes.byref(rule), ctypes.c_uint32(0)) < 0:
                    raise OSError(ctypes.get_errno(), f"landlock_add_rule {path}")
            finally:
                os.close(fd)

        for d in read_dirs:
            add(d, _LL_READ_FILE | _LL_READ_DIR)
        for d in list_dirs:
            add(d, _LL_READ_DIR)
        for f in read_files:
            add(f, _LL_READ_FILE)
        for f in write_files:
            add(f, _LL_READ_FILE | _LL_WRITE_FILE | (_LL_TRUNCATE if abi >= 3 else 0))
        if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
            return f"prctl(NO_NEW_PRIVS) failed (errno {ctypes.get_errno()})"
        if libc.syscall(446, ctypes.c_int(rs), ctypes.c_uint32(0)) < 0:
            return f"landlock_restrict_self failed (errno {ctypes.get_errno()})"
        os.close(rs)
        return f"landlock ABI {abi} enforced"
    except Exception as exc:  # noqa: BLE001
        return f"landlock error: {exc}"


def _python_roots() -> list[str]:
    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}
    for p in sys.path:
        if p and os.path.isdir(p) and ("site-packages" in p or "dist-packages" in p or "python3" in p):
            roots.add(p)
    roots.update({"/usr/lib", "/usr/local/lib", "/usr/share", "/etc", "/proc/self", "/proc/cpuinfo",
                  "/proc/meminfo", "/sys/devices/system/cpu", "/sys/fs/cgroup", "/dev/null",
                  "/dev/urandom", "/dev/zero", "/opt/conda/lib"})
    return sorted(r for r in roots if r)


def _child(task: dict, cfg: dict) -> None:
    code = 3
    try:
        devnull = os.open(os.devnull, os.O_RDONLY)
        logfd = os.open(cfg["log"], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(devnull, 0)
        os.dup2(logfd, 1)
        os.dup2(logfd, 2)
        os.close(devnull)
        os.close(logfd)
        sys.stdout = os.fdopen(1, "w", buffering=1)
        sys.stderr = os.fdopen(2, "w", buffering=1)
        cpu = int(cfg["cpu_seconds"])
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 5))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        torch.set_num_threads(int(cfg["threads"]))
        sys.dont_write_bytecode = True

        meta = json.loads(open(task["meta"], encoding="utf-8").read())
        info = meta["model_info"]
        L, H, d = info["num_layers"], info["num_kv_heads"], info["head_dim"]
        n = int(meta["num_tokens"])
        positions = torch.arange(int(meta["start_position"]), int(meta["start_position"]) + n, dtype=torch.long)
        if task["role"] == "encode":
            arr = np.fromfile(task["input"], dtype=np.float32)
            if arr.size != 2 * L * H * n * d:
                raise ValueError("encoder input has unexpected size")
            arr = arr.reshape(2, L, H, n, d)
            payload_in = None
            outputs = task["outputs"]
            write_files = list(outputs.values())
        else:
            arr = None
            with open(task["input"], "rb") as fh:
                payload_in = fh.read()
            write_files = [task["output"]]
        print(f"[worker] {task['role']} {os.path.basename(task['meta'])} n={n}", flush=True)

        read_roots = list(cfg["code_dirs"]) + [cfg["entry_dir"]] + _python_roots()
        for f in write_files:  # outputs exist before the sandbox; nothing else can be created
            os.close(os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644))
        system_dirs = ["/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin", "/etc", "/opt", "/proc", "/sys"]
        status = _landlock(read_dirs=system_dirs + read_roots, list_dirs=[cfg["import_root"]],
                           read_files=["/dev/null", "/dev/zero", "/dev/urandom", "/dev/random"],
                           write_files=write_files)
        print(f"[worker] {status}", flush=True)
        _install_sandbox(read_roots, [task["meta"], task["input"]], write_files)

        sys.path.insert(0, cfg["import_root"])
        spec = importlib.util.spec_from_file_location("gym_codec", cfg["module"])
        module = importlib.util.module_from_spec(spec)
        sys.modules["gym_codec"] = module
        spec.loader.exec_module(module)
        state = module.load(cfg["entry_dir"])

        if task["role"] == "encode":
            for target, out_path in outputs.items():
                keys = torch.from_numpy(arr[0].copy())
                values = torch.from_numpy(arr[1].copy())
                payload = module.encode(state, keys, values, positions.clone(), float(target), dict(info))
                if not isinstance(payload, (bytes, bytearray, memoryview)):
                    raise TypeError(f"encode must return bytes, got {type(payload).__name__}")
                with open(out_path, "wb") as fh:
                    fh.write(bytes(payload))
        else:
            result = module.decode(state, payload_in, n, positions.clone(), float(meta["target_ratio"]), dict(info))
            if not (isinstance(result, (tuple, list)) and len(result) == 2):
                raise TypeError("decode must return (keys, values)")
            out = []
            for t in result:
                t = torch.as_tensor(t).detach().to("cpu", torch.float32).contiguous()
                if tuple(t.shape) != (L, H, n, d):
                    raise ValueError(f"decoded tensor shape {tuple(t.shape)} != {(L, H, n, d)}")
                out.append(t.numpy())
            with open(task["output"], "wb") as fh:
                fh.write(np.stack(out).astype(np.float32).tobytes())
        code = 0
    except BaseException:  # noqa: BLE001 - report anything the codec raises
        try:
            traceback.print_exc()
            sys.stderr.flush()
        except BaseException:
            pass
        code = 3
    finally:
        os._exit(code)


def main() -> None:
    cfg = json.loads(open(sys.argv[1], encoding="utf-8").read())
    proto_in = sys.stdin
    proto_out = sys.stdout
    for line in proto_in:
        line = line.strip()
        if not line:
            continue
        task = json.loads(line)
        if task.get("role") == "exit":
            break
        sys.stdout.flush()
        sys.stderr.flush()
        t0 = time.time()
        pid = os.fork()
        if pid == 0:
            _child(task, cfg)
        timer = threading.Timer(float(cfg["wall_guard_seconds"]), lambda: os.kill(pid, signal.SIGKILL))
        timer.daemon = True
        timer.start()
        _, status, usage = os.wait4(pid, 0)
        timer.cancel()
        timer.join()
        result = {
            "ok": os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0,
            "exit": os.WEXITSTATUS(status) if os.WIFEXITED(status) else None,
            "signal": os.WTERMSIG(status) if os.WIFSIGNALED(status) else None,
            "cpu_seconds": usage.ru_utime + usage.ru_stime,
            "wall_seconds": time.time() - t0,
        }
        proto_out.write(json.dumps(result) + "\n")
        proto_out.flush()


if __name__ == "__main__":
    main()
