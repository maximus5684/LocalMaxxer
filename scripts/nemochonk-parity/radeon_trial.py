#!/usr/bin/env python3
r"""Guarded fixed-token logits trials on the shared AMD desktop.

Coordinator only. Use the installed desktop user's existing Caldera lock and
local Docker daemon. --check-access reports host observations without starting
a container or opening a GPU device. No service management or image pulls.

  python3 radeon_trial.py --binary /path/to/lmx-engine \
      --binary-sha256 HEX --fixture /path/to/fixture.gguf --fixture-sha256 HEX \
      --library-dir /usr/lib/x86_64-linux-gnu \
      --loader /lib64/ld-linux-x86-64.so.2 \
      --icd /usr/share/vulkan/icd.d/radeon_icd.json

The interface is lmx-engine nemochonk-vk-logits FIXTURE 0 16777216 IDS.
Only the pinned Radeon render node is visible to the container; the synthetic
test also limits explicit Vulkan allocations to 16 MiB inside the host caps.
Use --workload full-q2k with the pinned read-only official GGUF and an 8 GiB
explicit Vulkan budget. --backend cpu runs its matched no-device baseline.
The output directory contains candidate.json, stderr.log and result.json.
Compare candidate.json against the independent CPU oracle only after a pass.
An access check is a snapshot, not a reservation. The trial rechecks access
under the same lock and holds it through cleanup.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass


GIB = 1 << 30
RAM = 48 * GIB
VRAM = 11 * GIB
DIAGNOSTIC_BUDGET = 16 << 20
PCI = '0000:03:00.0'
RENDER = Path('/dev/dri/renderD128')
GPU = Path('/sys/bus/pci/devices') / PCI
REGION = f'drm/{PCI}/vram'
BOOT = Path('/proc/sys/kernel/random/boot_id')
CGROUP = Path('/sys/fs/cgroup/system.slice')
# Full ID from Caldera's run-container-trial.py. Require the local tag to match.
IMAGE = 'sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18'
FIXTURE_DIGEST = '869a3bd7a41383a054fa8514adcd3642a433102cd6ec554ca10c4cde8a4cc0b2'
FIXTURE_BYTES = 1_286_176
TOKENS = (1, 259, 102, 35, 103, 104, 105, 35, 106, 107, 108, 175, 91, 137, 76, 232, 1, 106, 154)
MAX_OUTPUT = 16 << 20
LABEL = 'org.localmaxxer.nemochonk-radeon-trial'
SERVICES = ('strata-m5-nano.service', 'caldera-m5-nano.service')
INCIDENT = re.compile(
    r'amdgpu.*(?:ring .*timeout|gpu reset|vm fault|gpu fault|page fault|ENOMEM|failed to (?:allocate|submit|pin))'
    r'|kfd.*(?:fatal|out of memory)|oom-kill|out of memory: killed process'
    r'|gnome-shell.*(?:segfault|dumped core|aborted)|gnome-session.*(?:unrecoverable|fatal)', re.I)


@dataclass(frozen=True)
class Workload:
    digest: str
    size: int
    vocab: int
    tokens: tuple
    budget: int
    output_limit: int
    time_limit: int


SYNTHETIC = Workload(FIXTURE_DIGEST, FIXTURE_BYTES, 260, TOKENS, DIAGNOSTIC_BUDGET, MAX_OUTPUT, 60)
FULL_Q2K = Workload('20c1720df89bcddcb00ffb9b27f99baa6473c96080219cee432451ac79b90505',
                    44222280096, 262144, (1, 21424, 1044, 7451), 8 * GIB, 48 << 20, 180)
WORKLOADS = {'synthetic': SYNTHETIC, 'full-q2k': FULL_Q2K}

# Only the image's shell and coreutils execute before this gate. The candidate,
# host loader and Vulkan libraries cannot run until all three caps are live.
GATED = '''
for step in $(seq 1 180); do
    test ! -f /gate/go || break
    sleep 0.25
done
test -f /gate/go
test "$(cat /proc/self/cgroup)" = "0::/"
test "$(cat /sys/fs/cgroup/memory.max)" = 51539607552
test "$(cat /sys/fs/cgroup/memory.swap.max)" = 0
test "$(awk '$1=="drm/0000:03:00.0/vram" {print $2}' /sys/fs/cgroup/dmem.max)" = 11811160064
printf 'LIVE_CAPS ram_bytes=51539607552 swap_bytes=0 vram_bytes=11811160064\\n' >&2
case "$1" in 60|180) limit="$1" ;; *) exit 1 ;; esac
shift
started=$(/usr/bin/date +%s%N)
status=0
/usr/bin/timeout --kill-after=3s "${limit}s" "$@" || status=$?
ended=$(/usr/bin/date +%s%N)
printf 'WORKLOAD_WALL_NS %s\\n' "$((ended - started))" >&2
printf 'WORKLOAD_MEMORY_PEAK_BYTES %s\\n' "$(cat /sys/fs/cgroup/memory.peak)" >&2
exit "$status"
'''
# Same device-free, single-file bind pattern as Caldera. Root inside the
# ordinary Docker container writes only the trial's verified cgroup control.
SET_CAP = '''
test "$1" = drm/0000:03:00.0/vram
test "$2" = 11811160064
test "$(awk -v key="$1" '$1==key {print $2}' /trial-dmem.max)" = max
printf '%s %s\\n' "$1" "$2" > /trial-dmem.max
test "$(awk -v key="$1" '$1==key {print $2}' /trial-dmem.max)" = "$2"
'''


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class Busy(Exception):
    pass


@contextmanager
def trial_lock(path):
    # No O_CREAT, O_TRUNC or replacement. Read-only flock works on this local
    # Linux filesystem, and is the same inode locked by the Caldera runner.
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        require(stat.S_ISREG(os.fstat(fd).st_mode), 'Caldera lock must be an existing regular file')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Busy('Caldera native trial lock is occupied') from exc
        require(os.path.samestat(os.fstat(fd), path.stat()), 'Caldera lock changed')
        yield
    finally:
        os.close(fd)


def command(*args, timeout=8, codes=(0,), env=None, quiet_stderr=False):
    result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                            text=True, timeout=timeout, env=env)
    require(result.returncode in codes,
            f'{Path(args[0]).name} {args[1]} exited {result.returncode}: {result.stderr.strip()}')
    require(not quiet_stderr or not result.stderr.strip(),
            f'{Path(args[0]).name} reported uncertain access: {result.stderr.strip()}')
    return result.stdout


def quiet():
    states = {}
    for manager in ('--system', '--user'):
        for unit in SERVICES:
            name = f'{manager[2:]}:{unit}'
            output = command('/usr/bin/systemctl', manager, 'show', unit, '-p',
                             'LoadState,ActiveState,UnitFileState,MainPID,InvocationID,ControlGroup')
            props = dict(line.split('=', 1) for line in output.splitlines())
            allowed_load = ('loaded',) if manager == '--system' else ('loaded', 'not-found')
            require(props['LoadState'] in allowed_load and props['ActiveState'] in ('inactive', 'failed')
                    and props['MainPID'] == '0', f'Inference service not quiescent: {name}')
            if manager == '--system' and unit == SERVICES[1]:
                require(props['UnitFileState'] == 'disabled', 'Installed Caldera must remain disabled')
            if props['ControlGroup']:
                events = Path('/sys/fs/cgroup') / props['ControlGroup'].lstrip('/') / 'cgroup.events'
                require(dict(line.split() for line in events.read_text().splitlines())['populated'] == '0',
                        f'Inference cgroup still populated: {name}')
            states[name] = props
        jobs = command('/usr/bin/systemctl', manager, 'list-jobs', '--no-legend', '--plain')
        require(not any(unit in jobs for unit in SERVICES), f'Inference service job pending: {manager}')
    require(not command('/usr/bin/ss', '-H', '-ltn',
                        'sport = :8098 or sport = :8108 or sport = :8118 or sport = :11434').strip(),
            'Known inference listener still present')
    require(not command('/usr/bin/pgrep', '-x', 'basalt|strata-engine|llama-server|ollama|lmx-engine',
                        codes=(0, 1)).strip(), 'Known inference process still present')
    return states


def desktop():
    pids = command('/usr/bin/pgrep', '-u', str(os.getuid()), '-x', 'gnome-shell', codes=(0, 1)).split()
    require(bool(pids), 'Cannot establish desktop GNOME Shell identity')
    return BOOT.read_text().strip(), {
        pid: Path('/proc', pid, 'stat').read_text().rsplit(') ', 1)[1].split()[19] for pid in pids}


def render_group():
    sysnode = Path('/sys/class/drm/renderD128')
    require(sysnode.joinpath('device').resolve(strict=True) == GPU.resolve(strict=True)
            and (GPU / 'vendor').read_text().strip() == '0x1002'
            and (GPU / 'driver').resolve(strict=True).name == 'amdgpu', 'Wrong Radeon PCI identity')
    node = RENDER.stat()
    require(stat.S_ISCHR(node.st_mode) and f'{os.major(node.st_rdev)}:{os.minor(node.st_rdev)}'
            == (sysnode / 'dev').read_text().strip(), 'Wrong render device identity')
    require(node.st_gid != 0, 'Unexpected root-owned render group')
    return node.st_gid


def headroom(ram_floor, gpu_floor):
    mem = next(line.split() for line in Path('/proc/meminfo').read_text().splitlines()
               if line.startswith('MemAvailable:'))
    require(len(mem) == 3 and mem[2] == 'kB' and int(mem[1]) > 0, 'Invalid MemAvailable')
    total = int((GPU / 'mem_info_vram_total').read_text())
    used = int((GPU / 'mem_info_vram_used').read_text())
    require(0 <= used <= total, 'Invalid physical GPU memory readings')
    sample = {'ram_gib': int(mem[1]) * 1024 / GIB, 'vram_gib': (total - used) / GIB}
    require(sample['ram_gib'] >= ram_floor and sample['vram_gib'] >= gpu_floor,
            f'Insufficient shared desktop headroom: {sample}')
    return sample


def check_journal(since):
    until = time.time()
    require(until >= since, 'Host clock moved backwards')
    logs = command('/usr/bin/journalctl', '-b', '--since', f'@{since:.6f}', '--until',
                   f'@{until:.6f}', '--no-pager', '-o', 'cat', quiet_stderr=True)
    require(not INCIDENT.search(logs), 'New GPU, OOM or desktop incident in journal')
    return until


def stage_file(source, destination, digest, limit, executable=False):
    require(re.fullmatch(r'[0-9a-f]{64}', digest), 'Expected a full lowercase SHA-256')
    source = source.resolve(strict=True)
    require(source.is_file() and 0 < source.stat().st_size <= limit, f'Unexpected payload size: {source}')
    if executable:
        require(os.access(source, os.X_OK), 'Candidate is not executable')
    h = hashlib.sha256()
    size = 0
    with source.open('rb') as inp, destination.open('xb') as out:
        while chunk := inp.read(1 << 20):
            size += len(chunk)
            require(size <= limit, 'Payload exceeds size bound')
            h.update(chunk)
            out.write(chunk)
    require(h.hexdigest() == digest, f'SHA-256 mismatch: {source}')
    destination.chmod(0o500 if executable else 0o400)


def stage_runtime(args, root, workload):
    require(args.fixture_sha256 == workload.digest, 'Expected the pinned workload digest')
    model = root / 'fixture.gguf'
    if workload is FULL_Q2K:
        source = args.fixture.resolve(strict=True)
        info = source.stat()
        require(source.name == 'NemoChonk-Nano-95B-A7B-Preview-Q2_K.gguf'
                and stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o400
                and info.st_uid == os.getuid() and info.st_size == workload.size,
                'Expected the pinned, read-only staged full Q2_K file')
        # A second 44 GB copy would run the shared desktop out of disk. Only
        # a same-filesystem link to the exact hashed file is used for this bind.
        os.link(source, model)
        with model.open('rb') as actual:
            require(os.path.samestat(info, os.fstat(actual.fileno())), 'Q2_K inode changed while staging')
            require(hashlib.file_digest(actual, 'sha256').hexdigest() == workload.digest,
                    'Q2_K bytes do not match the pinned checkpoint')
            os.posix_fadvise(actual.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    else:
        stage_file(args.fixture, model, workload.digest, workload.size)
    require(model.stat().st_size == workload.size, 'Unexpected fixture size')
    stage_file(args.binary, root / 'candidate', args.binary_sha256, 512 << 20, executable=True)
    with (root / 'candidate').open('rb') as candidate:
        require(candidate.read(4) == b'\x7fELF', 'Expected a native ELF diagnostic executable')
    libs = args.library_dir.resolve(strict=True)
    loader = args.loader.resolve(strict=True)
    icd = args.icd.resolve(strict=True)
    require(libs.is_dir() and libs not in (Path('/'), Path.home()) and loader.is_file()
            and loader.is_relative_to(libs) and loader.name == 'ld-linux-x86-64.so.2',
            'Provide an explicit x86-64 loader within the library directory')
    require((libs / 'libvulkan.so.1').resolve(strict=True).is_relative_to(libs)
            and (libs / 'libvulkan.so.1').is_file(), 'Vulkan loader library absent')
    require(icd.is_file() and icd.stat().st_size < 65536, 'Invalid Radeon ICD manifest')
    manifest = json.loads(icd.read_text())
    driver = Path(manifest['ICD']['library_path'])
    if not driver.is_absolute():
        driver = libs / driver
    driver = driver.resolve(strict=True)
    require(driver.is_file() and driver.is_relative_to(libs) and driver.name == 'libvulkan_radeon.so',
            'Expected Mesa Radeon Vulkan ICD inside the explicit library directory')
    manifest['ICD']['library_path'] = str(Path('/trial-libs') / driver.relative_to(libs))
    (root / 'radeon.json').write_text(json.dumps(manifest) + '\n')
    return libs, loader


def bind(source, destination, readonly=True):
    require(source.exists() and not any(ch in str(source) for ch in ',\n\r"'),
            f'Invalid or missing explicit bind source: {source}')
    return ['--mount', f'type=bind,src={source},dst={destination}' + (',readonly' if readonly else '')]


def common(name, trial_id, cgroupns='private'):
    return ['--name', name, '--label', f'{LABEL}={trial_id}', '--pull=never', '--network=none',
            '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges', '--restart=no',
            f'--cgroupns={cgroupns}', '--pids-limit=128', '--log-driver=local', '--log-opt=max-size=16m',
            '--log-opt=max-file=1', '--log-opt=compress=false', '--ulimit=fsize=16777216:16777216']


def diagnostic(workload=SYNTHETIC, backend='vulkan'):
    args = ['/trial/candidate', 'nemochonk-vk-logits' if backend == 'vulkan' else 'nemochonk-logits',
            '/trial/fixture.gguf']
    if backend == 'vulkan':
        args.extend(('0', str(workload.budget)))
    return [*args, *map(str, workload.tokens)]


def candidate_args(name, trial_id, root, libs, loader, gid, workload=SYNTHETIC, backend='vulkan', chat=False):
    model_mount = (bind(root / 'fixture.gguf', '/models/nemochonk-nano-95b-a7b/ggml-org-Q2_K/NemoChonk-Nano-95B-A7B-Preview-Q2_K.gguf')
                   if chat else bind(root / 'fixture.gguf', '/trial/fixture.gguf'))
    chat_env = ['LMX_MODELS=/models', f'LMX_NANO_VULKAN_BYTES={workload.budget}', 'LMX_NANO_VULKAN_DEVICE=0'] if chat else []
    invocation = ['/trial/candidate', 'serve'] if chat else diagnostic(workload, backend)
    return [*common(name, trial_id), '--user', f'{os.getuid()}:{os.getgid()}', '--group-add', str(gid),
            *(['--interactive'] if chat else []),
            *(['--device=/dev/dri/renderD128:/dev/dri/renderD128:rw'] if backend == 'vulkan' else []), '--memory', str(RAM),
            '--memory-swap', str(RAM), '--tmpfs', '/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777',
            '--env', 'HOME=/tmp', '--env', 'XDG_CACHE_HOME=/tmp', '--env', 'XDG_CONFIG_HOME=/tmp',
            '--env', 'TMPDIR=/tmp', '--env', 'VK_DRIVER_FILES=/trial/radeon.json',
            '--env', 'VK_ICD_FILENAMES=/trial/radeon.json', '--env', 'DRI_PRIME=pci-0000_03_00_0!',
            *bind(root / 'candidate', '/trial/candidate'), *model_mount,
            *bind(root / 'radeon.json', '/trial/radeon.json'), *bind(root / 'gate', '/gate'),
            *bind(libs, '/trial-libs'), *bind(loader, '/trial-loader'),
            *bind(Path('/usr/share/libdrm/amdgpu.ids'), '/usr/share/libdrm/amdgpu.ids'),
            '--entrypoint=/bin/sh', IMAGE, '-ec', GATED, 'gate', str(workload.time_limit), '/usr/bin/env',
            'LD_LIBRARY_PATH=/trial-libs', 'LMX_THREADS=2', *(['LMX_CPU=1'] if backend == 'cpu' else []), *chat_env,
            '/trial-loader', '--library-path', '/trial-libs', *invocation]


def helper_args(name, trial_id, maxfile):
    return [*common(name, trial_id, cgroupns='host'), '--user', '0:0', '--memory', str(128 << 20),
            '--memory-swap', str(128 << 20), *bind(maxfile, '/trial-dmem.max', readonly=False),
            '--entrypoint=/usr/bin/timeout', IMAGE, '--kill-after=1s', '8s',
            '/bin/sh', '-ec', SET_CAP, 'cap', REGION, str(VRAM)]


class LocalDocker:
    def __init__(self, root, trial_id):
        config = root / 'docker-config'
        config.mkdir(mode=0o700)
        self.argv = ['/usr/bin/docker', '--config', str(config), '--host', 'unix:///var/run/docker.sock']
        self.env = {'PATH': '/usr/bin:/bin', 'HOME': str(root), 'LANG': 'C'}
        self.trial_id = trial_id
        self.names = set()

    def run(self, *args, timeout=8):
        return command(*self.argv, *args, env=self.env, timeout=timeout)

    def preflight(self):
        require(self.run('info', '--format', '{{.CgroupDriver}}/{{.CgroupVersion}}').strip() == 'systemd/2',
                'Expected systemd cgroup v2 Docker daemon')
        require(self.run('image', 'inspect', '--format', '{{.Id}}', 'ubuntu:24.04').strip() == IMAGE,
                f'Unexpected local Ubuntu image; expected {IMAGE}')
        return self.container_gpu_state()

    def container_gpu_state(self, exclude=()):
        observed = {}
        ids = self.run('ps', '-q', '--no-trunc').split()
        for cid in ids:
            require(re.fullmatch(r'[0-9a-f]{64}', cid), 'Unverified Docker container ID')
            if cid in exclude:
                continue
            info = json.loads(self.run('inspect', '--type=container', cid))[0]
            name = info['Name']
            require(info['Id'] == cid and info['State']['Running'], f'Container identity unverified: {name}')
            config = info['HostConfig']
            capable = (config['Privileged'] or config.get('DeviceRequests')
                    or config.get('DeviceCgroupRules')
                    or any(d['PathOnHost'].startswith(('/dev/dri', '/dev/kfd'))
                                for d in config.get('Devices') or [])
                    or any(m.get('Source', '') == '/dev' or m.get('Source', '').startswith(('/dev/dri', '/dev/kfd'))
                                for m in info.get('Mounts', [])))
            if not capable:
                continue
            try:
                accounting = (CGROUP / f'docker-{cid}.scope' / 'dmem.current').read_text().splitlines()
                values = [line.split()[1:] for line in accounting if line.split()[:1] == [REGION]]
                require(len(values) == 1 and len(values[0]) == 1 and values[0][0].isascii()
                        and values[0][0].isdigit(), 'Radeon accounting entry missing or invalid')
                used = int(values[0][0])
            except (OSError, RuntimeError) as exc:
                raise RuntimeError(f'Radeon accounting unverified for {name}: {exc}') from exc
            require(used == 0, f'{name} has {used} bytes of Radeon VRAM charged by the kernel')
            # Capability alone is not activity. Recognize the observed Docker
            # Buildx topology, not arbitrary privileged workloads with zero VRAM.
            require(name.startswith('/buildx_buildkit_')
                    and info['Config']['Image'].startswith('moby/buildkit:'),
                    f'GPU workload unverified for {name}: unknown container type')
            lines = self.run('top', cid, '-eo', 'pid,ppid,comm').splitlines()
            rows = [row.split() for row in lines[1:]]
            require(lines and lines[0].split() == ['PID', 'PPID', 'COMMAND']
                    and rows and all(len(row) == 3 and row[0].isdigit() and row[1].isdigit() for row in rows),
                    f'Process inventory unverified for {name}')
            require(len(rows) == 2 and {r[2] for r in rows} == {'docker-init', 'buildkitd'},
                    f'Possible active build in {name}: {", ".join(r[2] for r in rows)}')
            init = next(r for r in rows if r[2] == 'docker-init')
            daemon = next(r for r in rows if r[2] == 'buildkitd')
            require(int(init[0]) == info['State']['Pid'] and daemon[1] == init[0],
                    f'Process ancestry unverified for {name}')
            observed[name] = used
        return observed

    def create(self, name, args):
        self.names.add(name)  # Track even if create times out before returning its ID.
        cid = self.run('create', *args).strip()
        require(re.fullmatch(r'[0-9a-f]{64}', cid), 'Invalid Docker container ID')
        return cid

    def inspect(self, cid, name):
        info = json.loads(self.run('inspect', '--type=container', cid))[0]
        require(info['Id'] == cid and info['Name'] == '/' + name
                and info['Config']['Labels'].get(LABEL) == self.trial_id, 'Container identity mismatch')
        return info

    def cleanup(self):
        # Query exact labels, then verify both ID and the preselected name before
        # removing anything. A failed query is not evidence of absence.
        def owned():
            ids = set(self.run('ps', '-aq', '--no-trunc', '--filter', f'label={LABEL}={self.trial_id}').split())
            for name in self.names:
                ids.update(self.run('ps', '-aq', '--no-trunc', '--filter', f'name=^/{name}$').split())
            for cid in ids:
                require(re.fullmatch(r'[0-9a-f]{64}', cid), 'Invalid cleanup container ID')
                info = json.loads(self.run('inspect', '--type=container', cid))[0]
                require(info['Name'].removeprefix('/') in self.names, 'Unexpected cleanup container name')
                require(info['Id'] == cid and info['Config']['Labels'].get(LABEL) == self.trial_id,
                        'Refusing to remove a container without the exact trial label')
            return ids
        failures = []
        for _ in range(2):
            try:
                ids = owned()
                if not ids:
                    return
                for cid in ids:
                    try:
                        self.run('rm', '-f', cid, timeout=15)
                    except Exception as exc:
                        failures.append(str(exc))
            except Exception as exc:
                failures.append(str(exc))
        require(not owned(), f'Trial container still present after cleanup: {failures}')


def verify_container(info, uid, ram, devices, cgroupns):
    config = info['HostConfig']
    require(info['Image'] == IMAGE and info['Config']['User'] == uid
            and config['Memory'] == ram and config['MemorySwap'] == ram
            and config['NetworkMode'] == 'none' and config['ReadonlyRootfs']
            and config['RestartPolicy']['Name'] == 'no' and not config['Privileged']
            and config['CgroupnsMode'] == cgroupns and not config.get('DeviceRequests')
            and not config.get('DeviceCgroupRules') and (config.get('Devices') or []) == devices,
            'Unexpected inspected container settings')


def verify_caps(cg, expect_vram):
    require((cg / 'memory.max').read_text().strip() == str(RAM), 'Missing 48 GiB RAM cap')
    require((cg / 'memory.swap.max').read_text().strip() == '0', 'Missing zero swap cap')
    maxfile = cg / 'dmem.max'
    caps = dict(line.split() for line in maxfile.read_text().splitlines())
    require(caps.get(REGION) == str(expect_vram), 'Unexpected Radeon VRAM cgroup limit')
    return maxfile


def check_running_caps(cg, child):
    try:
        verify_caps(cg, VRAM)
    except FileNotFoundError:
        if cg.exists():
            raise
        # systemd can retire the scope just before Docker's attach client
        # returns. Only a bounded, observed attach exit allows the caller
        # to move on to its normal Docker status and receipt verification.
        try:
            child.wait(timeout=1)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('Candidate cgroup disappeared before attach exited') from exc
        return False
    return True


def candidate_cgroup(docker, cid, name, gid, backend='vulkan'):
    info = docker.inspect(cid, name)
    devices = [{'PathOnHost': str(RENDER), 'PathInContainer': str(RENDER), 'CgroupPermissions': 'rw'}]
    verify_container(info, f'{os.getuid()}:{os.getgid()}', RAM,
                     devices if backend == 'vulkan' else [], 'private')
    pid = info['State']['Pid']
    require(info['State']['Running'] and isinstance(pid, int) and pid > 0, 'Candidate gate not running')
    cg = CGROUP / f'docker-{cid}.scope'
    require(cg.resolve(strict=True) == cg and (Path('/proc', str(pid), 'cgroup').read_text().strip()
            == '0::' + str(cg).removeprefix('/sys/fs/cgroup')), 'Wrong candidate cgroup ancestry')
    status = dict(line.split(':', 1) for line in Path('/proc', str(pid), 'status').read_text().splitlines())
    require(status['Uid'].split() == [str(os.getuid())] * 4
            and status['Gid'].split() == [str(os.getgid())] * 4
            and str(gid) in status['Groups'].split(), 'Wrong candidate gate process owner/render group')
    return cg


def validate_logits(path, workload=SYNTHETIC, backend='vulkan'):
    require(path.stat().st_size <= workload.output_limit, 'Candidate output exceeds bound')
    result = json.loads(path.read_text())
    require(result['n_vocab'] == workload.vocab and len(result['rows']) == len(workload.tokens),
            'Unexpected logits shape')
    if backend == 'vulkan':
        vk = result.get('vulkan', {})
        require(vk.get('backend') == 'nemochonk_vulkan_hybrid' and vk.get('gpu_work_completed') is True
                and vk.get('device_index') == 0 and vk.get('budget_bytes') == workload.budget
                and isinstance(vk.get('device'), str) and bool(vk['device'].strip())
                and all(type(vk.get(k)) is int and vk[k] > 0 for k in (
                    'gpu_matvec_calls', 'gpu_dispatches', 'allocated_vulkan_memory_bytes'))
                and vk['allocated_vulkan_memory_bytes'] <= workload.budget,
                'Missing Vulkan device work or invalid Vulkan allocation report')
        if workload is FULL_Q2K:
            require(any(p['placement'] == 'vulkan' and p['source_format'] == 'Q2_K'
                        and p.get('weight_encoding') == 'original_packed' and p['matvec_calls'] > 0
                        for p in vk['placements']), 'No packed Q2_K matrix multiplied on the GPU')
    else:
        require('vulkan' not in result, 'CPU baseline reported a Vulkan backend')
    for pos, (row, token) in enumerate(zip(result['rows'], workload.tokens)):
        require(row['position'] == pos and row['token_id'] == token and len(row['logits']) == workload.vocab
                and all(type(x) in (int, float) and math.isfinite(x) for x in row['logits']),
                f'Invalid logits at position {pos}')


def access_evidence(docker, lock):
    """Caller holds the existing flock; this is not a reservation after exit."""
    return {'status': 'clear_at_probe', 'lock_inode': lock.stat().st_ino,
            'inference_services': quiet(), 'desktop_verified': bool(desktop()),
            'render_gid': render_group(), 'headroom': headroom(39, 13),
            'gpu_capable_container_vram_bytes': docker.preflight()}


def run_trial(args, root):
    workload = WORKLOADS[args.workload]
    backend = args.backend
    chat = args.chat
    trial_id = uuid.uuid4().hex
    name = f'nemochonk-radeon-{trial_id}'
    helper = name + '-cap'
    (root / 'gate').mkdir(mode=0o700)
    result = {'status': 'failed', 'trial_id': trial_id, 'binary_sha256': args.binary_sha256,
              'fixture_sha256': args.fixture_sha256, 'image': IMAGE, 'pci': PCI, 'render': str(RENDER),
              'diagnostic': ['/trial/candidate', 'serve'] if chat else diagnostic(workload, backend),
              'directory': str(root), 'workload': args.workload, 'backend': backend, 'chat': chat}
    docker = LocalDocker(root, trial_id)
    before = None
    child = None
    driver = None
    driver_errors = []
    journal_since = time.time()
    try:
        before = (quiet(), desktop())
        gid = render_group()
        result['start_headroom'] = headroom(39, 13)
        builders = docker.preflight()
        result['gpu_capable_container_vram_bytes'] = builders
        libs, loader = stage_runtime(args, root, workload)
        require((quiet(), desktop()) == before and docker.container_gpu_state() == builders,
                'Host workload changed while staging')
        result['post_stage_headroom'] = headroom(39, 13)
        cid = docker.create(name, candidate_args(name, trial_id, root, libs, loader, gid, workload, backend, chat))
        result['candidate_container'] = cid
        output = root / ('candidate.frames' if chat else 'candidate.json')
        with output.open('xb', buffering=0) as out, (root / 'stderr.log').open('xb', buffering=0) as err:
            child = subprocess.Popen([*docker.argv, 'start', '-ai' if chat else '-a', cid], env=docker.env,
                                     stdin=subprocess.PIPE if chat else subprocess.DEVNULL,
                                     stdout=out, stderr=err, start_new_session=True)
            # Bound the local attach output as well as the daemon's rotated log.
            resource.prlimit(child.pid, resource.RLIMIT_FSIZE, (workload.output_limit, workload.output_limit))
            cg = CGROUP / f'docker-{cid}.scope'
            deadline = time.monotonic() + 10
            while not cg.is_dir():
                require(child.poll() is None and time.monotonic() < deadline, 'Candidate gate failed to start')
                time.sleep(0.2)
            cg = candidate_cgroup(docker, cid, name, gid, backend)
            maxfile = verify_caps(cg, 'max')
            cap_id = docker.create(helper, helper_args(helper, trial_id, maxfile))
            result['cap_container'] = cap_id
            cap_info = docker.inspect(cap_id, helper)
            verify_container(cap_info, '0:0', 128 << 20, [], 'host')
            mounts = cap_info['Mounts']
            require(len(mounts) == 1 and mounts[0]['Type'] == 'bind' and mounts[0]['RW']
                    and mounts[0]['Source'] == str(maxfile) and mounts[0]['Destination'] == '/trial-dmem.max',
                    'Cap helper writable bind is not the exact candidate dmem.max')
            docker.run('start', '-a', cap_id, timeout=10)
            cap_state = docker.inspect(cap_id, helper)['State']
            require(cap_state['ExitCode'] == 0 and not cap_state['Running'] and not cap_state['OOMKilled'],
                    'Cap helper failed')
            require(candidate_cgroup(docker, cid, name, gid, backend) == cg, 'Candidate cgroup changed')
            verify_caps(cg, VRAM)
            require((quiet(), desktop()) == before and render_group() == gid, 'Host identity changed before gate')
            require(docker.container_gpu_state(exclude=(cid, cap_id)) == builders,
                    'GPU-capable container inventory changed before gate')
            result['gate_headroom'] = headroom(39, 13)
            journal_since = check_journal(journal_since)
            (root / 'gate' / 'go').touch(exist_ok=False)
            result['gate_released'] = True
            if chat:
                from nano_live_chat import exercise

                def exercise_ipc():
                    try:
                        exercise(child, output, root / 'chat.json')
                    except Exception as exc:
                        driver_errors.append(f'{type(exc).__name__}: {exc}')
                    finally:
                        child.stdin.close()

                driver = threading.Thread(target=exercise_ipc, daemon=True)
                driver.start()
            deadline = time.monotonic() + workload.time_limit + 5
            last_checks = time.monotonic()
            minimum = result['gate_headroom'].copy()
            while True:
                require(not driver_errors, f'IPC validation failed: {driver_errors}')
                require(time.monotonic() < deadline, 'Candidate exceeded wall-clock limit')
                sample = headroom(8, 1.75)
                minimum = {key: min(minimum[key], sample[key]) for key in minimum}
                require(desktop() == before[1], 'Host boot or GNOME changed')
                require(os.fstat(out.fileno()).st_size <= workload.output_limit and os.fstat(err.fileno()).st_size <= MAX_OUTPUT,
                        'Candidate log exceeds bound')
                if child.poll() is not None:
                    break
                if time.monotonic() - last_checks >= 2:
                    require(quiet() == before[0], 'Inference service state changed')
                    require(docker.container_gpu_state(exclude=(cid, cap_id)) == builders,
                            'GPU-capable container inventory changed during trial')
                    if not check_running_caps(cg, child):
                        break
                    journal_since = check_journal(journal_since)
                    last_checks = time.monotonic()
                time.sleep(0.25)
            result['min_headroom'] = minimum
            if driver is not None:
                driver.join(timeout=2)
                require(not driver.is_alive() and not driver_errors, f'IPC driver did not finish cleanly: {driver_errors}')
            state = docker.inspect(cid, name)['State']
            result['container_exit'] = state['ExitCode']
            require(child.returncode == 0 and state['ExitCode'] == 0 and not state['Running']
                    and not state['OOMKilled'], 'Candidate exited unsuccessfully')
        logs = (root / 'stderr.log').read_text(errors='replace')
        require('LIVE_CAPS ram_bytes=51539607552 swap_bytes=0 vram_bytes=11811160064'
                in logs.splitlines(), 'Inside-cap attestation absent')
        for marker, key in [('WORKLOAD_WALL_NS', 'workload_wall_ns'), ('WORKLOAD_MEMORY_PEAK_BYTES', 'workload_memory_peak_bytes')]:
            matches = re.findall(rf'^{marker} ([0-9]+)$', logs, re.M)
            require(len(matches) == 1 and int(matches[0]) > 0, f'Missing/invalid {marker}')
            result[key] = int(matches[0])
        if not chat:
            validate_logits(root / 'candidate.json', workload, backend)
        result['status'] = 'passed'
    except Exception as exc:
        result['failure'] = str(exc)
    finally:
        # The gate is bounded even if the parent dies. Remove only this trial's
        # containers, and hold the shared lock through verified cleanup.
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        try:
            (root / 'gate' / 'go').unlink(missing_ok=True)
        except Exception as exc:
            result.update(status='failed', gate_cleanup_error=str(exc))
        try:
            if docker.names:
                docker.cleanup()
                result['containers_removed'] = True
                for key in ('candidate_container', 'cap_container'):
                    if key in result:
                        events = CGROUP / f'docker-{result[key]}.scope' / 'cgroup.events'
                        if events.exists():
                            require(dict(line.split() for line in events.read_text().splitlines())['populated'] == '0',
                                    'Trial cgroup remains populated after container cleanup')
            if workload is FULL_Q2K:
                (root / 'fixture.gguf').unlink(missing_ok=True)
        except Exception as exc:
            result.update(status='failed', cleanup_error=str(exc))
        try:
            if before is not None:
                require((quiet(), desktop()) == before, 'Services, boot or GNOME changed during trial')
                if result.get('gate_released'):
                    require(docker.container_gpu_state() == builders,
                            'GPU-capable container inventory changed by postflight')
                headroom(8, 1.75)
                check_journal(journal_since)
        except Exception as exc:
            result.update(status='failed', host_cleanup_error=str(exc))
        finally:
            if child is not None:
                if child.poll() is None:
                    child.kill()  # Only the attach client; container cleanup above is independent.
                try:
                    child.wait(timeout=5)
                except Exception as exc:
                    result.update(status='failed', attach_cleanup_error=str(exc))
        (root / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2), flush=True)
    return int(result['status'] != 'passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--binary-sha256')
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--fixture-sha256')
    parser.add_argument('--library-dir', type=Path)
    parser.add_argument('--loader', type=Path)
    parser.add_argument('--icd', type=Path)
    parser.add_argument('--workload', choices=WORKLOADS, default='synthetic')
    parser.add_argument('--backend', choices=('cpu', 'vulkan'), default='vulkan')
    parser.add_argument('--chat', action='store_true', help='Exercise full-Q2_K Vulkan through framed IPC')
    parser.add_argument('--check-access', action='store_true', help='Observe access without launching a trial')
    args = parser.parse_args()
    if not args.check_access:
        if args.chat and (args.backend, args.workload) != ('vulkan', 'full-q2k'):
            parser.error('--chat requires the full-q2k Vulkan workload')
        if args.backend == 'cpu' and args.workload != 'full-q2k':
            parser.error('--backend cpu is the matched full-q2k baseline only')
        for key in ('binary', 'binary_sha256', 'fixture', 'fixture_sha256', 'library_dir', 'loader', 'icd'):
            if getattr(args, key) is None:
                parser.error(f'--{key.replace("_", "-")} is required for a trial')
    os.umask(0o077)
    home = Path.home()
    try:
        require(os.getuid() == 1000 and os.geteuid() == os.getuid(), 'Run as existing AMD desktop user (UID 1000)')
        lock = home / '.local/share/caldera-m5-nano-sandbox/state/native-trial.lock'
        with trial_lock(lock):
            scratch = Path(os.environ.get('TMPDIR') or home / '.hermes/cache/scratch').resolve(strict=True)
            require(scratch.is_dir() and not scratch.is_relative_to(Path('/tmp')), 'Use TMPDIR outside /tmp or Hermes scratch')
            if args.check_access:
                with tempfile.TemporaryDirectory(prefix='nemochonk-access-', dir=scratch) as probe:
                    print(json.dumps(access_evidence(LocalDocker(Path(probe), 'access-check'), lock), indent=2))
                return 0
            root = Path(tempfile.mkdtemp(prefix='nemochonk-radeon-', dir=scratch))
            print(f'Trial evidence directory: {root}', flush=True)
            return run_trial(args, root)
    except Busy as exc:
        print(str(exc), file=sys.stderr)
        return 75
    except Exception as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 1


def interrupted(signum, _frame):
    raise RuntimeError(f'Trial interrupted by signal {signum}')


if __name__ == '__main__':
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    sys.exit(main())
