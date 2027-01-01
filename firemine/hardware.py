"""Hardware probes from sysfs and procfs. Every reading is optional: a missing file gives None.

`root` lets tests point the probes at a fake tree. AMD GPUs are found under
/sys/class/drm/card*/device (vendor 0x1002); the gfx target comes from the KFD topology node
whose drm_render_minor matches the card's render node.
"""
from __future__ import annotations

import os
import re

AMD_VENDOR = "0x1002"


def _read(path: str):
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            return stream.read().strip()
    except OSError:
        return None


def _read_int(path: str):
    text = _read(path)
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def _scaled(value, divisor: float, digits: int = 1):
    if value is None:
        return None
    return int(round(value / divisor)) if digits == 0 else round(value / divisor, digits)


def _join(root: str, *parts: str) -> str:
    return os.path.join(root, *parts)


def _card_dirs(root: str) -> list:
    drm = _join(root, "sys", "class", "drm")
    try:
        names = os.listdir(drm)
    except OSError:
        return []
    cards = [n for n in names if re.fullmatch(r"card\d+", n)]
    return sorted(cards, key=lambda n: int(n[4:]))


def _gfx_targets(root: str) -> dict:
    """drm render minor -> gfx name, from /sys/class/kfd/kfd/topology/nodes/*/properties."""
    nodes = _join(root, "sys", "class", "kfd", "kfd", "topology", "nodes")
    out = {}
    try:
        entries = os.listdir(nodes)
    except OSError:
        return out
    for entry in entries:
        props = dict(line.split(None, 1) for line in (_read(os.path.join(nodes, entry, "properties")) or "")
                     .splitlines() if len(line.split(None, 1)) == 2)
        version, minor = props.get("gfx_target_version"), props.get("drm_render_minor")
        if version and minor and version.isdigit() and int(version) > 0:
            value = int(version)
            out[minor.strip()] = "gfx%d%d%x" % (value // 10000, value // 100 % 100, value % 100)
    return out


def _render_minor(device: str):
    try:
        names = os.listdir(os.path.join(device, "drm"))
    except OSError:
        return None
    for name in names:
        if name.startswith("renderD") and name[7:].isdigit():
            return name[7:]
    return None


def _hwmon_dir(device: str):
    base = os.path.join(device, "hwmon")
    try:
        names = sorted(n for n in os.listdir(base) if n.startswith("hwmon"))
    except OSError:
        return None
    return os.path.join(base, names[0]) if names else None


def _dpm_current_mhz(path: str):
    for line in (_read(path) or "").splitlines():
        if line.rstrip().endswith("*"):
            match = re.search(r"(\d+)\s*Mhz", line, re.IGNORECASE)
            if match:
                return int(match.group(1))
    return None


def _display_connected(root: str, card: str):
    """Whether this GPU drives a display: a connector with a display connected that the desktop has not switched
    off. A display switched off here (sysfs `enabled` "disabled", as when the monitor is shown through another GPU's
    output while its cable stays plugged in here) keeps no frame buffers on this GPU."""
    drm = _join(root, "sys", "class", "drm")
    connectors = []
    try:
        names = os.listdir(drm)
    except OSError:
        return None
    for name in names:
        if name.startswith(card + "-"):
            path = os.path.join(drm, name)
            connectors.append((_read(os.path.join(path, "status")), _read(os.path.join(path, "enabled"))))
    if not connectors:
        return None
    return any(status == "connected" and enabled != "disabled" for status, enabled in connectors)


def _gpu(root: str, card: str, index: int, gfx_targets: dict) -> dict:
    device = _join(root, "sys", "class", "drm", card, "device")
    hwmon = _hwmon_dir(device)

    def sensor(name):
        return _read_int(os.path.join(hwmon, name)) if hwmon else None

    device_id = _read(os.path.join(device, "device"))
    power = sensor("power1_average")
    if power is None:
        power = sensor("power1_input")
    sclk = _scaled(sensor("freq1_input"), 1e6, 0)
    mclk = _scaled(sensor("freq2_input"), 1e6, 0)
    return {
        "index": index,
        "card": card,
        "name": _read(os.path.join(device, "product_name")) or "AMD GPU [1002:%s]" % (device_id or "?")[2:],
        "gfx": gfx_targets.get(_render_minor(device) or ""),
        "pci": os.path.basename(os.path.realpath(device)),
        "vram_total_mib": _scaled(_read_int(os.path.join(device, "mem_info_vram_total")), 1 << 20, 0),
        "vram_used_mib": _scaled(_read_int(os.path.join(device, "mem_info_vram_used")), 1 << 20, 0),
        "busy_pct": _read_int(os.path.join(device, "gpu_busy_percent")),
        "temp_c": _scaled(sensor("temp1_input"), 1000.0),
        "temp_junction_c": _scaled(sensor("temp2_input"), 1000.0),
        "power_w": _scaled(power, 1e6),
        "power_cap_w": _scaled(sensor("power1_cap"), 1e6),
        "sclk_mhz": sclk if sclk is not None else _dpm_current_mhz(os.path.join(device, "pp_dpm_sclk")),
        "mclk_mhz": mclk if mclk is not None else _dpm_current_mhz(os.path.join(device, "pp_dpm_mclk")),
        "display_connected": _display_connected(root, card),
    }


def gpus(root: str = "/") -> list:
    """AMD GPUs in compute-device order. ROCm numbers devices by KFD node, which follows the DRM
    render minor and not the card number: an integrated GPU can be card0 and device 1."""
    targets = _gfx_targets(root)

    def device(card):
        return _join(root, "sys", "class", "drm", card, "device")

    cards = [card for card in _card_dirs(root) if _read(os.path.join(device(card), "vendor")) == AMD_VENDOR]
    cards.sort(key=lambda card: int(_render_minor(device(card)) or 1 << 30))  # stable; no render node sorts last
    return [_gpu(root, card, index, targets) for index, card in enumerate(cards)]


def memory(root: str = "/") -> dict:
    values = {}
    for line in (_read(_join(root, "proc", "meminfo")) or "").splitlines():
        match = re.match(r"(\w+):\s+(\d+)\s*kB", line)
        if match:
            values[match.group(1)] = int(match.group(2))
    swap_total, swap_free = values.get("SwapTotal"), values.get("SwapFree")
    return {"ram_total_mib": _scaled(values.get("MemTotal"), 1024, 0),
            "ram_free_mib": _scaled(values.get("MemFree"), 1024, 0),  # decides a guard sample's drop (supervisor.DROP_BELOW_FREE_MIB) and is in the start's memory lines; the guard stops on MemAvailable
            "ram_available_mib": _scaled(values.get("MemAvailable"), 1024, 0),
            "ram_cached_mib": _scaled(values.get("Cached"), 1024, 0),  # the file cache: the OS gives it back on demand
            "ram_anon_mib": _scaled(values.get("AnonPages"), 1024, 0),  # anonymous memory (an engine's experts, its tables): only swap takes it back
            "swap_total_mib": _scaled(swap_total, 1024, 0),
            "swap_used_mib": None if swap_total is None or swap_free is None else _scaled(swap_total - swap_free, 1024, 0)}


def _family(pid, root: str):
    """`pid` and the processes it started (children, their children, ...) as a set of process ids read from `root`/proc, with each one's
    `status` text; None when `pid` is not running or /proc cannot be listed. An engine is a server process with the model in a child."""
    proc = _join(root, "proc")
    parents, status_of = {}, {}
    try:
        names = os.listdir(proc)
    except OSError:
        return None
    for name in names:
        if not name.isdigit():
            continue
        status = _read(os.path.join(proc, name, "status")) or ""
        parent = re.search(r"^PPid:\s+(\d+)", status, re.MULTILINE)
        if parent:
            parents[int(name)] = int(parent.group(1))
            status_of[int(name)] = status
    if pid not in parents:
        return None
    family, grew = {pid}, True
    while grew:
        more = {child for child, parent in parents.items() if parent in family} - family
        family |= more
        grew = bool(more)
    return {member: status_of[member] for member in family}


def process_ram_mib(pid, root: str = "/", file_backed: bool = True):
    """Resident memory of process `pid` and of the processes it started, in MiB; None when `pid` is not running.
    An engine is a server process with the model in a child, and page-locked memory counts as resident. Without
    `file_backed`, only the memory by which MemAvailable is lower while they run: the anonymous and shared memory (RssAnon +
    RssShmem; mapped file pages are the page cache's), and the pages the graphics driver holds for them (`_gtt_kib`), which
    no process's resident memory has."""
    family = _family(pid, root)
    if family is None:
        return None
    fields = ("VmRSS",) if file_backed else ("RssAnon", "RssShmem")
    held = sum(sum(int(found.group(1)) for found in (re.search(r"^%s:\s+(\d+)\s*kB" % field, status, re.MULTILINE) for field in fields) if found)
               for status in family.values())
    return _scaled(held if file_backed else held + _gtt_kib(family, root), 1024, 0)


_FDINFO_PDEV = re.compile(r"(?m)^drm-pdev:\s*(\S+)")
_FDINFO_CLIENT = re.compile(r"(?m)^drm-client-id:\s*(\d+)")
_FDINFO_VRAM = re.compile(r"(?m)^drm-memory-vram:\s*(\d+)\s*KiB")
_FDINFO_PURGEABLE = re.compile(r"(?m)^drm-purgeable-vram:\s*(\d+)[ \t]*(KiB|MiB)?")  # the kernel writes this one in the largest unit that leaves a whole number, and the lines of amdgpu below and above in KiB
_FDINFO_GTT = re.compile(r"(?m)^drm-memory-gtt:\s*(\d+)\s*KiB")
_FDINFO_REQUESTED = re.compile(r"(?m)^amd-requested-vram:\s*(\d+)\s*KiB")
_FDINFO_EVICTED = re.compile(r"(?m)^amd-evicted-vram:\s*(\d+)\s*KiB")
# How much of the VRAM that an engine asked for may be in the PC's memory: an engine with room has nothing there (0 KiB of the 20.01 GiB of Muse at 1,048,576 tokens on llama-vulkan, 2026-12-22). A Vulkan buffer that finds
# no room is made there whole, up to 1 GiB, with no error, and the engine's log has a line (the pattern `pinned-memory` of overgear) for its host buffers alone: Muse at 524,288 tokens and -ub 2048 filled the card and wrote none.
ELSEWHERE_BYTES = 64 << 20


def _drm_descriptors(pid, root: str):
    """What the graphics driver says (`/proc/<pid>/fdinfo/<fd>`) of each descriptor that process `pid` has open on a GPU."""
    descriptors = os.path.join(root, "proc", str(pid), "fd")
    try:
        numbers = os.listdir(descriptors)
    except OSError:
        return
    for number in numbers:
        try:
            if not os.readlink(os.path.join(descriptors, number)).startswith("/dev/dri/"):
                continue
        except OSError:
            continue
        yield _read(os.path.join(root, "proc", str(pid), "fdinfo", number)) or ""


def _gtt_kib(family, root: str) -> int:
    """The system memory (GTT, in KiB) that the graphics driver holds for the processes of `family`: the host buffers of a Vulkan engine (1.2 GB of
    llama-vulkan's start of Muse Glimmer 1.5), each client once. A ROCm program's pinned memory is its own anonymous memory, so a process that the amdkfd driver knows adds none."""
    held = {}
    for member in family:
        if os.path.isdir(os.path.join(root, "sys", "class", "kfd", "kfd", "proc", str(member))):
            continue
        for text in _drm_descriptors(member, root):
            device, client, gtt = _FDINFO_PDEV.search(text), _FDINFO_CLIENT.search(text), _FDINFO_GTT.search(text)
            if device and client and gtt:
                held[device.group(1), client.group(1)] = int(gtt.group(1))
    return sum(held.values())


def _kfd_gpu_id(root: str, pci: str):
    """The id the amdkfd driver gives the GPU at PCI address `pci` ("0000:03:00.0"): the topology node whose `domain` and `location_id` (the bus, the device
    and the function in one number) are that address's. None when no node is."""
    match = re.fullmatch(r"([0-9a-f]{4}):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])", pci or "")
    if not match:
        return None
    domain, location = int(match.group(1), 16), int(match.group(2), 16) << 8 | int(match.group(3), 16) << 3 | int(match.group(4))
    nodes = _join(root, "sys", "class", "kfd", "kfd", "topology", "nodes")
    try:
        entries = os.listdir(nodes)
    except OSError:
        return None
    for entry in entries:
        props = dict(line.split(None, 1) for line in (_read(os.path.join(nodes, entry, "properties")) or "").splitlines() if len(line.split(None, 1)) == 2)
        gpu_id = _read_int(os.path.join(nodes, entry, "gpu_id"))
        try:
            if gpu_id and int(props.get("domain", -1)) == domain and int(props.get("location_id", -1)) == location:
                return gpu_id
        except ValueError:
            continue
    return None


def _drm_clients(family, pci: str, root: str) -> list:
    """What the graphics driver says of each client that the processes of `family` have on the GPU at PCI address `pci`, once however many descriptors it has."""
    clients = {}
    for member in family:
        for text in _drm_descriptors(member, root):
            device, client = _FDINFO_PDEV.search(text), _FDINFO_CLIENT.search(text)
            if device and client and device.group(1) == pci:
                clients.setdefault(client.group(1), text)
    return list(clients.values())


def _kfd_vram(family, pci: str, root: str):
    """The VRAM (bytes) of the GPU at PCI address `pci` that the amdkfd driver counts for the processes of `family`; None when it does not know the GPU."""
    gpu_id = _kfd_gpu_id(root, pci)
    if gpu_id is None:
        return None
    return sum(_read_int(os.path.join(root, "sys", "class", "kfd", "kfd", "proc", str(member), "vram_%d" % gpu_id)) or 0 for member in family)


def process_vram_mib(pid, pci: str, root: str = "/"):
    """The VRAM of the GPU at PCI address `pci` that process `pid` and the processes it started hold, in MiB; None when `pid` is not running or when nothing says
    what it holds. Two kernel records are read, and the larger of the two counts, because a program that uses both is counted by each:
    - the amdkfd driver's, `/sys/class/kfd/kfd/proc/<pid>/vram_<gpu id>` (bytes), which sees what a ROCm program (a HIP engine) allocates;
    - the DRM file descriptors' `/proc/<pid>/fdinfo/<fd>` `drm-memory-vram` (KiB) of the processes' descriptors on that GPU, each client once, which sees what a
      Vulkan or OpenGL program allocates."""
    family = _family(pid, root)
    if family is None:
        return None
    kfd, drm = _kfd_vram(family, pci, root), [int(held.group(1)) * 1024 for held in map(_FDINFO_VRAM.search, _drm_clients(family, pci, root)) if held]
    if kfd is None and not drm:
        return None  # neither record names this GPU: what the engine holds of it is not known
    return _scaled(max(kfd or 0, sum(drm)), 1 << 20, 0)


def process_card_memory(pid, pci: str, root: str = "/"):
    """Where the VRAM is that process `pid` and the processes it started asked of the GPU at PCI address `pci`, in bytes: `{"requested", "vram", "gtt", "evicted", "short"}`, the sums over their clients there of amdgpu's
    `amd-requested-vram`, `drm-memory-vram`, `drm-memory-gtt` and `amd-evicted-vram` (`/proc/<pid>/fdinfo/<fd>`), and what was asked for and is not on the card (`short`: `requested` less `vram`), which the card reads
    over the bus at every use. `evicted` is no measure of it: a Vulkan program's buffers may be in the PC's memory too, and those that are there do not count as evicted (0 KiB of the 193 MiB that a browser had there
    on the PC's other GPU, 2026-12-22). `gtt` has the engine's own host buffers as well.
    None when `pid` is not running, when no client says it (another driver, an older kernel), and when the amdkfd driver counts more VRAM for the processes than those clients asked for: the memory of such a ROCm engine is not
    in these records."""
    family = _family(pid, root)
    if family is None:
        return None
    total = {"requested": 0, "vram": 0, "gtt": 0, "evicted": 0}
    said = False
    for text in _drm_clients(family, pci, root):
        found = {"requested": _FDINFO_REQUESTED.search(text), "vram": _FDINFO_VRAM.search(text), "gtt": _FDINFO_GTT.search(text), "evicted": _FDINFO_EVICTED.search(text)}
        if found["requested"] and found["vram"]:
            said = True
            for name, value in found.items():
                total[name] += int(value.group(1)) * 1024 if value else 0
    if not said or (_kfd_vram(family, pci, root) or 0) > total["requested"] + ELSEWHERE_BYTES:
        return None
    return {**total, "short": max(0, total["requested"] - total["vram"])}


def card_holders(pci: str, root: str = "/", left_out=()) -> list:
    """The programs that hold VRAM of the GPU at PCI address `pci`, the one that holds the most first: `[{"name", "vram_mib"}, ...]`, the processes of one name (`/proc/<pid>/comm`) together, without the processes `left_out` and
    those that they started. A client that several processes share counts once, and what the amdkfd driver counts for a process takes the place of its clients' figure where it is more. The memory that a program lets the driver drop
    (`drm-purgeable-vram`) is left out: the kernel counts it on after it was dropped (with an engine on the card a desktop's clients said 2,745 MiB of `drm-memory-vram` where all but the engine's was 347; without it 363,
    2026-12-29). A process of another user cannot be read. So the programs may hold less in all than the card has in use."""
    known = {member for pid in left_out if pid for member in _family(pid, root) or ()}
    try:
        running = sorted(int(name) for name in os.listdir(_join(root, "proc")) if name.isdigit())
    except OSError:
        return []
    clients, held = set(), {}
    for pid in running:
        if pid in known:
            continue
        drm = 0
        for text in _drm_descriptors(pid, root):
            device, client, vram = _FDINFO_PDEV.search(text), _FDINFO_CLIENT.search(text), _FDINFO_VRAM.search(text)
            if device and client and vram and device.group(1) == pci and client.group(1) not in clients:
                clients.add(client.group(1))
                dropped = _FDINFO_PURGEABLE.search(text)
                purgeable = int(dropped.group(1)) * {None: 1, "KiB": 1 << 10, "MiB": 1 << 20}[dropped.group(2)] if dropped else 0
                drm += max(0, int(vram.group(1)) * 1024 - purgeable)
        compute = os.path.isdir(_join(root, "sys", "class", "kfd", "kfd", "proc", str(pid)))
        size = max(drm, _kfd_vram([pid], pci, root) or 0 if compute else 0)
        if size:
            name = _read(_join(root, "proc", str(pid), "comm")) or "?"
            held[name] = held.get(name, 0) + size
    return [{"name": name, "vram_mib": size >> 20} for name, size in sorted(held.items(), key=lambda item: -item[1]) if size >> 20]


def with_holders(reading: dict, gpu: int, root: str = "/", left_out=()) -> dict:
    """`reading` (the `probe` document) with `holders` in the GPU `gpu`: the programs that hold its memory (`card_holders`), which a row of the matrix that has too little of it names. For a decision and not for each
    reading: it looks at the descriptors of every process (13 ms for 634 processes on the reference machine)."""
    chosen = select_gpu(reading, gpu)
    if chosen is None:
        return reading
    return {**reading, "gpus": [{**each, "holders": card_holders(each.get("pci"), root, left_out)} if each is chosen else each for each in reading["gpus"]]}


# A program that holds more of the card than this is an engine or a game, and what it holds is left where it is; the most that one of the desktop's programs held was 817 MiB (reference machine, 2026-12-29)
MOVABLE_MAX_MIB = 2048


def with_movable(reading: dict, gpu: int, root: str = "/", left_out=()) -> dict:
    """`reading` (with `with_holders`) with `movable_mib` in the GPU `gpu`: how much of the VRAM in use the kernel may be asked to move to the PC's memory before an engine starts (`cardroom.Room`). It is all that the `holders`
    have, for only the kernel knows which of it is in use: what the matrix makes of it is a promise that the start checks. 0 when one of them holds more than MOVABLE_MAX_MIB, and when a ROCm program that is none of `left_out`
    has memory there: to move that, the kernel stops the program's work."""
    chosen = select_gpu(reading, gpu)
    if chosen is None:
        return reading
    known = {member for pid in left_out if pid for member in _family(pid, root) or ()}
    try:
        compute = [name for name in os.listdir(_join(root, "sys", "class", "kfd", "kfd", "proc")) if name.isdigit() and int(name) not in known]
    except OSError:
        compute = []
    held = [each["vram_mib"] for each in chosen["holders"]]
    movable = 0 if max(held, default=0) > MOVABLE_MAX_MIB or _kfd_vram(compute, chosen.get("pci"), root) else sum(held)
    return {**reading, "gpus": [{**each, "movable_mib": movable} if each is chosen else each for each in reading["gpus"]]}


def with_engine_ram(reading: dict, pid, root: str = "/") -> dict:
    """`reading` (the `probe` document) as the machine will be once the engine of process `pid` has stopped: the RAM that the engine holds (its processes'
    anonymous memory, the experts and the KV cache, and a Vulkan engine's host buffers: `process_ram_mib`) is added back to MemAvailable, and the VRAM that it holds is taken
    off each GPU's `vram_used_mib`, which is then what the other clients of the card (the desktop, a program of the user's) hold. A GPU whose engine
    VRAM cannot be read gets None, which the matrix takes for a card it cannot read. `reading` itself when there is no engine. The launcher's matrix
    decides on this reading (`httpd.App.decision_hardware`) so that a model's decision does not change because that model is running; overgear plans on
    it for the GPU hand-over, which stops that engine. (The name is the RAM's: the VRAM was added when the matrix began to reserve what the card holds.)"""
    if not pid:
        return reading
    out = reading
    if reading.get("ram_available_mib") is not None:
        held = process_ram_mib(pid, file_backed=False)
        if held:
            out = {**out, "ram_available_mib": reading["ram_available_mib"] + held}
    gpus = reading.get("gpus")
    if gpus and any(gpu.get("vram_used_mib") is not None for gpu in gpus):
        freed = []
        for gpu in gpus:
            used = gpu.get("vram_used_mib")
            if used is None:
                freed.append(gpu)
                continue
            held = process_vram_mib(pid, gpu.get("pci"), root)
            freed.append({**gpu, "vram_used_mib": None if held is None else max(0, used - held)})
        out = {**out, "gpus": freed}
    return out


def cpu(root: str = "/") -> dict:
    text = _read(_join(root, "proc", "cpuinfo"))
    if text is None:
        return {"model": None, "threads": os.cpu_count() if root == "/" else None}
    models = re.findall(r"^model name\s*:\s*(.+)$", text, re.MULTILINE)
    threads = len(re.findall(r"^processor\s*:", text, re.MULTILINE))
    return {"model": models[0].strip() if models else None, "threads": threads or None}


def rocm_version(root: str = "/", rocm_path: str = "/opt/rocm"):
    return _read(os.path.join(root, rocm_path.lstrip("/"), ".info", "version"))


# The places of Mesa's Vulkan driver for a Radeon card: Fedora's, Arch's and Debian's
RADV = ("usr/lib64/libvulkan_radeon.so", "usr/lib/libvulkan_radeon.so", "usr/lib/x86_64-linux-gnu/libvulkan_radeon.so")


def mesa_version(root: str = "/"):
    """The version of Mesa's Vulkan driver (`26.2.4-arch3.1`), which the driver has in its own text whatever the distribution; None when it is not there."""
    for path in RADV:
        try:
            with open(_join(root, path), "rb") as stream:
                found = re.search(rb"Mesa (\d+\.\d+[\w.-]*)", stream.read())
        except OSError:
            continue
        if found:
            return found.group(1).decode("ascii")
    return None


def distribution(root: str = "/"):
    """The distribution by the name it shows to people (`Ubuntu 26.04 LTS`)."""
    said = dict(re.findall(r"""^(NAME|PRETTY_NAME)=["']?(.*?)["']?$""", _read(_join(root, "etc", "os-release")) or "", re.MULTILINE))
    return said.get("PRETTY_NAME") or said.get("NAME")


def product_name(gpu: dict, root: str = "/"):
    """The name that the card of the reading `gpu` is sold under, from libdrm's list, which every Mesa brings: a line has the PCI device, its revision and the name (`744C, C8, AMD Radeon
    RX 7900 XTX`). The cards made of one chip share the device and differ in the revision. None for a card that the list does not have. `name` stays the card's in the hardware key: another name there would lose every measurement."""
    device = _join(root, "sys", "class", "drm", gpu["card"], "device")
    wanted = [(_read(os.path.join(device, name)) or "").removeprefix("0x").upper() for name in ("device", "revision")]
    for line in (_read(_join(root, "usr", "share", "libdrm", "amdgpu.ids")) or "").splitlines():
        row = [cell.strip() for cell in line.split(",", 2)]
        if [cell.upper() for cell in row[:2]] == wanted and len(row) == 3:
            return row[2]
    return None


def probe(root: str = "/", rocm_path: str = "/opt/rocm") -> dict:
    """The /api/hardware document."""
    return {"gpus": gpus(root), **memory(root), "cpu": cpu(root),
            "rocm_version": rocm_version(root, rocm_path)}


def select_gpu(hardware: dict, index: int):
    """The configured GPU's reading (index among AMD GPUs), or None."""
    found = [g for g in hardware.get("gpus") or [] if g.get("index") == index]
    return found[0] if found else None


def hardware_key(hardware: dict, index: int) -> str:
    """Identifies the machine for measured results: GPU name, gfx, VRAM and RAM size."""
    gpu = select_gpu(hardware, index) or {}
    ram = hardware.get("ram_total_mib")
    return "%s|%s|%s MiB|%s GiB" % (gpu.get("name"), gpu.get("gfx"), gpu.get("vram_total_mib"),
                                     None if ram is None else int(round(ram / 1024)))
