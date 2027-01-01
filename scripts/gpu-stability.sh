#!/usr/bin/env bash
# gpu-stability.sh: driver settings against the RX 7900 XTX (Navi 31, PCI 1002:744c) failures seen under AI load
# (2026-11-07..10: an SDMA/MES/SMU hang with a failed reset, a "device lost from bus"); the evidence and the
# measurements are in docs/amd-rdna3.md. Those levers only stop power-state changes and replace a firmware build AMD
# withdrew. The levers clock= and cpu= are the exception: they lower the top clocks, against the sudden power-offs of
# 2026-12-19/20, which came when card and processor went from idle to full load together.
#
# Run with sudo (fish or any shell):
#   sudo scripts/gpu-stability.sh status            what is set now
#   sudo scripts/gpu-stability.sh firmware          install linux-firmware-amdgpu 1:20261019-1 if the installed GC 11.0.0
#                                                   firmware is the build upstream reverted on 2026-09-18 (reboot after)
#   sudo scripts/gpu-stability.sh try LEVER...      apply levers now, until reboot (to measure them)
#   sudo scripts/gpu-stability.sh undo LEVER...     revert what `try` did
#   sudo scripts/gpu-stability.sh install LEVER...  apply now and at every boot (a systemd unit runs `apply`)
#   sudo scripts/gpu-stability.sh uninstall         remove the unit and its settings (levers stay until reboot)
# Levers, for every 1002:744c card:
#   gfxoff   keep the graphics engine powered between jobs (debugfs amdgpu_gfxoff = 0 for this card only; the
#            iGPU keeps its gfxoff). Idle draw rises; no clock, voltage or limit changes.
#   runpm    no runtime suspend (BACO) between jobs: power/control = on. Idle draw rises.
#   profile  one fixed workload profile, COMPUTE (what a ROCm job gets today), and performance level "manual" with
#            no clock limits set (the full DPM range stays): the driver then sends the SMU no SetWorkloadMask per job
#            (the message the SMU never answered on 2026-11-10). It needs runpm: on resume from BACO the driver
#            reprograms the profile only in "auto". Note: Vulkan jobs run under 3D_FULL_SCREEN today; with this
#            lever they run under COMPUTE too.
#   clock=MHZ  the card's highest shader clock (500-3500); the driver lowers the voltage with it. The way to draw less
#            than the power cap's floor: the driver refuses a cap under 305 W on this card. It needs OverDrive, off by
#            default: `install` adds the kernel parameter to /etc/default/limine (a copy is kept beside it) and the
#            lever works from the next boot.
#   cpu=MHZ  the processor's highest clock (2000-6000), on every core; it works at once.
set -euo pipefail

PCI_IDS="0x1002:0x744c"
CONF=/etc/firemine/gpu-stability.conf
UNIT=/etc/systemd/system/firemine-gpu-stability.service
BIN=/usr/local/sbin/firemine-gpu-stability
RUN=/run/firemine-gpu-stability
LIMINE=${LIMINE:-/etc/default/limine}
OVERDRIVE=0x4000  # PP_OVERDRIVE_MASK of amdgpu.ppfeaturemask
# gc_11_0_0_mes_2.bin of linux-firmware 20260916 (reverted upstream 2026-09-18, drm/amd work item 5711) and of
# 20261019 (the build upstream went back to), sha256 of the uncompressed file.
MES2_REVERTED=6e1926d197d9e5f1
FW_PKG_URL="https://mirror.cachyos.org/repo/x86_64/cachyos/linux-firmware-amdgpu-1:20261019-1-any.pkg.tar.zst"

die() { echo "gpu-stability: $*" >&2; exit 1; }

cards() {  # PCI addresses of the matching cards
    local d
    for d in /sys/bus/pci/devices/*; do
        [[ "$(cat "$d/vendor" 2>/dev/null):$(cat "$d/device" 2>/dev/null)" == "$PCI_IDS" ]] && basename "$d"
    done
}

debugfs_dir() {  # the card's /sys/kernel/debug/dri/N (the one with amdgpu_gfxoff)
    local n
    for n in /sys/kernel/debug/dri/*/name; do
        grep -q "dev=$1" "$n" 2>/dev/null && [[ -e "$(dirname "$n")/amdgpu_gfxoff" ]] && { dirname "$n"; return 0; }
    done
    return 1
}

# amdgpu_gfxoff takes and returns binary u32 values (4-byte multiples; text "0\n" is EINVAL). A write of 0 adds a
# "keep GFX powered" request to the driver's count, 1 removes one; the read is the driver's gfx_off_state (1 = gfxoff
# allowed). The count survives runtime suspend.
gfxoff_write() { [[ -n ${DRY_RUN:-} ]] && { echo "would write u32 $2 to $1/amdgpu_gfxoff"; return 0; }
                 printf "\\x0$2\\x00\\x00\\x00" > "$1/amdgpu_gfxoff"; }
put() { [[ -n ${DRY_RUN:-} ]] && { echo "would write $1 to $2"; return 0; }; echo "$1" > "$2"; }
gfxoff_read() { [[ -n ${DRY_RUN:-} && ! -r "$1/amdgpu_gfxoff" ]] && { echo "?"; return 0; }
                dd if="$1/amdgpu_gfxoff" bs=4 count=1 status=none | od -An -tu4 | tr -d ' '; }
gfxoff_dir() {  # debugfs_dir, or a placeholder in a dry run without root
    debugfs_dir "$1" || { [[ -n ${DRY_RUN:-} ]] && echo "/sys/kernel/debug/dri/<$1>"; } \
        || die "no debugfs dir for $1 (is debugfs mounted?)"
}

wait_for() {  # amdgpu creates the sysfs files when it binds; the boot unit may come first
    local i
    for i in $(seq 1 60); do [[ -e "$1" ]] && return 0; sleep 0.5; done
    die "$1 did not appear"
}

# DRY_RUN=1 prints the writes instead of making them and needs no root (to check what a command would do).
need_root() { [[ $EUID -eq 0 || -n ${DRY_RUN:-} ]] || die "run it with sudo"; }

lever() {  # lever NAME on|off PCI
    local name="$1" what="$2" pci="$3" d="/sys/bus/pci/devices/$3" dbg p
    case "$name:$what" in
    # The driver counts "keep powered" requests; ours is marked in /run (cleared at boot, like the count), so a
    # second `try` or the boot unit after a `try` does not add another and `undo` removes exactly ours.
    gfxoff:on)
        dbg=$(gfxoff_dir "$pci")
        [[ -e "$RUN/gfxoff-$pci" ]] && { echo "$pci: gfxoff already kept off by this script"; return 0; }
        gfxoff_write "$dbg" 0
        [[ -n ${DRY_RUN:-} ]] || { mkdir -p "$RUN"; touch "$RUN/gfxoff-$pci"; } ;;
    gfxoff:off)
        dbg=$(gfxoff_dir "$pci")
        [[ -e "$RUN/gfxoff-$pci" || -n ${DRY_RUN:-} ]] || { echo "$pci: no gfxoff request of this script"; return 0; }
        gfxoff_write "$dbg" 1
        rm -f "$RUN/gfxoff-$pci" ;;
    runpm:on)  put on "$d/power/control" ;;
    runpm:off) put auto "$d/power/control" ;;
    profile:on)
        [[ -n ${DRY_RUN:-} || "$(cat "$d/power/control")" == on ]] || die "profile needs runpm (try/install runpm too)"
        wait_for "$d/pp_power_profile_mode"
        put auto "$d/power_dpm_force_performance_level"
        put 5 "$d/pp_power_profile_mode"            # 5 = COMPUTE (PP_SMC_POWER_PROFILE_COMPUTE)
        put manual "$d/power_dpm_force_performance_level" ;;
    profile:off)
        put auto "$d/power_dpm_force_performance_level"
        put 0 "$d/pp_power_profile_mode" ;;        # 0 = BOOTUP_DEFAULT, the driver's start value
    clock=*:on)
        overdrive_on || { echo "$pci: $name waits for OverDrive (sudo $0 install ... adds it; then reboot)"; return 0; }
        wait_for "$d/pp_od_clk_voltage"
        put "s 1 ${name#*=}" "$d/pp_od_clk_voltage"
        put c "$d/pp_od_clk_voltage" ;;
    clock=*:off)
        overdrive_on || return 0
        put r "$d/pp_od_clk_voltage"
        put c "$d/pp_od_clk_voltage" ;;
    cpu=*:on)  for p in /sys/devices/system/cpu/cpufreq/policy*; do put "${name#*=}000" "$p/scaling_max_freq"; done ;;
    cpu=*:off) for p in /sys/devices/system/cpu/cpufreq/policy*; do put "$(cat "$p/cpuinfo_max_freq")" "$p/scaling_max_freq"; done ;;
    *) die "unknown lever '$name' ($NAMES)" ;;
    esac
    echo "$pci: $name $what"
}

overdrive_on() { (( $(cat /sys/module/amdgpu/parameters/ppfeaturemask) & OVERDRIVE )); }

overdrive_boot() {  # the kernel parameter that gives the card pp_od_clk_voltage, from the next boot
    local mask
    overdrive_on && return 0
    [[ -f $LIMINE ]] || die "no $LIMINE: add amdgpu.ppfeaturemask with bit 0x4000 to the kernel command line by hand"
    if grep -q 'amdgpu\.ppfeaturemask' "$LIMINE"; then
        echo "OverDrive: the parameter is already in $LIMINE; reboot to load it"; return 0
    fi
    mask=$(printf '0x%x' $(( $(cat /sys/module/amdgpu/parameters/ppfeaturemask) | OVERDRIVE )))
    if [[ -n ${DRY_RUN:-} ]]; then echo "would add amdgpu.ppfeaturemask=$mask to $LIMINE and run limine-update"; return 0; fi
    cp -n "$LIMINE" "$LIMINE.before-overdrive"
    echo "KERNEL_CMDLINE[default]+=\" amdgpu.ppfeaturemask=$mask\"" >> "$LIMINE"
    limine-update
    echo "OverDrive: amdgpu.ppfeaturemask=$mask added to $LIMINE (the old file: $LIMINE.before-overdrive); reboot to load it"
}

NAMES="gfxoff, runpm, profile, clock=MHZ, cpu=MHZ"
check_levers() {
    local l v
    [[ $# -gt 0 ]] || die "which levers? ($NAMES)"
    for l in "$@"; do
        v="${l#*=}"
        case "$l" in
        runpm|gfxoff|profile) ;;
        clock=*) [[ $v =~ ^[0-9]{3,4}$ ]] && (( v >= 500 && v <= 3500 )) || die "clock=MHZ takes 500 to 3500, not '$v'" ;;
        cpu=*) [[ $v =~ ^[0-9]{4}$ ]] && (( v >= 2000 && v <= 6000 )) || die "cpu=MHZ takes 2000 to 6000, not '$v'" ;;
        *) die "unknown lever '$l' ($NAMES)" ;;
        esac
    done
}

apply_all() {  # apply LEVER... on|off to every card; runpm before profile when switching on, after it when off
    local w="$1"; shift
    local pci l seq=()
    check_levers "$@"
    for l in runpm gfxoff profile; do [[ " $* " == *" $l "* ]] && seq+=("$l"); done
    for l in "$@"; do [[ $l == *=* ]] && seq+=("$l"); done
    [[ "$w" == off ]] && seq=($(printf '%s\n' "${seq[@]}" | tac))
    [[ -n "$(cards)" ]] || die "no $PCI_IDS card found"
    for pci in $(cards); do
        wait_for "/sys/bus/pci/devices/$pci/power/control"
        for l in "${seq[@]}"; do lever "$l" "$w" "$pci"; done
    done
}

status() {
    local pci d dbg sum
    echo "kernel $(uname -r); $(pacman -Q linux-firmware-amdgpu 2>/dev/null)"
    sum=$(zstd -q -d -c /usr/lib/firmware/amdgpu/gc_11_0_0_mes_2.bin.zst 2>/dev/null | sha256sum | cut -c1-16)
    echo "gc_11_0_0_mes_2.bin sha256 $sum$([[ $sum == "$MES2_REVERTED" ]] && echo ' = the build upstream reverted on 2026-09-18')"
    echo "ppfeaturemask $(cat /sys/module/amdgpu/parameters/ppfeaturemask)"
    for pci in $(cards); do
        d=/sys/bus/pci/devices/$pci
        echo "$pci: runtime $(cat $d/power/runtime_status), power/control $(cat $d/power/control)," \
             "level $(cat $d/power_dpm_force_performance_level 2>/dev/null)," \
             "MES $(cat $d/fw_version/mes_fw_version 2>/dev/null) KIQ $(cat $d/fw_version/mes_kiq_fw_version 2>/dev/null)" \
             "SMC $(cat $d/fw_version/smc_fw_version 2>/dev/null)"
        echo "  cap $(( $(cat $d/hwmon/hwmon*/power1_cap) / 1000000 )) W (the driver takes $(( $(cat $d/hwmon/hwmon*/power1_cap_min) / 1000000 ))" \
             "to $(( $(cat $d/hwmon/hwmon*/power1_cap_max) / 1000000 )) W); shader clock limits:" \
             "$(overdrive_on && sed -n '/OD_SCLK/,/OD_MCLK/p' "$d/pp_od_clk_voltage" 2>/dev/null | grep -v OD_ | tr -s ' \n' ' ' || echo 'OverDrive off')"
        if dbg=$(debugfs_dir "$pci"); then
            echo "  gfxoff allowed: $(gfxoff_read "$dbg") (0 = graphics kept powered)"
        fi
    done
    echo "processor: highest clock $(( $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq) / 1000 )) MHz"
    [[ -f $CONF ]] && echo "installed: $(cat $CONF)" || echo "installed: nothing"
}

cmd="${1:-status}"; shift || true
[[ -n ${DRY_RUN:-} && " status try undo apply overdrive " != *" $cmd "* ]] && die "DRY_RUN covers status, try, undo, apply and overdrive"
case "$cmd" in
status) status ;;
try) need_root; apply_all on "$@" ;;
undo) need_root; apply_all off "$@" ;;
apply)  # the boot unit: the levers of $CONF
    need_root; [[ -f $CONF ]] || exit 0
    # shellcheck disable=SC1090
    . "$CONF"; apply_all on $LEVERS ;;
install)
    need_root; check_levers "$@"
    [[ " $* " == *" profile "* && " $* " != *" runpm "* ]] && die "profile needs runpm: install runpm profile"
    mkdir -p "$(dirname $CONF)"
    echo "LEVERS=\"$*\"" > "$CONF"
    install -m 0755 "$(readlink -f "$0")" "$BIN"
    cat > "$UNIT" <<EOF
[Unit]
Description=firemine: RX 7900 XTX stability settings ($*)
After=systemd-modules-load.service sys-kernel-debug.mount
[Service]
Type=oneshot
ExecStart=$BIN apply
[Install]
WantedBy=multi-user.target
EOF
    systemctl daemon-reload
    systemctl enable firemine-gpu-stability.service
    apply_all on "$@"
    [[ " $* " == *" clock="* ]] && overdrive_boot
    echo "installed: $* (unit firemine-gpu-stability.service, $CONF, $BIN)" ;;
uninstall)
    need_root
    systemctl disable firemine-gpu-stability.service 2>/dev/null || true
    rm -f "$UNIT" "$CONF" "$BIN"
    systemctl daemon-reload
    echo "removed; the levers stay until reboot (or: sudo $0 undo gfxoff runpm profile)" ;;
firmware)
    need_root
    sum=$(zstd -q -d -c /usr/lib/firmware/amdgpu/gc_11_0_0_mes_2.bin.zst | sha256sum | cut -c1-16)
    if [[ $sum != "$MES2_REVERTED" ]]; then
        echo "gc_11_0_0_mes_2.bin is not the reverted build ($sum): nothing to do"; exit 0
    fi
    # Only this package: no sync, no other upgrade (linux-cachyos 7.3.x is in the repos; a 2026-11-08 CachyOS
    # report has Navi 31's SMU stop responding on 7.3.0/7.3.1 while 7.2.10 with this firmware worked).
    pacman -U --needed "$FW_PKG_URL"
    echo "reboot to load it; then: sudo $0 status (MES/KIQ versions change)" ;;
overdrive) need_root; overdrive_boot ;;
*) die "unknown command '$cmd' (status, firmware, try, undo, install, uninstall, overdrive)" ;;
esac
