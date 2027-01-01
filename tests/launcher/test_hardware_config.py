import copy
import fcntl
import json
import os
import stat
import tempfile
import threading
import unittest
from unittest import mock

from firemine import config, engines, hardware
from firemine.jsonstore import JsonStore, StoreError, keep_good, recover

from . import DEFAULTS, fixtures


class HardwareProbeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_fake_sysfs(self):
        probe = hardware.probe(fixtures.fake_sysfs(self.root))
        self.assertEqual(len(probe["gpus"]), 1)  # the Intel card is skipped
        gpu = probe["gpus"][0]
        self.assertEqual(gpu["gfx"], "gfx1201")
        self.assertEqual(gpu["pci"], "0000:03:00.0")
        self.assertEqual(gpu["vram_total_mib"], 32624)
        self.assertEqual(gpu["vram_used_mib"], 1200)
        self.assertEqual(gpu["busy_pct"], 7)
        self.assertEqual(gpu["temp_c"], 41.0)
        self.assertEqual(gpu["power_w"], 35.0)
        self.assertEqual(gpu["sclk_mhz"], 1250)
        self.assertEqual(gpu["mclk_mhz"], 1258)  # from pp_dpm_mclk, no freq2_input
        self.assertTrue(gpu["display_connected"])
        self.assertEqual(gpu["name"], "AMD GPU [1002:7551]")
        self.assertEqual(probe["ram_total_mib"], 128000)
        self.assertEqual(probe["ram_available_mib"], 122880)
        self.assertEqual((probe["ram_cached_mib"], probe["swap_total_mib"], probe["swap_used_mib"]), (4096, 8192, 1024))
        self.assertEqual((probe["ram_free_mib"], probe["ram_anon_mib"]), (1, 2048))  # MemFree 1000 kB; AnonPages
        self.assertEqual(probe["cpu"], {"model": "AMD Ryzen 9 Test", "threads": 2})
        self.assertEqual(probe["rocm_version"], "6.4.1-120")

    def test_the_names_and_versions_that_the_packages_of_the_system_say(self):
        root = fixtures.fake_sysfs(self.root)
        [card] = hardware.gpus(root)
        self.assertEqual(hardware.product_name(card, root), "AMD Radeon AI PRO R9700")
        fixtures._write(root, "sys/class/drm/card0/device/revision", "0xc8\n")  # the revision tells the cards of one chip apart: no row of the list, no name
        self.assertIsNone(hardware.product_name(card, root))
        self.assertEqual(hardware.mesa_version(root), "26.2.4-arch3.1")
        self.assertEqual(hardware.distribution(root), "Test Linux 42")
        fixtures._write(root, "etc/os-release", "NAME=Plain\n")
        self.assertEqual(hardware.distribution(root), "Plain")
        for folder in ("usr/lib64", "usr/lib/x86_64-linux-gnu"):  # Fedora's place, Debian's
            other = os.path.join(self.root, "other", folder)
            fixtures._write(other, "libvulkan_radeon.so", "Mesa 25.0.7-2\0")
            self.assertEqual(hardware.mesa_version(other[:-len(folder)]), "25.0.7-2")
            os.remove(os.path.join(other, "libvulkan_radeon.so"))
        nothing = os.path.join(self.root, "nothing")
        self.assertEqual([hardware.product_name(card, nothing), hardware.mesa_version(nothing), hardware.distribution(nothing)], [None, None, None])

    def test_display_switched_off_does_not_count(self):
        # the monitor shown through the motherboard's output while its cable stays plugged into the card
        probe = hardware.probe(fixtures.fake_sysfs(self.root, display_enabled=False))
        self.assertFalse(probe["gpus"][0]["display_connected"])

    def test_ram_of_a_process_and_what_it_started(self):
        root = fixtures.fake_sysfs(self.root)
        self.assertEqual(hardware.process_ram_mib(100, root), 1026)  # 2 MiB + 1024 MiB + a process with no memory
        self.assertEqual(hardware.process_ram_mib(101, root), 1024)
        self.assertEqual(hardware.process_ram_mib(200, root), 4)
        self.assertIsNone(hardware.process_ram_mib(300, root))  # not running
        self.assertIsNone(hardware.process_ram_mib(100, os.path.join(self.root, "nothing")))
        # what MemAvailable does not count: anonymous and shared, not the pages mapped from a file
        self.assertEqual(hardware.process_ram_mib(100, root, file_backed=False), 2 + 768 + 128)

    def test_the_ram_of_an_engine_is_added_back_to_what_is_available(self):
        reading = {"ram_available_mib": 10000, "ram_total_mib": 64000}
        with mock.patch.object(hardware, "process_ram_mib", return_value=30000) as held:
            seen = hardware.with_engine_ram(reading, 4242)
        held.assert_called_once_with(4242, file_backed=False)  # the anonymous part: MemAvailable counts the file pages already
        self.assertEqual(seen, {"ram_available_mib": 40000, "ram_total_mib": 64000})
        self.assertEqual(reading["ram_available_mib"], 10000)  # the reading is not changed
        for pid, available, held_mib in ((None, 10000, 30000), (0, 10000, 30000), (4242, None, 30000), (4242, 10000, None), (4242, 10000, 0)):
            with self.subTest(pid=pid, available=available, held=held_mib), \
                    mock.patch.object(hardware, "process_ram_mib", return_value=held_mib):
                same = {"ram_available_mib": available}
                self.assertEqual(hardware.with_engine_ram(same, pid), {"ram_available_mib": available})

    def engine_vram_tree(self, kfd_bytes=None, fdinfo=(), pdev="0000:03:00.0"):
        """The fake root with a KFD node for the GPU at 0000:03:00.0 (gpu id 4672, location 0x300) and, for the model's process 101 (a child of the server 100),
        the amdkfd driver's record of the VRAM it holds and DRM file descriptors `fdinfo`: [(descriptor, client id, KiB of VRAM)] of the card at `pdev`."""
        root = fixtures.fake_sysfs(tempfile.mkdtemp(dir=self.root))
        fixtures._write(root, "sys/class/kfd/kfd/topology/nodes/1/properties",
                        "cpu_cores_count 0\ngfx_target_version 120001\ndomain 0\nlocation_id 768\ndrm_render_minor 128\n")
        fixtures._write(root, "sys/class/kfd/kfd/topology/nodes/1/gpu_id", "4672\n")
        if kfd_bytes is not None:
            fixtures._write(root, "sys/class/kfd/kfd/proc/101/vram_4672", "%d\n" % kfd_bytes)
            fixtures._write(root, "sys/class/kfd/kfd/proc/101/vram_25146", "999\n")  # another GPU's
        for number, client, kib in fdinfo:
            os.makedirs(os.path.join(root, "proc/101/fd"), exist_ok=True)
            os.symlink("/dev/dri/renderD128", os.path.join(root, "proc/101/fd", str(number)))
            fixtures._write(root, "proc/101/fdinfo/%d" % number, "pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t%s\ndrm-client-id:\t%d\n"
                                                             "drm-memory-vram:\t%d KiB\ndrm-memory-gtt:\t999 KiB\n" % (pdev, client, kib))
        return root

    def test_the_vram_of_an_engine_is_read_from_the_kernels_records(self):
        pci = "0000:03:00.0"
        # a ROCm engine: the amdkfd driver's per-process figure, in bytes, for the node of this GPU (the other GPU's is not counted)
        root = self.engine_vram_tree(kfd_bytes=700 << 20)
        self.assertEqual(hardware.process_vram_mib(100, pci, root), 700)  # the server's own child is the engine
        self.assertEqual(hardware.process_vram_mib(101, pci, root), 700)
        self.assertEqual(hardware.process_vram_mib(200, pci, root), 0)  # someone else's process: the node names the GPU, and it holds none
        self.assertIsNone(hardware.process_vram_mib(300, pci, root))  # not running
        # a Vulkan engine: DRM descriptors' `drm-memory-vram` (KiB), each client once however many descriptors name it
        root = self.engine_vram_tree(fdinfo=[(5, 7, 307200), (6, 7, 307200), (9, 8, 1024)])
        self.assertEqual(hardware.process_vram_mib(100, pci, root), 300 + 1)
        # another GPU's descriptors are not this one's
        root = self.engine_vram_tree(fdinfo=[(5, 7, 307200)], pdev="0000:0e:00.0")
        self.assertEqual(hardware.process_vram_mib(100, pci, root), 0)  # the card is named by the KFD node, which holds nothing of this process
        # a program that both records count is counted once: the larger of the two
        root = self.engine_vram_tree(kfd_bytes=700 << 20, fdinfo=[(5, 7, 650 * 1024)])
        self.assertEqual(hardware.process_vram_mib(100, pci, root), 700)
        # nothing says which GPU it is, or what the engine holds of it: unknown
        self.assertIsNone(hardware.process_vram_mib(100, "0000:99:00.0", fixtures.fake_sysfs(tempfile.mkdtemp(dir=self.root))))
        self.assertIsNone(hardware.process_vram_mib(100, None, root))

    def test_the_memory_that_an_engine_asked_of_the_card_and_has_elsewhere(self):
        """The figures are those of DeepSeek V4.1 Flash on llama-vulkan, 2026-12-28: 912 MiB of what it asked of the card were in the PC's memory."""
        pci, mib = "0000:03:00.0", 1024
        client = "drm-driver:\tamdgpu\ndrm-pdev:\t%s\ndrm-client-id:\t%d\ndrm-memory-vram:\t%d KiB\ndrm-memory-gtt: \t%d KiB\namd-evicted-vram:\t0 KiB\namd-requested-vram:\t%d KiB\n"
        root = self.engine_vram_tree(fdinfo=[(5, 7, 0), (6, 7, 0), (8, 9, 0)])
        for number in (5, 6):  # two descriptors of one client
            fixtures._write(root, "proc/101/fdinfo/%d" % number, client % (pci, 7, 20936 * mib, 1500 * mib, 21848 * mib))
        fixtures._write(root, "proc/101/fdinfo/8", client % ("0000:0e:00.0", 9, 0, 0, 3000 * mib))  # of the other GPU
        self.assertEqual(hardware.process_card_memory(100, pci, root), {"requested": 21848 << 20, "vram": 20936 << 20, "gtt": 1500 << 20, "evicted": 0, "short": 912 << 20})
        self.assertIsNone(hardware.process_card_memory(300, pci, root))  # not running
        self.assertIsNone(hardware.process_card_memory(200, pci, root))  # nothing on the card
        # a kernel that does not say what was asked for
        self.assertIsNone(hardware.process_card_memory(100, pci, self.engine_vram_tree(fdinfo=[(5, 7, 307200)])))
        # a ROCm engine: what the amdkfd driver counts is in these records, or they say nothing of it
        for asked, short in ((700, 0), (600, None)):
            with self.subTest(asked=asked):
                rocm = self.engine_vram_tree(kfd_bytes=700 << 20, fdinfo=[(5, 7, 0)])
                fixtures._write(rocm, "proc/101/fdinfo/5", client % (pci, 7, asked * mib, 0, asked * mib))
                held = hardware.process_card_memory(100, pci, rocm)
                self.assertEqual(held and held["short"], short)

    def test_the_programs_that_hold_the_card_are_named(self):
        pci = "0000:03:00.0"
        root = self.engine_vram_tree(kfd_bytes=700 << 20, fdinfo=[(5, 7, 650 * 1024)])  # the engine: the amdkfd driver's figure and the DRM one are of the same memory

        def program(pid, name, *clients, pdev=pci, purgeable="0"):
            fixtures._write(root, "proc/%d/comm" % pid, name + "\n")
            os.makedirs(os.path.join(root, "proc/%d/fd" % pid))
            for number, (client, mib) in enumerate(clients):
                os.symlink("/dev/dri/renderD128", os.path.join(root, "proc/%d/fd/%d" % (pid, number)))
                fixtures._write(root, "proc/%d/fdinfo/%d" % (pid, number), "drm-driver:\tamdgpu\ndrm-pdev:\t%s\ndrm-client-id:\t%d\ndrm-purgeable-vram:\t%s\ndrm-memory-vram:\t%d KiB\n"
                                % (pdev, client, purgeable, mib * 1024))

        program(4001, "cosmic-comp", (20, 2100), (21, 1800), purgeable="1700 MiB")  # of each, what the driver may drop, or has dropped: the kernel writes whole MiB as such
        program(4006, "monitor", (60, 40), purgeable="%d KiB" % (39 * 1024 + 512))
        program(4002, "code", (30, 90))
        program(4003, "code", (30, 90), (31, 60))  # a client that two processes share, and one of its own
        program(4004, "panel", (40, 0))
        program(4005, "firefox", (50, 900), pdev="0000:0e:00.0")  # on the other GPU
        desktop = [{"name": "cosmic-comp", "vram_mib": 500}, {"name": "code", "vram_mib": 150}]
        found = hardware.card_holders(pci, root)
        self.assertEqual([each["vram_mib"] for each in found], [700, 500, 150])
        self.assertEqual(found[1:], desktop)
        self.assertEqual(hardware.card_holders(pci, root, (None, 100)), desktop)  # without an engine: the process and those it started
        reading = hardware.probe(root)
        seen = hardware.with_holders(reading, 0, root, (100,))
        self.assertEqual(seen["gpus"][0], {**reading["gpus"][0], "holders": desktop})
        self.assertNotIn("holders", reading["gpus"][0])  # the reading is not changed
        self.assertEqual(hardware.with_holders({"gpus": []}, 0, root), {"gpus": []})
        self.assertEqual(hardware.card_holders(pci, os.path.join(root, "nowhere")), [])

    def test_what_may_be_moved_off_the_card_is_what_programs_hold_that_are_no_engine(self):
        def movable(root, holders, left_out=()):
            reading = hardware.probe(root)
            reading["gpus"][0]["holders"] = [{"name": name, "vram_mib": mib} for name, mib in holders]
            seen = hardware.with_movable(reading, 0, root, left_out)["gpus"][0]
            self.assertEqual({**seen, "movable_mib": None}, {**reading["gpus"][0], "movable_mib": None})
            return seen["movable_mib"]

        desktop = [("code", 817), ("cosmic-comp", 205), ("panel", 36)]
        root = self.engine_vram_tree()
        self.assertEqual(movable(root, desktop), 1058)
        self.assertEqual(movable(root, []), 0)
        self.assertEqual(movable(root, [("game", hardware.MOVABLE_MAX_MIB), *desktop]), hardware.MOVABLE_MAX_MIB + 1058)
        self.assertEqual(movable(root, [("llama-server", hardware.MOVABLE_MAX_MIB + 1), *desktop]), 0)  # its owner may ask it for something at any time
        # a ROCm program: the kernel stops its queues to move its memory. The launcher's own engine is stopped before a start, and is left out
        root = self.engine_vram_tree(kfd_bytes=300 << 20)
        self.assertEqual((movable(root, desktop), movable(root, desktop, (None, 100))), (0, 1058))
        self.assertEqual(movable(self.engine_vram_tree(kfd_bytes=0), desktop), 1058)  # it has nothing there
        self.assertEqual(hardware.with_movable({"gpus": []}, 0, root), {"gpus": []})

    def test_the_vram_an_engine_holds_is_not_what_the_other_clients_of_the_card_hold(self):
        # the card shows 1200 MiB: 700 of the engine's, 500 of the desktop's, which is what the matrix reserves for others once the engine has stopped
        root = self.engine_vram_tree(kfd_bytes=700 << 20)
        reading = {**hardware.probe(root), "ram_available_mib": 10000}
        self.assertEqual(reading["gpus"][0]["vram_used_mib"], 1200)
        with mock.patch.object(hardware, "process_ram_mib", return_value=30000):
            seen = hardware.with_engine_ram(reading, 100, root)
        self.assertEqual((seen["gpus"][0]["vram_used_mib"], seen["ram_available_mib"]), (500, 40000))
        self.assertEqual(reading["gpus"][0]["vram_used_mib"], 1200)  # the reading is not changed
        self.assertEqual({k: v for k, v in seen["gpus"][0].items() if k != "vram_used_mib"}, {k: v for k, v in reading["gpus"][0].items() if k != "vram_used_mib"})
        # more than the card shows (the two were read at different moments): none is left for others, not a negative figure
        root = self.engine_vram_tree(kfd_bytes=2000 << 20)
        with mock.patch.object(hardware, "process_ram_mib", return_value=0):
            self.assertEqual(hardware.with_engine_ram({**hardware.probe(root)}, 100, root)["gpus"][0]["vram_used_mib"], 0)
        # an engine whose VRAM cannot be told: the card's use is unknown, which the matrix reads as a card it cannot read (the constant's floor)
        bare = fixtures.fake_sysfs(tempfile.mkdtemp(dir=self.root))
        with mock.patch.object(hardware, "process_ram_mib", return_value=0):
            self.assertIsNone(hardware.with_engine_ram(hardware.probe(bare), 100, bare)["gpus"][0]["vram_used_mib"])
        # no engine: the reading itself, the card's use being the others'
        for pid in (None, 0):
            self.assertIs(hardware.with_engine_ram(reading, pid), reading)
        # a GPU with no reading of its use is left as it is
        unread = {"gpus": [{"index": 0, "pci": "0000:03:00.0", "vram_used_mib": None}], "ram_available_mib": 1}
        with mock.patch.object(hardware, "process_ram_mib", return_value=0), mock.patch.object(hardware, "process_vram_mib") as asked:
            self.assertEqual(hardware.with_engine_ram(unread, 100), unread)
        asked.assert_not_called()

    def test_the_ram_a_vulkan_engine_pins_for_the_card_is_given_back_too(self):
        """A Vulkan engine's host buffers are pages of the graphics driver (GTT): MemAvailable falls by them, and the process's resident memory does not have them. A ROCm engine's pinned memory is its own
        anonymous memory, which is counted already."""
        own = 2 + 768 + 128  # MiB of the server and the engine, anonymous and shared (test_ram_of_a_process_and_what_it_started)
        root = self.engine_vram_tree(fdinfo=[(5, 7, 307200), (6, 7, 307200), (9, 8, 1024)])
        fixtures._write(root, "proc/101/fdinfo/9", "drm-pdev:\t0000:03:00.0\ndrm-client-id:\t8\ndrm-memory-vram:\t1024 KiB\ndrm-memory-gtt: \t1204436 KiB\n")
        self.assertEqual(hardware.process_ram_mib(100, root, file_backed=False), own + 1177)  # (999 + 1204436) KiB: each client once, however many descriptors name it
        self.assertEqual(hardware.process_ram_mib(100, root), 1026)  # what the Control Center shows as the engine's resident memory
        rocm = self.engine_vram_tree(kfd_bytes=700 << 20, fdinfo=[(5, 7, 307200)])
        self.assertEqual(hardware.process_ram_mib(100, rocm, file_backed=False), own)

    def test_everything_missing(self):
        probe = hardware.probe(self.root)
        self.assertEqual(probe["gpus"], [])
        self.assertIsNone(probe["ram_total_mib"])
        self.assertEqual((probe["ram_cached_mib"], probe["swap_total_mib"], probe["swap_used_mib"]), (None, None, None))
        self.assertEqual((probe["ram_free_mib"], probe["ram_anon_mib"]), (None, None))
        self.assertIsNone(probe["rocm_version"])
        self.assertEqual(probe["cpu"], {"model": None, "threads": None})

    def test_hardware_key(self):
        key = hardware.hardware_key(fixtures.fake_hardware(), 0)
        self.assertEqual(key, "AMD Radeon AI PRO R9700|gfx1201|32624 MiB|128 GiB")
        self.assertIsNone(hardware.select_gpu(fixtures.fake_hardware(), 3))


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.file = os.path.join(self.dir, "config.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_precedence(self):
        with open(self.file, "w") as stream:
            json.dump({"port": 9000, "gpu": 1, "strata": {"kv_type": "q4_0"}}, stream)
        loaded = config.load({"port": 9100}, env={"FIREMINE_PORT": "9050", "FIREMINE_GPU": "2"}, file_path=self.file)
        self.assertEqual(loaded["port"], 9100)  # command line wins
        self.assertEqual(loaded["gpu"], 2)  # environment beats the file
        self.assertEqual((loaded["strata"]["kv_type"], loaded["strata"]["extra_args"]), ("q4_0", []))  # sections merge
        self.assertEqual(engines.from_config(loaded)["strata"].kv_type, "q4_0")
        self.assertTrue(loaded["strata"]["exe"].endswith("build-strata/strata"))
        self.assertEqual(loaded["host"], "127.0.0.1")

    def test_a_configuration_with_no_port_is_the_owners_launcher_but_not_here(self):
        """In the tests it is a port that nobody listens on (`tests/launcher/__init__.py`): what a defect lets through reaches nothing of his."""
        self.assertEqual((DEFAULTS()["port"], config.load(env={}, file_path=self.file)["port"]), (8080, 1))

    def test_the_default_brain_is_none(self):
        """`claude_code.model` names the model Claude Code starts on; unset, the ready model or the first runnable one is."""
        self.assertIsNone(config.defaults()["claude_code"]["model"])
        self.assertIsNone(config.load(env={}, file_path=self.file)["claude_code"]["model"])
        with open(self.file, "w") as stream:
            json.dump({"claude_code": {"model": "qwen4", "web_port": 3100}}, stream)
        loaded = config.load(env={}, file_path=self.file)["claude_code"]
        self.assertEqual((loaded["model"], loaded["web_port"], loaded["skip_permissions"]), ("qwen4", 3100, False))  # sections merge

    def test_strata_and_strata_inkling_share_the_pinned_checkout_and_the_build(self):
        loaded = config.load(env={}, file_path=self.file)
        strata, inkling = loaded["strata"], loaded["strata_inkling"]
        # scripts/build-strata.sh: upstream at its pin
        checkout = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "firemine", "strata")
        self.assertEqual((strata["root"], inkling["root"]), (checkout, checkout))
        build = os.path.join(config.REPO_ROOT, "build-strata")
        self.assertEqual(strata["exe"], os.path.join(build, "strata"))
        self.assertEqual(inkling["exe"], os.path.join(build, "src", "inkling2", "strata-inkling"))
        # what stays in this repository for now is named, not derived from the checkout
        self.assertEqual(strata["profile_dir"], os.path.join(config.REPO_ROOT, "engines", "strata", "data"))
        self.assertEqual(strata["tuning_dir"], os.path.join(config.REPO_ROOT, "engines", "strata", "tools", "hip"))
        adapters = engines.from_config(loaded)
        self.assertEqual((adapters["strata"].root, adapters["strata"].profile_dir, adapters["strata"].tuning_dir),
                         (checkout, strata["profile_dir"], strata["tuning_dir"]))
        loaded = config.load(env={"FIREMINE_STRATA_ROOT": "/e/strata"}, file_path=self.file)
        self.assertEqual((loaded["strata"]["root"], engines.from_config(loaded)["strata"].root), ("/e/strata",) * 2)

    def test_models_directory_where_a_dflash2_drafter_is_looked_for(self):
        loaded = config.load(env={}, file_path=self.file)
        self.assertEqual(loaded["models_dir"], os.path.join(config.REPO_ROOT, "models"))
        adapters = engines.from_config(loaded)
        self.assertEqual({adapters[name].models_dir for name in engines.FLAVOURS}, {loaded["models_dir"]})  # the second llama.cpp pair too
        with open(self.file, "w") as stream:
            json.dump({"models_dir": "~/models"}, stream)
        loaded = config.load(env={}, file_path=self.file)
        self.assertEqual(loaded["models_dir"], os.path.expanduser("~/models"))  # a path of the user's, like data_dir
        self.assertEqual(engines.from_config(loaded)["llama-vulkan"].models_dir, loaded["models_dir"])

    def test_api_key_file(self):
        key_file = os.path.join(self.dir, "key")
        with open(key_file, "w") as stream:
            stream.write("secret\n")
        loaded = config.load({"api_key_file": key_file}, env={}, file_path=self.file)
        self.assertEqual(loaded["api_key"], "secret")
        open(key_file, "w").close()
        with self.assertRaises(config.ConfigError):
            config.load({"api_key_file": key_file}, env={}, file_path=self.file)

    def test_non_loopback_needs_a_key(self):
        loaded = config.load({"host": "0.0.0.0"}, env={}, file_path=self.file)
        with self.assertRaises(config.ConfigError):
            config.check_bind(loaded)
        config.check_bind(config.load({"host": "0.0.0.0"}, env={"FIREMINE_API_KEY": "k"}, file_path=self.file))
        config.check_bind(config.load({}, env={}, file_path=self.file))

    def test_bad_values(self):
        with open(self.file, "w") as stream:
            stream.write("[1, 2]")
        with self.assertRaises(config.ConfigError):
            config.load({}, env={}, file_path=self.file)
        with self.assertRaises(config.ConfigError):
            config.load({}, env={"FIREMINE_PORT": "eighty"}, file_path=os.path.join(self.dir, "none.json"))


class ConfigFileTest(unittest.TestCase):
    """The file that the user's everyday launcher reads, changed by a program (`config.write`), and the one key of it that is read again at each use (`config.brain`)."""

    # the sections and the kinds of value of the user's file on 2026-12-22, with other values
    OWNERS = {"llama": {"llama-vulkan": {"kv_type": "q8_0"}, "llama-hip": {"kv_type": "q4_0"}},
              "cost": {"context_cap_tokens": 262144, "strata_ram_left_gib": 20},
              "strata": {"kv_type": "int8", "pcie_frac": 0.15},
              "claude_code": {"skip_permissions": True, "model": "old"},
              "strata_nemochonk": {"extra_args": ["--promote", "4"], "spec": 2}}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.file = os.path.join(self.dir, "config.json")

    def save(self, content, path=None) -> bytes:
        """`content` (bytes, or an object as somebody's editor lays it out) is the file now; returns its bytes."""
        data = content if isinstance(content, bytes) else json.dumps(content, indent=4, ensure_ascii=False).encode("utf-8")
        with open(path or self.file, "wb") as stream:
            stream.write(data)
        return data

    def read(self, path=None) -> bytes:
        with open(path or self.file, "rb") as stream:
            return stream.read()

    def mode(self, path) -> int:
        return stat.S_IMODE(os.stat(path).st_mode)

    def test_write_changes_one_key_and_keeps_the_rest(self):
        """Every other key is the user's, also one that this launcher does not know, a null among its values, in the order and the letters he typed."""
        owners = copy.deepcopy(self.OWNERS)
        owners["strata"]["of_a_later_version"] = [1, {"left_out": None}]
        owners["claude_code"]["note"] = None
        owners["appunti"] = "così com'è"
        self.save(owners)
        made = config.write(self.file, {"claude_code": {"model": "new"}})
        owners["claude_code"]["model"] = "new"
        self.assertEqual(made, owners)
        self.assertEqual(json.dumps(json.loads(self.read())), json.dumps(owners))  # the text: the order of the keys, and true is no 1
        self.assertIn("così com'è".encode("utf-8"), self.read())
        loaded = config.load(env={}, file_path=self.file)
        self.assertEqual((loaded["claude_code"]["model"], loaded["claude_code"]["skip_permissions"]), ("new", True))
        config.write(self.file, {"overgear": {"local_models": {"patch": "old"}}, "port": 9000})  # what is not there is added
        self.assertEqual(json.loads(self.read()), {**owners, "overgear": {"local_models": {"patch": "old"}}, "port": 9000})
        self.assertEqual(sorted(os.listdir(self.dir)), ["config.json", "config.json.before", "config.json.good", "config.json.lock"])  # no temporary file is left

    def test_write_none_removes_the_key(self):
        self.save({**self.OWNERS, "overgear": {"local_models": {"patch": "a", "port": "b"}, "brain_options": {"drafter": "dflash2"}, "claude_model": "sonnet"}})
        made = config.write(self.file, {"overgear": {"brain_options": None, "local_models": {"patch": None, "fix": "c"}}, "cost": None})
        self.assertEqual(made, {**{key: value for key, value in self.OWNERS.items() if key != "cost"},
                                "overgear": {"local_models": {"port": "b", "fix": "c"}, "claude_model": "sonnet"}})
        self.assertEqual(json.loads(self.read()), made)

    def test_a_write_that_changes_nothing_leaves_the_bytes(self):
        """The acceptance of a switch to the brain that is there already is the checksum of this file."""
        data = self.save(b'{"claude_code":  {"model": "old", "skip_permissions": true},\r\n "cost": {"context_cap_tokens": 1.50}}')
        found = os.stat(self.file)
        for changes in ({}, {"claude_code": {"model": "old"}}, {"claude_code": {"web": None}}, {"gpu": None}, {"overgear": {}},
                        {"claude_code": {"model": "old"}, "overgear": {"local_models": None, "brain_options": None}}):
            with self.subTest(changes=changes):
                self.assertEqual(config.write(self.file, changes), json.loads(data))
                self.assertEqual((self.read(), os.stat(self.file).st_ino, os.stat(self.file).st_mtime_ns), (data, found.st_ino, found.st_mtime_ns))
                self.assertFalse(os.path.exists(self.file + ".before"))
        config.write(self.file, {"claude_code": {"skip_permissions": 1}})  # equal to Python, not in the file
        self.assertIs(type(json.loads(self.read())["claude_code"]["skip_permissions"]), int)
        absent = os.path.join(self.dir, "none.json")
        self.assertEqual(config.write(absent, {"overgear": {"local_models": None}}), {})
        self.assertFalse(os.path.exists(absent))

    def test_write_through_a_symlink_keeps_the_link(self):
        """A configuration that lives in a folder of dotfiles: the file there changes, the link and the rest of that folder do not."""
        dotfiles = os.path.join(self.dir, "dotfiles")
        os.makedirs(dotfiles)
        real = os.path.join(dotfiles, "firemine.json")
        data = self.save(self.OWNERS, real)
        os.symlink("dotfiles/firemine.json", self.file)
        config.write(self.file, {"claude_code": {"model": "new"}})
        self.assertEqual(os.readlink(self.file), "dotfiles/firemine.json")
        self.assertFalse(os.path.islink(real))
        self.assertEqual(json.loads(self.read(real))["claude_code"], {"skip_permissions": True, "model": "new"})
        self.assertEqual((os.listdir(dotfiles), self.read(self.file + ".before")), (["firemine.json"], data))
        os.remove(real)  # a link to a file that is not there yet
        config.write(self.file, {"claude_code": {"model": "first"}})
        self.assertEqual((os.readlink(self.file), json.loads(self.read(real))), ("dotfiles/firemine.json", {"claude_code": {"model": "first"}}))

    def test_write_keeps_mode_0600_and_the_text_before(self):
        """The file may hold the `api_key`: nobody else reads it, nor what it was, not even through a `.before` that was there with another mode."""
        data = self.save(b'{"api_key": "secret",\n   "claude_code": {"model": "old"}}')
        os.chmod(self.file, 0o600)
        self.save(b"an earlier one", self.file + ".before")
        os.chmod(self.file + ".before", 0o644)
        config.write(self.file, {"claude_code": {"model": "new"}})
        self.assertEqual((self.mode(self.file), self.mode(self.file + ".before")), (0o600, 0o600))
        self.assertEqual((json.loads(self.read()), self.read(self.file + ".before")), ({"api_key": "secret", "claude_code": {"model": "new"}}, data))
        os.chmod(self.file, 0o664)  # any other mode is kept as well, whatever the umask
        config.write(self.file, {"claude_code": {"model": "newer"}})
        self.assertEqual((self.mode(self.file), self.mode(self.file + ".before")), (0o664, 0o664))
        fresh = os.path.join(self.dir, "a", "folder", "config.json")
        self.assertEqual(config.write(fresh, {"claude_code": {"model": "first"}}), {"claude_code": {"model": "first"}})
        self.assertEqual((self.mode(fresh), os.path.exists(fresh + ".before")), (0o600, False))

    def test_a_cut_configuration_gives_way_to_its_copy_with_its_mode(self):
        """The copy and the broken file may hold the `api_key` too: neither is for others to read, whatever the umask."""
        self.save({"api_key": "secret"})
        os.chmod(self.file, 0o600)
        config.write(self.file, {"claude_code": {"model": "new"}})
        whole = self.read()
        self.save(whole[:20])
        found = recover(self.file)
        self.assertEqual((self.read(), self.read(found["broken"]), self.read(self.file + ".good")), (whole, whole[:20], whole))
        self.assertEqual({self.mode(path) for path in (self.file, found["broken"], self.file + ".good")}, {0o600})
        self.assertEqual(config.load(env={}, file_path=self.file)["api_key"], "secret")
        os.chmod(self.file, 0o640)  # the same words with another mode are news to the copy
        keep_good(self.file)
        self.assertEqual(self.mode(self.file + ".good"), 0o640)

    def test_a_configuration_that_is_a_link_stays_one(self):
        """The file in the folder of dotfiles is made whole again; what goes with it stays beside the link, as the text before does."""
        dotfiles = os.path.join(self.dir, "dotfiles")
        os.makedirs(dotfiles)
        real = os.path.join(dotfiles, "firemine.json")
        self.save(self.OWNERS, real)
        os.symlink("dotfiles/firemine.json", self.file)
        config.write(self.file, {"claude_code": {"model": "new"}})
        whole = self.read(real)
        self.save(b"", real)
        found = recover(self.file)
        self.assertEqual((os.readlink(self.file), os.path.islink(real), self.read(real)), ("dotfiles/firemine.json", False, whole))
        self.assertEqual((found["file"], os.listdir(dotfiles), os.path.dirname(found["broken"])), (self.file, ["firemine.json"], self.dir))

    def test_an_edit_that_is_being_saved_is_not_taken_for_a_cut_file(self):
        """A text editor may empty the file before it writes it, and waits for no lock."""
        config.write(self.file, {"port": 9000})
        self.save(b"")
        sync, edits = os.fsync, [{"port": 9001}]

        def save_and_sync(handle):
            if edits:
                self.save(edits.pop())
            sync(handle)

        with mock.patch.object(config.os, "fsync", save_and_sync):
            self.assertIsNone(recover(self.file))
        self.assertEqual((json.loads(self.read()), sorted(os.listdir(self.dir))), ({"port": 9001}, ["config.json", "config.json.good", "config.json.lock"]))

    def test_write_refuses_a_file_that_is_not_an_object(self):
        for data in (b"[1, 2]", b'{"claude_code": {"model": "old"', b"", b"null", b'"text"', b'{"a": "\xff"}'):
            with self.subTest(data=data):
                self.save(data)
                with self.assertRaisesRegex(config.ConfigError, "config.json"):
                    config.write(self.file, {"claude_code": {"model": "new"}})
                self.assertEqual((self.read(), os.path.exists(self.file + ".before")), (data, False))

    def test_a_write_that_fails_leaves_the_file_and_nothing_beside_it(self):
        data = self.save(self.OWNERS)
        with mock.patch.object(config.os, "fsync", side_effect=OSError(28, "No space left on device")), self.assertRaises(OSError):
            config.write(self.file, {"claude_code": {"model": "new"}})
        self.assertEqual((self.read(), sorted(os.listdir(self.dir))), (data, ["config.json", "config.json.lock"]))

    def test_a_write_whose_last_step_fails_leaves_the_old_text_in_both_files(self):
        data, replace = self.save(self.OWNERS), os.replace

        def last_fails(source, target):
            if target == os.path.realpath(self.file):
                raise OSError(5, "Input/output error")
            replace(source, target)

        with mock.patch.object(config.os, "replace", last_fails), self.assertRaisesRegex(OSError, "Input/output error"):
            config.write(self.file, {"claude_code": {"model": "new"}})
        self.assertEqual((self.read(), self.read(self.file + ".before")), (data, data))
        self.assertEqual([name for name in os.listdir(self.dir) if name.startswith(".tmp-")], [])

    def test_an_edit_made_meanwhile_is_kept(self):
        """A job loads the configuration, works for hours and writes one key: what the user changed in between stays. So does what he saves while the write waits for a busy disk."""
        self.save(self.OWNERS)
        loaded = config.load(env={}, file_path=self.file)
        edited = copy.deepcopy({**self.OWNERS, "port": 9000})
        edited["claude_code"]["skip_permissions"] = False
        self.save(edited)
        config.write(loaded["config_file"], {"claude_code": {"model": "new"}})
        edited["claude_code"]["model"] = "new"
        self.assertEqual(json.loads(self.read()), edited)

        sync, edits = os.fsync, [{**edited, "gpu": 1}]

        def save_and_sync(handle):
            if edits:
                self.save(edits.pop())
            sync(handle)

        with mock.patch.object(config.os, "fsync", save_and_sync):
            made = config.write(self.file, {"claude_code": {"model": "newer"}})
        self.assertEqual(made, {**edited, "gpu": 1, "claude_code": {"skip_permissions": False, "model": "newer"}})
        self.assertEqual((json.loads(self.read()), json.loads(self.read(self.file + ".before"))), (made, {**edited, "gpu": 1}))
        self.assertEqual(sorted(os.listdir(self.dir)), ["config.json", "config.json.before", "config.json.good", "config.json.lock"])

    def test_an_edit_saved_while_the_old_text_is_put_aside_is_kept(self):
        """The file was looked at for the last time before the old text went to `.before`: what the user saved in between was replaced, and was in neither file."""
        self.save(self.OWNERS)
        edited, replace = {**self.OWNERS, "gpu": 1}, os.replace
        edits = [edited]

        def replace_and_save(source, target):
            replace(source, target)
            if target.endswith(".before") and edits:
                self.save(edits.pop())

        with mock.patch.object(config.os, "replace", replace_and_save):
            made = config.write(self.file, {"claude_code": {"model": "new"}})
        self.assertEqual(made, {**edited, "claude_code": {"skip_permissions": True, "model": "new"}})
        self.assertEqual((json.loads(self.read()), json.loads(self.read(self.file + ".before"))), (made, edited))

    def test_half_of_a_surrogate_pair_is_written_as_the_escape_it_was(self):
        """JSON holds one half of a pair as an escape, and UTF-8 cannot hold it: the launcher reads a file that has one, so a program can change it too. The other letters stay as the user typed them."""
        self.save('{"appunti": "così \\ud800", "\\udc80": 1, "claude_code": {"model": "old"}}'.encode("utf-8"))
        owners = config.load(env={}, file_path=self.file)
        self.assertEqual((owners["appunti"], owners["\udc80"]), ("così \ud800", 1))
        made = config.write(self.file, {"claude_code": {"model": "new\udcff"}})  # the name of a file that is no UTF-8 has one too
        self.assertEqual(made, {"appunti": "così \ud800", "\udc80": 1, "claude_code": {"model": "new\udcff"}})
        self.assertEqual(json.loads(self.read()), made)
        self.assertIn('"così \\ud800"'.encode("utf-8"), self.read())

    def test_two_writers_lose_nothing(self):
        self.save(self.OWNERS)

        def write_keys(section):
            for number in range(40):
                config.write(self.file, {section: {"key%d" % number: number}})

        writers = [threading.Thread(target=write_keys, args=(section,), daemon=True) for section in ("claude_code", "overgear")]
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join(60)
        keys, found = {"key%d" % number: number for number in range(40)}, json.loads(self.read())
        self.assertEqual(found, {**self.OWNERS, "claude_code": {**self.OWNERS["claude_code"], **keys}, "overgear": keys})
        with open(self.file + ".lock", "a") as held:  # another process is writing: this one waits for it, and only then reads
            fcntl.flock(held, fcntl.LOCK_EX)
            late = threading.Thread(target=config.write, args=(self.file, {"gpu": 1}), daemon=True)
            late.start()
            late.join(0.3)
            self.assertTrue(late.is_alive())
            self.save({**self.OWNERS, "port": 9000})
        late.join(60)
        self.assertEqual(json.loads(self.read()), {**self.OWNERS, "port": 9000, "gpu": 1})

    def test_the_configuration_names_the_file_it_was_read_from(self):
        """What `write` and `brain` are given: absolute, also for a file that is not there, whatever the file itself says."""
        self.assertEqual(config.load(env={}, file_path=self.file)["config_file"], self.file)
        self.save({"config_file": "/elsewhere.json"})
        self.assertEqual(config.load(env={}, file_path=os.path.relpath(self.file))["config_file"], self.file)
        self.assertEqual(config.load(env={"FIREMINE_CONFIG": self.file})["config_file"], self.file)
        self.assertEqual(config.load(env={"XDG_CONFIG_HOME": self.dir})["config_file"], os.path.join(self.dir, "firemine", "config.json"))

    def test_the_brain_is_what_the_file_says_now(self):
        self.save(self.OWNERS)
        loaded = config.load(env={}, file_path=self.file)
        self.assertEqual(config.brain(loaded), "old")
        config.write(self.file, {"claude_code": {"model": "new"}, "port": 9000})
        self.assertEqual((config.brain(loaded), loaded["claude_code"]["model"], loaded["port"]), ("new", "old", config.defaults()["port"]))  # that key alone
        for section in ({"skip_permissions": True}, {"model": None}, {"model": ""}, {"model": 7}, None, "text"):
            with self.subTest(section=section):
                self.save({"claude_code": section})
                self.assertIsNone(config.brain(loaded))
        self.save({"port": 9000})
        self.assertIsNone(config.brain(loaded))  # the user took it out

    def test_a_missing_file_uses_the_loaded_value(self):
        """The value that was loaded stands without a file, and while the file cannot be read: a text editor that empties it before it writes, an edit that is half done."""
        loaded = config.load(env={}, file_path=self.file)
        self.assertIsNone(config.brain(loaded))
        loaded["claude_code"]["model"] = "loaded"
        self.assertEqual(config.brain(loaded), "loaded")
        for data in (b"", b'{"claude_code": {"model": "ne', b"[1, 2]", b"\xff"):
            with self.subTest(data=data):
                self.save(data)
                self.assertEqual(config.brain(loaded), "loaded")
        self.assertEqual(config.brain({"claude_code": {"model": "made"}}), "made")  # a configuration that no file gave
        self.assertIsNone(config.brain({}))


class PatchTest(unittest.TestCase):
    """A `config_patch`: what one start changes of its engine's section, the adopted start of a model or an arm of overgear's (tests/overgear/test_arms.py and test_adopt.py have more cases, through `overgear.arms`)."""

    CONFIG = {"gpu": 0, "strata_nemochonk": {"kv_type": "q4_0", "spec": 3, "extra_args": ["--promote", "8"], "env": {"A": "1", "B": "2"}}}

    def test_a_patch_makes_a_new_configuration(self):
        patch = {"strata_nemochonk": {"spec": 1, "extra_args": ["--expert-heat", "128"], "env": {"A": None, "C": "3"}}}
        before = copy.deepcopy((self.CONFIG, patch))
        laid = config.patch_config(self.CONFIG, patch)
        self.assertEqual(laid, {"gpu": 0, "strata_nemochonk": {"kv_type": "q4_0", "spec": 1, "extra_args": ["--promote", "8", "--expert-heat", "128"], "env": {"B": "2", "C": "3"}}})
        laid["strata_nemochonk"]["extra_args"].append("--more")
        self.assertEqual((self.CONFIG, patch), before)
        for bad, why in (({"gpu": {"index": 1}}, "config_patch: gpu is a int, the patch gives a dict"),
                         ({"strata_nemochonk": {"kv_type": ["q8_0"]}}, "config_patch: strata_nemochonk.kv_type is a str, the patch gives a list")):
            with self.subTest(patch=bad), self.assertRaises(config.ConfigError) as raised:
                config.patch_config(self.CONFIG, bad)
            self.assertEqual(str(raised.exception), why)

    def test_what_is_laid_is_what_the_configuration_does_not_hold(self):
        for section, left in (({"extra_args": ["--promote", "8"]}, None), ({"extra_args": ["--promote", "8"], "spec": 3, "env": {"A": "1", "C": None}}, None),
                              ({"extra_args": ["--promote", "8"], "spec": 1}, {"spec": 1}), ({"extra_args": ["--promote", "16"], "spec": 3}, {"extra_args": ["--promote", "16"]}),
                              ({"env": {"A": "1", "B": None, "C": "3"}, "kv_type": None}, {"env": {"B": None, "C": "3"}, "kv_type": None})):
            patch = {"strata_nemochonk": section}
            with self.subTest(patch=section):
                found = config.unheld_patch(self.CONFIG, patch)
                self.assertEqual(found, left and {"strata_nemochonk": left})
                self.assertIsNone(config.unheld_patch(config.patch_config(self.CONFIG, found or {}), patch))  # once it is laid, the configuration holds the patch
        self.assertEqual([config.unheld_patch(self.CONFIG, nothing) for nothing in (None, {})], [None, None])

    def test_the_keys_a_patch_may_change_are_the_configurations(self):
        """Every one is a key of its section, and the patch of one engine's section is given back for that engine alone."""
        known = config.defaults()
        for engine in engines.from_config(known):
            path = config.section_of(engine)
            keys = config.PATCHABLE.get(path[0], ())
            section = known
            for key in path:
                section = section[key]
            self.assertLessEqual(set(keys), set(section), engine)
            for key in keys:
                patch = {key: section[key]}
                laid = {path[0]: patch} if len(path) == 1 else {path[0]: {path[1]: patch}}
                with self.subTest(engine=engine, key=key):
                    self.assertEqual(config.engine_patch(engine, laid), patch)
                    with self.assertRaisesRegex(config.ConfigError, "it is the configuration of another engine"):
                        config.engine_patch("strata" if engine != "strata" else "llama-hip", laid)
        self.assertEqual(config.engine_patch("strata", None), {})


class JsonStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "sub", "doc.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip_and_atomic_write(self):
        store = JsonStore(self.path, 1, {"items": []})
        self.assertEqual(store.read(), {"schema_version": 1, "items": []})
        with store.update() as data:
            data["items"].append(1)
        self.assertEqual(store.read()["items"], [1])
        leftovers = [n for n in os.listdir(os.path.dirname(self.path)) if n.startswith(".tmp-")]
        self.assertEqual(leftovers, [])

    def test_failed_update_writes_nothing(self):
        store = JsonStore(self.path, 1, {"items": []})
        with self.assertRaises(RuntimeError), store.update() as data:
            data["items"].append(1)
            raise RuntimeError("stop")
        self.assertEqual(store.read()["items"], [])

    def test_schema_version_is_checked(self):
        os.makedirs(os.path.dirname(self.path))
        with open(self.path, "w") as stream:
            json.dump({"schema_version": 2, "items": []}, stream)
        with self.assertRaises(StoreError):
            JsonStore(self.path, 1, {"items": []}).read()


if __name__ == "__main__":
    unittest.main()
