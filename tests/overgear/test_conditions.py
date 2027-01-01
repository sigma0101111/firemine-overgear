"""Tests of `overgear.conditions`: what an arm ran under, what this PC is like now, and when the difference is enough. The mount table, sysfs, the lab and the builds are made by hand in a temporary directory."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from overgear import conditions, cookbook, fsio, paths

GIB, MIB = 2**30, 2**20
MOUNTS = """22 1 0:33 /@ / rw,noatime shared:1 - btrfs /dev/nvme1n1p2 rw,subvol=/@
57 22 0:33 /@home /home rw,noatime shared:153 - btrfs /dev/nvme1n1p2 rw,subvol=/@home
58 57 8:1 / /home/me/my\\040models rw shared:2 - ext4 /dev/sda1 rw
61 57 8:1 / /home/me/modelli\\040più rw shared:2 - ext4 /dev/sda1 rw
59 22 0:40 / /tmp rw shared:3 - tmpfs tmpfs rw
60 22 253:0 / /safe rw shared:4 - ext4 /dev/mapper/safe rw
"""
STAMP = {"pin": "a" * 40, "patches": "b" * 64}


def record(**facts) -> dict:
    """The `arm.json` of an arm that ran."""
    return {"name": "base1", "engine": "llama-vulkan", "variant": None, "started": "2026-12-28T10:00:00+01:00", "env_set": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}, "build_stamp": {**STAMP, "since": "x"}, "model_disk": "FAST 2TB",
            "warm_s": 30.0, "memory_start": {"mem_available": 54 * GIB, "swap_used": 0}, "vram_before": 400 * MIB, **facts}


class DiskTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.write("proc/self/mountinfo", MOUNTS)
        for disk, part, model in (("nvme1n1", "nvme1n1p2", "FAST 2TB   \n"), ("sda", "sda1", "SLOW 1TB\n")):
            self.write("sys/devices/%s/device/model" % disk, model)
            self.write("sys/devices/%s/%s/partition" % (disk, part), "1\n")
            os.makedirs(os.path.join(self.root, "sys/class/block"), exist_ok=True)
            for name, target in ((disk, disk), (part, "%s/%s" % (disk, part))):
                os.symlink(os.path.join(self.root, "sys/devices", target), os.path.join(self.root, "sys/class/block", name))

    def write(self, name: str, text: str) -> None:
        path = os.path.join(self.root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fsio.write_text(path, text)

    def test_the_disk_is_that_of_the_deepest_mount_that_holds_the_file(self):
        for path, disk in (("/home/me/m.gguf", "FAST 2TB"), ("/home/me/my models/m.gguf", "SLOW 1TB"), ("/home/me/modelli più/m.gguf", "SLOW 1TB"), ("/home/me/my modelsX/m.gguf", "FAST 2TB"), ("/opt/m.gguf", "FAST 2TB"), ("/tmp/m.gguf", None), ("/safe/m.gguf", None)):
            with self.subTest(path=path):
                self.assertEqual(conditions.disk_of(path, self.root), disk)

    def test_a_machine_that_does_not_say_it_has_no_disk(self):
        os.unlink(os.path.join(self.root, "proc/self/mountinfo"))
        self.assertIsNone(conditions.disk_of("/home/me/m.gguf", self.root))


class ArmsTest(unittest.TestCase):
    def test_the_conditions_are_those_that_matter_where_the_weights_are(self):
        whole = {"disk": "FAST 2TB", "disk_gb_s": 7.0, "ram_free_gib": 54, "card_taken_mib": 400, "copy_queue": "universal", "build": STAMP}
        self.assertEqual(conditions.of_arms([record()], "disk", 210 * 10**9), whole)
        self.assertEqual(conditions.of_arms([record()], "ram", 46 * 10**9), {name: whole[name] for name in ("ram_free_gib", "card_taken_mib", "copy_queue", "build")})
        self.assertEqual(conditions.of_arms([record()], "vram", 18 * 10**9), {name: whole[name] for name in ("copy_queue", "build")})

    def test_several_arms_give_the_middle_and_what_most_of_them_say_and_one_build_or_none(self):
        ran = [record(), record(memory_start={"mem_available": 30 * GIB}, model_disk=None, vram_before=100 * MIB), record(env_set={}, memory_start={"mem_available": 50 * GIB}), record(started=None, warm_s=1.0, engine="llama-hip")]
        self.assertEqual(conditions.of_arms(ran, "disk", 210 * 10**9), {"disk": "FAST 2TB", "disk_gb_s": 7.0, "ram_free_gib": 50, "card_taken_mib": 400, "copy_queue": "universal", "build": STAMP})
        for other in ({"build_stamp": None}, {"build_stamp": {**STAMP, "pin": "c" * 40}}):
            self.assertEqual(conditions.of_arms([record(), record(**other)], "vram", 1), {"copy_queue": "universal"})
        self.assertEqual(conditions.of_arms([record(), record(variant="c1", build_stamp=None)], "vram", 1)["build"], STAMP)  # the arm of a variant says nothing of the launcher's build

    def test_what_a_record_does_not_say_is_not_there(self):
        self.assertEqual(conditions.of_arms([{"started": "2026-12-10T10:00:00+01:00", "engine": "strata-q4"}], "disk", 1), {})
        self.assertEqual(conditions.of_arms([], "ram", 1), {})


class NowTest(unittest.TestCase):
    """This PC as the next arm of a campaign would meet it."""

    INTAKE = {"slug": "mine", "sizes": {"weights_bytes": 210 * 10**9}, "model": {"path": "/m/model.gguf", "arch": "a"}, "engines": {"llama-vulkan": {"config": {"no_repack": True}}, "llama-hip": {"config": {"cpu_moe_layers": 3}}}}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for patch in (mock.patch.dict(os.environ, {"XDG_CACHE_HOME": tmp.name}), mock.patch.object(conditions, "disk_of", return_value="NEW 4TB"), mock.patch.object(cookbook, "build_of", return_value={"family": "llama", **STAMP})):
            patch.start()
            self.addCleanup(patch.stop)
        self.config = {"llama": {"llama-vulkan": {"env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}}, "llama-hip": {}}}
        self.made = 0

    def arm(self, where: str, **facts) -> None:
        """An arm of the lab, newer than the ones before."""
        path = os.path.join(paths.campaign_root(), where, "arm.json")
        os.makedirs(os.path.dirname(path))
        fsio.write_json(path, record(**facts))
        self.made += 1
        os.utime(path, (1000 + self.made, 1000 + self.made))

    def now(self, engine: str = "llama-vulkan") -> dict:
        return conditions.now(self.config, self.INTAKE, engine)

    def test_the_disk_the_queue_and_the_build_are_read_and_the_room_is_that_of_the_newest_arms(self):
        self.assertEqual(self.now(), {"disk": "NEW 4TB", "copy_queue": "universal", "build": STAMP})  # nothing ran yet
        self.arm("mine/series/s1/arms/base1", warm_s=420.0)
        for number, free in enumerate((20, 20, 20, 50, 54, 55, 30, 56)):
            self.arm("other/series/s%d/arms/base1" % number, memory_start={"mem_available": free * GIB}, warm_s=1.0)
        self.arm("other/explore/e1", started=None, memory_start={"mem_available": GIB})  # it was refused: it ran under nothing
        self.assertEqual(self.now(), {"disk": "NEW 4TB", "disk_gb_s": 0.5, "ram_free_gib": 54, "card_taken_mib": 400, "copy_queue": "universal", "build": STAMP})
        self.config["llama"]["llama-vulkan"]["env"] = {}
        self.assertEqual(self.now()["copy_queue"], "compute")
        self.assertEqual(self.now("llama-hip"), {"ram_free_gib": 54, "card_taken_mib": 400, "build": STAMP})
        self.assertEqual(self.now("strata"), {})  # the intake has no row for it

    def test_a_round_has_the_conditions_of_its_own_arms(self):
        self.arm("mine/series/improve-r1-pair/arms/base1", memory_start={"mem_available": 40 * GIB})
        self.arm("mine/explore/improve-r1-e1", memory_start={"mem_available": 42 * GIB})
        self.arm("mine/explore/improve-r11-e1")
        self.assertEqual(conditions.of_round(self.INTAKE, "llama-vulkan", 1)["ram_free_gib"], 41)
        self.assertEqual(conditions.of_round(self.INTAKE, "llama-vulkan", 2), {})


class ChangedTest(unittest.TestCase):
    def test_what_is_enough(self):
        for name, then, near, far in (("disk", "A", "A", "B"), ("disk_gb_s", 3.5, 6.9, 7.0), ("disk_gb_s", 7.0, 3.6, 3.5), ("ram_free_gib", 46, 53, 54), ("card_taken_mib", 1058, 35, 34), ("copy_queue", "compute", "compute", "universal"),
                                      ("build", STAMP, dict(STAMP), {**STAMP, "pin": "c" * 40})):
            with self.subTest(name=name, far=far):
                self.assertEqual(conditions.changed({name: then}, {name: near}), {})
                self.assertEqual(conditions.changed({name: then}, {name: far}), {name: (then, far)})
        self.assertEqual(conditions.changed({"ram_free_gib": 54, "card_taken_mib": 30}, {"ram_free_gib": 30, "card_taken_mib": 1058}), {})  # with less room, what gave nothing gives no more

    def test_what_is_not_known_on_both_sides_did_not_change(self):
        self.assertEqual(conditions.changed({"disk": "A"}, {"copy_queue": "compute"}), {})

    def test_five_other_patches_are_another_engine_and_fewer_are_not(self):
        sets = {"1" * 64: {"0001.patch": "a", "0002.patch": "b"}, "2" * 64: {"0001.patch": "z", "0003.patch": "c", "0004.patch": "d"}, "3" * 64: {"0001.patch": "z", "0003.patch": "c", "0004.patch": "d", "0005.patch": "e"}}
        with mock.patch.object(cookbook, "_stamp_patches", side_effect=lambda stamp: sets.get(stamp["patches"])):
            self.addCleanup(conditions._patches_apart.cache_clear)
            for other, enough in (("2" * 64, False), ("3" * 64, True), ("4" * 64, False)):  # one changed, one gone, two and three new; a build that the history does not have
                with self.subTest(other=other[0]):
                    found = conditions.changed({"build": {**STAMP, "patches": "1" * 64}}, {"build": {**STAMP, "patches": other}})
                    self.assertEqual(conditions.difference(found), "5 patches of the engine are new, gone or others" if enough else "")

    def test_the_words(self):
        self.assertEqual(conditions.text({"disk": "FAST 2TB", "disk_gb_s": 7.0, "ram_free_gib": 54, "card_taken_mib": 400, "copy_queue": "universal", "build": STAMP}),
                         "disk FAST 2TB, 7.0 GB/s from the disk, 54 GiB of RAM free, 400 MiB of the card taken, universal queue, engine at pin aaaaaaaaaaaa with the patches bbbbbbbbbbbb")
        self.assertEqual(conditions.difference({"copy_queue": ("compute", "universal"), "ram_free_gib": (40, 54)}), "compute queue then, universal queue now; 40 GiB of RAM free then, 54 GiB of RAM free now")


if __name__ == "__main__":
    unittest.main()
