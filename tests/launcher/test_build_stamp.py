"""firemine/build_stamp.py: what a build was made from, as the build scripts write it beside the build and the cookbook reads it."""

import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from unittest import mock

from firemine import build_stamp

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS = os.path.join(REPO, "scripts")
PIN = "a1" * 20
OLD, NOW = "2026-12-01T08:00:00+01:00", "2026-12-18T10:00:00+01:00"
# (build script, patch directory) of the six builds, as the scripts pass them.
BUILDS = (("build-llama.sh", "llama-patches"), ("build-llama-next.sh", "llama-next-patches"), ("build-llama-fm.sh", "llama-fm-patches"),
          ("build-strata.sh", "strata-patches"), ("build-strata-q4.sh", "strata-q4-patches"), ("build-strata-nemochonk.sh", "strata-nemochonk-patches"))
SCRIPT = "#!/usr/bin/env bash\nset -e\n\n# a comment\nPIN=%s   # tag\nUPSTREAM=https://example.org/x.git\ncmake -S src -B out -DFLAG=ON\n" % PIN


def digest(patches: list) -> str:
    """The digest as the plan says it: each patch file's name and contents, in name order."""
    found = hashlib.sha256()
    for name, text in sorted(patches):
        found.update(name.encode() + b"\0" + text + b"\0")
    return found.hexdigest()


def script_digest(text: str) -> str:
    """The digest of a build script's code: its lines without the blank ones, the comment ones and the `PIN=` line."""
    kept = [line for line in text.split("\n") if line.strip() and not line.lstrip().startswith("#") and not re.match(r"PIN=", line)]
    return hashlib.sha256(("\n".join(kept) + "\n").encode("utf-8")).hexdigest()


class StampBase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.script = os.path.join(self.dir, "build-x.sh")
        self.patches = os.path.join(self.dir, "x-patches")
        self.build = os.path.join(self.dir, "build-x", "vulkan")
        self.bin = os.path.join(self.dir, "tools")
        for directory in (self.patches, os.path.join(self.build, "bin"), self.bin):
            os.makedirs(directory)
        self.write_script(SCRIPT)
        for name in ("llama-server", "libllama.so", "CMakeCache.txt"):
            self.touch(os.path.join(self.build, "bin" if name != "CMakeCache.txt" else "", name), 1000.0)
        self.tool("cmake", "cmake version 3.31.0")
        self.tool("ninja", "1.12.1")
        patcher = mock.patch.dict(os.environ, {"PATH": self.bin + os.pathsep + "/usr/bin"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_script(self, text: str) -> None:
        with open(self.script, "w", encoding="utf-8") as handle:
            handle.write(text)

    def patch(self, name: str, text: bytes) -> None:
        with open(os.path.join(self.patches, name), "wb") as handle:
            handle.write(text)

    def touch(self, path: str, when: float) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("x")
        os.utime(path, (when, when))
        return path

    def tool(self, name: str, text: str, code: int = 0) -> str:
        path = os.path.join(self.bin, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\n%sexit %d\n" % ("echo '%s'\necho 'a second line'\n" % text if text else "", code))  # a tool with no text prints nothing
        os.chmod(path, 0o755)
        return path

    def made(self, **kwargs) -> dict:
        return build_stamp.stamp(self.script, self.patches, self.build, kwargs.pop("tools", ("cmake", "ninja")), now=kwargs.pop("now", NOW))

    def stamped(self, at: float = 2000.0, **kwargs) -> dict:
        """The stamp of the build directory as the last build left it, written at `at` (the files of the build are older: 1000)."""
        found = build_stamp.stamp(self.script, self.patches, None, kwargs.pop("tools", ("cmake", "ninja")), now=kwargs.pop("now", OLD))
        path = os.path.join(self.build, "build-stamp.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({**found, **kwargs}, handle)
        os.utime(path, (at, at))
        return found


class StampTest(StampBase):
    def test_the_stamp_is_the_pin_the_patches_the_script_the_tools_and_when_that_build_began(self):
        self.patch("0002-b.patch", b"second\n")
        self.patch("0001-a.patch", b"first\n")
        self.patch("README.md", b"not a patch\n")
        found = self.made()
        self.assertEqual(found, {"pin": PIN, "patches": digest([("0001-a.patch", b"first\n"), ("0002-b.patch", b"second\n")]), "script": script_digest(SCRIPT),
                                 "tools": {"cmake": "cmake version 3.31.0", "ninja": "1.12.1"}, "since": NOW})
        self.assertEqual(list(found), ["pin", "patches", "script", "tools", "since"])

    def test_without_a_time_given_it_is_now_with_the_offset_of_the_machine(self):
        found = build_stamp.stamp(self.script, self.patches)
        self.assertEqual(datetime.fromisoformat(found["since"]).utcoffset(), datetime.now().astimezone().utcoffset())
        self.assertLess(abs((datetime.now().astimezone() - datetime.fromisoformat(found["since"])).total_seconds()), 60)
        self.assertNotIn(".", found["since"], "whole seconds")
        self.assertEqual(found["tools"], {})

    def test_a_changed_renamed_or_added_patch_changes_the_digest(self):
        self.patch("0001-a.patch", b"first\n")
        seen = [self.made()["patches"]]
        self.patch("0001-a.patch", b"first, changed\n")
        seen.append(self.made()["patches"])
        os.rename(os.path.join(self.patches, "0001-a.patch"), os.path.join(self.patches, "0001-z.patch"))
        seen.append(self.made()["patches"])
        self.patch("0002-b.patch", b"second\n")
        seen.append(self.made()["patches"])
        self.assertEqual(len(set(seen)), 4)

    def test_a_directory_with_no_patch_has_the_digest_of_nothing(self):
        self.patch("README.md", b"only this\n")
        self.assertEqual(self.made()["patches"], hashlib.sha256().hexdigest())

    def test_the_pin_is_the_one_line_that_is_one(self):
        self.write_script("# PIN=%s in a comment\n  PIN=%s\nPIN=%s   # tag\n" % ("b" * 40, "c" * 40, PIN))
        self.assertEqual(self.made()["pin"], PIN)

    def test_what_cannot_be_read_is_a_stamp_error_that_says_so(self):
        self.write_script("no pin here\n")
        with self.assertRaisesRegex(build_stamp.StampError, "PIN="):
            self.made()
        with self.assertRaisesRegex(build_stamp.StampError, "build-nothing.sh"):
            build_stamp.stamp(os.path.join(self.dir, "build-nothing.sh"), self.patches)
        self.write_script("PIN=%s\n" % PIN)
        with self.assertRaisesRegex(build_stamp.StampError, "no-patches"):
            build_stamp.stamp(self.script, os.path.join(self.dir, "no-patches"))


class ScriptDigestTest(StampBase):
    """The digest of the script says when the way the engine is built changed (a flag, a target, a header rule), not when its text was only talked about."""

    def digest(self, text: str) -> str:
        self.write_script(text)
        return self.made()["script"]

    def test_it_is_the_digest_of_the_code_without_the_pin_the_comments_and_the_blank_lines(self):
        self.assertEqual(self.digest(SCRIPT), script_digest(SCRIPT))
        self.assertEqual(self.digest(SCRIPT.replace(PIN, "f" * 40).replace("# tag", "# another tag").replace("# a comment", "# talk\n# more talk\n\n")), script_digest(SCRIPT))

    def test_a_change_of_a_flag_a_target_or_a_line_of_code_changes_it(self):
        base = self.digest(SCRIPT)
        for changed in (SCRIPT.replace("-DFLAG=ON", "-DFLAG=OFF"), SCRIPT + "echo more\n", SCRIPT.replace("cmake -S src", "cmake -G Ninja -S src"), SCRIPT.replace("UPSTREAM=https", "UPSTREAM=http")):
            with self.subTest(changed=changed[-40:]):
                self.assertNotEqual(self.digest(changed), base)

    def test_an_indented_pin_line_is_code(self):
        self.assertNotEqual(self.digest(SCRIPT + "  PIN=%s\n" % PIN), self.digest(SCRIPT))


class ToolsTest(StampBase):
    """The versions of the compilers and tools the script uses, read the way the script finds them: on the path, or at the path it names. A tool that is missing is recorded as
    missing and does not fail the build."""

    def test_the_version_is_the_first_line_of_what_the_tool_prints(self):
        self.tool("glslc", "shaderc v2025.4 v2025.4")
        self.assertEqual(self.made(tools=("glslc",))["tools"], {"glslc": "shaderc v2025.4 v2025.4"})

    def test_a_tool_that_is_not_there_is_missing_and_the_stamp_is_made_all_the_same(self):
        self.assertEqual(self.made(tools=("cmake", "no-such-tool"))["tools"], {"cmake": "cmake version 3.31.0", "no-such-tool": "missing"})

    def test_a_tool_at_a_path_is_read_there_and_a_path_that_names_nothing_is_missing(self):
        elsewhere = self.tool("clang++", "AMD clang version 20.0")
        os.rename(elsewhere, os.path.join(self.dir, "hip-clang"))
        found = self.made(tools=("hipcxx=" + os.path.join(self.dir, "hip-clang"), "other=" + os.path.join(self.dir, "none"), "empty="))["tools"]
        self.assertEqual(found, {"empty": "missing", "hipcxx": "AMD clang version 20.0", "other": "missing"})

    def test_a_tool_that_cannot_say_its_version_is_unreadable_and_does_not_fail(self):
        self.tool("odd", "", code=1)
        self.tool("silent", "")
        broken = os.path.join(self.bin, "broken")
        with open(broken, "w", encoding="utf-8") as handle:
            handle.write("#!/nonexistent/interpreter\n")
        os.chmod(broken, 0o755)
        found = self.made(tools=("odd", "silent", "broken"))["tools"]
        self.assertEqual(found, {"broken": "unreadable", "odd": "unreadable", "silent": "unreadable"})

    def test_the_tools_are_sorted_by_name_whatever_the_order_asked(self):
        self.assertEqual(list(self.made(tools=("ninja", "cmake"))["tools"]), ["cmake", "ninja"])


class SinceTest(StampBase):
    """`since` is the time that content began: kept by a build of the same content, as long as the stamp it is carried from was still true."""

    def test_a_build_with_the_content_of_the_stamp_there_keeps_the_time_that_content_began(self):
        """A rebuild that gives the same pin, the same patches, the same script and the same tools is the same engine: campaigns measured since then stay known."""
        self.patch("0001-a.patch", b"first\n")
        self.stamped()
        self.assertEqual(self.made()["since"], OLD)

    def test_another_pin_or_other_patches_begin_again(self):
        self.patch("0001-a.patch", b"first\n")
        self.stamped()
        self.patch("0001-a.patch", b"first, changed\n")
        self.assertEqual(self.made()["since"], NOW)
        self.patch("0001-a.patch", b"first\n")
        self.assertEqual(self.made()["since"], OLD)
        self.write_script(SCRIPT.replace(PIN, "c" * 40))
        self.assertEqual(self.made()["since"], NOW)

    def test_a_change_of_the_build_scripts_flags_begins_again_and_a_change_of_its_comments_does_not(self):
        self.stamped()
        self.write_script(SCRIPT.replace("-DFLAG=ON", "-DFLAG=OFF"))
        self.assertEqual(self.made()["since"], NOW)
        self.write_script(SCRIPT.replace("# a comment", "# a talk about the build"))
        self.assertEqual(self.made()["since"], OLD)

    def test_a_change_of_a_compiler_begins_again(self):
        self.stamped()
        self.assertEqual(self.made()["since"], OLD)
        self.tool("cmake", "cmake version 4.0.0")
        self.assertEqual(self.made()["since"], NOW)
        self.tool("cmake", "cmake version 3.31.0")
        self.assertEqual(self.made()["since"], OLD)

    def test_a_tool_that_was_missing_and_is_there_or_the_other_way_begins_again(self):
        self.stamped(tools=("cmake", "glslc"))
        self.assertEqual(self.made(tools=("cmake", "glslc"))["since"], OLD)  # missing then, missing now: the same
        self.tool("glslc", "shaderc v1")
        self.assertEqual(self.made(tools=("cmake", "glslc"))["since"], NOW)

    def test_another_set_of_tools_begins_again(self):
        self.stamped()
        self.assertEqual(self.made(tools=("cmake",))["since"], NOW)

    def test_a_stamp_that_was_not_true_any_more_carries_nothing(self):
        """A build by hand made a file of the build newer than the stamp: the stamp is of the build before, and the content it names may not be the one that is on the disk."""
        self.stamped()
        self.assertEqual(self.made()["since"], OLD)
        for where in (("bin", "libllama.so"), ("bin", "llama-server"), ("CMakeCache.txt",), ("bin", "deep", "er", "libggml.so"), ("CMakeFiles", "x.o")):
            with self.subTest(where=where):
                path = self.touch(os.path.join(self.build, *where), 3000.0)
                self.assertEqual(self.made()["since"], NOW, "a file newer than the stamp")
                os.utime(path, (1000.0, 1000.0))
                self.assertEqual(self.made()["since"], OLD)

    def test_a_file_of_the_same_second_as_the_stamp_is_not_newer(self):
        self.stamped(at=2000.0)
        self.touch(os.path.join(self.build, "bin", "libggml.so"), 2000.0)
        self.assertEqual(self.made()["since"], OLD)

    def test_the_stamp_itself_and_the_file_it_is_written_through_are_not_files_of_the_build(self):
        self.stamped()
        self.touch(os.path.join(self.build, "build-stamp.json.new"), 5000.0)
        self.assertEqual(self.made()["since"], OLD)

    def test_a_stamp_that_is_not_there_or_is_not_one_begins_again(self):
        self.assertEqual(self.made()["since"], NOW)  # no stamp
        path = os.path.join(self.build, "build-stamp.json")
        found = self.stamped()
        for text in ("not json", "[]", json.dumps({"pin": PIN}), json.dumps({**found, "since": "yesterday"}), json.dumps({**found, "since": "2026-12-01T08:00:00"}),
                     json.dumps({k: v for k, v in found.items() if k not in ("script", "tools")}), json.dumps({**found, "tools": "cmake"}), "\xff\xfe"):
            with self.subTest(text=text[:50]):
                with open(path, "wb") as handle:
                    handle.write(text.encode("latin-1"))
                os.utime(path, (2000.0, 2000.0))
                self.assertEqual(self.made()["since"], NOW)

    def test_a_build_directory_that_is_not_there_begins_again(self):
        self.assertEqual(build_stamp.stamp(self.script, self.patches, os.path.join(self.dir, "no-build"), now=NOW)["since"], NOW)
        self.assertEqual(build_stamp.stamp(self.script, self.patches, None, now=NOW)["since"], NOW)


class CommandTest(StampBase):
    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = build_stamp.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_the_command_prints_the_stamp_as_json(self):
        self.patch("0001-a.patch", b"first\n")
        code, out, err = self.run_main(self.script, self.patches, self.build, "--tool", "cmake", "--tool", "ninja")
        self.assertEqual((code, err), (0, ""))
        found = json.loads(out)
        self.assertEqual({key: found[key] for key in ("pin", "patches", "script", "tools")}, {"pin": PIN, "patches": digest([("0001-a.patch", b"first\n")]),
                                                                                            "script": script_digest(SCRIPT), "tools": {"cmake": "cmake version 3.31.0", "ninja": "1.12.1"}})
        self.assertIn("since", found)
        self.assertTrue(out.endswith("\n"))

    def test_the_build_directory_and_the_tools_are_optional(self):
        code, out, _ = self.run_main(self.script, self.patches)
        self.assertEqual((code, json.loads(out)["tools"]), (0, {}))

    def test_the_stamp_there_in_the_build_directory_is_the_previous_one(self):
        self.stamped()
        code, out, _ = self.run_main(self.script, self.patches, self.build, "--tool", "cmake", "--tool", "ninja")
        self.assertEqual((code, json.loads(out)["since"]), (0, OLD))

    def test_a_tool_with_a_path(self):
        code, out, _ = self.run_main(self.script, self.patches, self.build, "--tool", "hipcxx=" + os.path.join(self.bin, "cmake"))
        self.assertEqual((code, json.loads(out)["tools"]), (0, {"hipcxx": "cmake version 3.31.0"}))

    def test_the_command_says_what_is_wrong_in_one_line_and_exits_1(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(build_stamp.main([os.path.join(self.dir, "nothing.sh"), self.patches]), 1)
        self.assertEqual(out.getvalue(), "")
        self.assertRegex(err.getvalue(), r"^build_stamp: .*nothing\.sh.*\n$")

    def test_a_mistake_in_the_command_line_exits_2(self):
        for arguments in ((), (self.script,), (self.script, self.patches, self.build, "stray"), (self.script, self.patches, self.build, "--tool"), (self.script, self.patches, "--other")):
            with self.subTest(arguments=arguments):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(build_stamp.main(list(arguments)), 2)
                self.assertIn("usage", err.getvalue())

    def test_the_command_runs_as_a_module(self):
        self.patch("0001-a.patch", b"first\n")
        done = subprocess.run([sys.executable, "-m", "firemine.build_stamp", self.script, self.patches, self.build, "--tool", "cmake"], cwd=REPO, capture_output=True, text=True,
                              timeout=60, env={**os.environ, "PATH": self.bin + os.pathsep + "/usr/bin"})
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        found = json.loads(done.stdout)
        self.assertEqual((found["pin"], found["tools"]), (PIN, {"cmake": "cmake version 3.31.0"}))


class RealBuildsTest(unittest.TestCase):
    """The six build scripts of the repository with their patch directories: the pin each one builds, the digest of what it applies and of its own code."""

    def test_each_script_has_a_stamp_that_names_its_pin_its_patches_and_its_code(self):
        for script, patches in BUILDS:
            with self.subTest(script=script):
                found = build_stamp.stamp(os.path.join(SCRIPTS, script), os.path.join(SCRIPTS, patches), now=NOW)
                self.assertEqual(found.pop("since"), NOW)
                with open(os.path.join(SCRIPTS, script), encoding="utf-8") as handle:
                    text = handle.read()
                self.assertEqual(found["pin"], re.search(r"(?m)^PIN=([0-9a-f]{40})", text).group(1))
                self.assertEqual(found["script"], script_digest(text))
                names = sorted(name for name in os.listdir(os.path.join(SCRIPTS, patches)) if name.endswith(".patch"))
                listed = []
                for name in names:
                    with open(os.path.join(SCRIPTS, patches, name), "rb") as handle:
                        listed.append((name, handle.read()))
                self.assertEqual(found["patches"], digest(listed))

    def test_a_pin_bump_of_a_script_does_not_change_its_code_digest(self):
        """overgear's bump rewrites the `PIN=` line and its comments as a routine step: the code digest is of what it does not touch."""
        for script, _ in BUILDS:
            with self.subTest(script=script):
                with open(os.path.join(SCRIPTS, script), encoding="utf-8") as handle:
                    text = handle.read()
                bumped = re.sub(r"(?m)^PIN=[0-9a-f]{40}.*$", "PIN=" + "9" * 40 + "   # a newer one", text)
                self.assertNotEqual(bumped, text)
                self.assertEqual(script_digest(bumped), script_digest(text))


if __name__ == "__main__":
    unittest.main()
