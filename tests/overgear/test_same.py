"""overgear.same: does a changed strata-nemochonk engine compute the distributions of the engine it replaces, before a speed is read.

Nothing real runs. The two engines are executables that run tests/overgear/fake_nemochonk.py (its one-shot mode with `--dump-list`), each with an environment of its own (a shift of its decode or of
its read, a noise of another seed, an option it does not have), and the new binary is a variant, `nc-v1`, that `variants.load` is made to answer for. The campaign, the fake machine and the matrix are
those of test_ncnumerics.py, the base series and the stand-in of the timed arm those of test_explore.py. No GPU, no model and no real launcher is touched."""
import contextlib
import io
import json
import os
import sys
import unittest
from unittest import mock

from overgear import arms, cli, explore, fsio, ncnumerics, rules, same, series, seriesresult, variants
from tests.overgear import fake_nemochonk
from tests.overgear.documents import doc, flat, section
from tests.overgear.test_explore import around, made_up
from tests.overgear.test_ncnumerics import CONTEXT, FAKE_NC, NcBase, continuation, prompt_ids
from tests.overgear.test_numerics import slurp
from tests.overgear.test_series import read_json

READ, DECODE = ncnumerics.READ, ncnumerics.DECODE
VARIANT = "nc-v1"


class SameBase(NcBase):
    """A campaign whose base runs the fake engine as it is and whose explored arm runs the variant `nc-v1`: another executable of the fake engine, with the environment that a test gives it."""

    def setUp(self):
        super().setUp()
        for name, value in (("SHORT_IDS", 8), ("SHORT_FORCED", 28), ("LONG_SPARSE", 60)):
            self.patch(same, name, value)
        self.frozen = rules.resolve({})
        self.variant_exe = {VARIANT: self.engine("strata-nemochonk-new")}
        patch = mock.patch.object(variants, "load", side_effect=self.load_variant)
        patch.start()
        self.addCleanup(patch.stop)
        self.against = same.Against()

    # the engines
    def engine(self, name: str, **env: str) -> str:
        """An executable `name` that runs the fake engine with `env` in its environment: another file than any other, so another identity."""
        path = os.path.join(self.work, name)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write("#!/bin/sh\n# %s %s\n%sexec '%s' '%s' \"$@\"\n" % (name, sorted(env), "".join("export %s='%s'\n" % item for item in env.items()), sys.executable, FAKE_NC))
        os.chmod(path, 0o755)
        return path

    def load_variant(self, variant_id: str) -> dict:
        if variant_id not in self.variant_exe:
            raise variants.VariantError("no variant %s" % variant_id)
        return {"id": variant_id, "family": "strata-nemochonk", "flavour": None, "tree": {"dest": self.nc_root},
                "binaries": {"exe": self.variant_exe[variant_id], "server": os.path.join(self.nc_root, "terminal", "serve", "server.py")}}

    def new_engine(self, **env: str) -> None:
        """The variant's engine as the fake engine with `env`."""
        self.variant_exe[VARIANT] = self.engine("strata-nemochonk-new", **env)

    def base_engine(self, **env: str) -> None:
        """The pinned engine, the base's, as the fake engine with `env`."""
        self.nc_exe = self.engine("strata-nemochonk", **env)
        self.cfg["strata_nemochonk"] = {**self.cfg["strata_nemochonk"], "exe": self.nc_exe}

    def new_spec(self, **fields) -> arms.ArmSpec:
        return self.spec(variant=VARIANT, **fields)

    # the check
    def verify(self, name: str = "x1", spec: arms.ArmSpec | None = None, against: same.Against | None = None, **kwargs):
        return same.verify(self.c, self.cfg, spec or self.new_spec(), against or self.against, self.frozen, name, root=self.root, note=self.notes.append, **kwargs)

    def starts(self) -> list:
        """The starts that the fake engine made, `(which engine, the names of the items, the call)`, in order: the directory of the dumps says which."""
        return [("new" if os.sep + "new" + os.sep in call["argv"][call["argv"].index("--dump-taps") + 1] else "base", [item[0] for item in call["items"]], call) for call in self.engine_calls()]

    def record_file(self, name: str = "x1") -> dict:
        return read_json(same.record_path(self.c, name))

    def intake(self, status: str) -> None:
        self.c.state["phases"]["intake"]["status"] = status
        self.c.save()


class VerdictTest(SameBase):
    def test_two_engines_that_compute_the_same_are_the_same_and_each_start_is_one_load_of_its_engine(self):
        record = self.verify()
        self.assertEqual(record["says"], "same", record["sentence"])
        starts = self.starts()
        self.assertEqual([which for which, _, _ in starts], ["base", "new"])
        base, new = starts[0][1], starts[1][1]
        self.assertEqual(len(base), 2 * len(new))  # the base's start has every item twice, the new engine's once
        self.assertEqual(base[:len(new)], new)  # the first copies are the new engine's items, in its order
        self.assertEqual(base[len(new):], [name.replace("-read", same.AGAIN + "-read").replace("-decode", same.AGAIN + "-decode") for name in new])  # `<prompt>-again-<path>`
        self.assertEqual(new, ["quick-read", "quick-decode", "u2-read", "u2-decode", "u5-read", "u5-decode", "long-read", "long-decode"])
        self.assertEqual(self.record_file(), json.loads(json.dumps(record)))
        self.assertEqual(sorted(record), sorted(same.RECORD_KEYS))
        self.assertEqual(sorted(os.listdir(os.path.dirname(same.record_path(self.c, "x1")))), ["SAME.json", "base", "new"])
        self.assertEqual([(each["path"], each["item"]) for each in record["rows"]][:2], [("read", "quick"), ("read", "u2")])
        self.assertTrue(all(each["class"] == "within" for each in record["rows"]))

    def test_the_two_engines_are_started_as_ncnumerics_starts_one_and_the_base_is_given_the_new_arms_options(self):
        self.extra("--promote", "5", "--expert-heat", "128")
        record = self.verify()
        base, new = [call["argv"] for _, _, call in self.starts()]
        for argv in (base, new):
            given = dict(zip(argv[0::2], argv[1::2]))
            self.assertEqual((given["--expert-profile"], given["--mtp"], given["--mtp-depth"], given["--mtp-adaptive"], given["--promote"], given["--expert-heat"]), ("off", "1", "3", "0", "5", "128"))
            self.assertIn("--dump-list", given)
        for call in (call for _, _, call in self.starts()):
            self.assertEqual((call["hip"], call["oom"]), ("0", 1000))
        self.assertEqual(record["argv"]["base"][0], self.nc_exe)
        self.assertEqual(record["argv"]["new"][0], self.variant_exe[VARIANT])
        self.assertEqual(record["argv"]["base"][1:], record["argv"]["new"][1:])
        self.assertEqual((record["base"]["variant"], record["new"]["variant"]), (None, VARIANT))
        self.assertNotEqual(record["base"]["identity"], record["new"]["identity"])
        self.assertEqual(record["left_out"], [])

    def test_engines_that_repeat_themselves_only_to_a_noise_are_the_same_and_the_floor_is_that_noise(self):
        self.base_engine(FAKE_NC_NOISE="0.2")
        self.new_engine(FAKE_NC_NOISE="0.2", FAKE_NC_SEED="new")  # of another seed: the same noise as the base's own repetition, not the base's rows
        record = self.verify()
        self.assertEqual(record["says"], "same", record["sentence"])
        for path in (READ, DECODE):
            found = record["figures"][path]
            self.assertGreater(found["floor"]["mean"], 0.01)  # the base is not the same as itself: that is the floor
            self.assertGreater(found["new"]["mean"], 0.01)
            self.assertLess(found["new"]["mean"], 2 * found["floor"]["mean"])

    def test_a_decode_that_is_shifted_is_far_and_the_sentence_says_which_path_and_where_to_look(self):
        self.new_engine(FAKE_NC_SHIFT_DECODE="0.8")
        record = self.verify()
        self.assertEqual(record["says"], "far")
        self.assertEqual({path: found["class"] for path, found in record["figures"].items()}, {"read": "within", "decode": "degraded"})
        sentence = record["sentence"]
        self.assertTrue(sentence.startswith("far: the new engine does not compute the base's distributions: the read path is within: mean KL20 0.00000 against 0.00000"), sentence)
        self.assertIn("the decode path is degraded: mean KL20 0.0", sentence)
        self.assertIn("between the base's own two runs", sentence)
        self.assertIn("look at what only the decode path runs (the kernels of one token a step and of a verify window of the drafts", sentence)
        self.assertTrue(sentence.endswith("no speed is read"), sentence)
        self.assertEqual({row["path"] for row in record["rows"] if row["class"] != "within"}, {"decode"})
        self.assertEqual({row["path"] for row in record["worst"]}, {"read", "decode"})
        self.assertGreater(record["worst"][-1]["kl20"], 0.01)

    def test_a_read_that_is_shifted_is_far_too(self):
        self.new_engine(FAKE_NC_SHIFT_READ="0.8")
        record = self.verify()
        self.assertEqual(record["says"], "far")
        self.assertEqual({path: found["class"] for path, found in record["figures"].items()}, {"read": "degraded", "decode": "within"})
        self.assertIn("look at what only the read path runs (the chunked pass over a prompt)", record["sentence"])

    def test_both_paths_shifted_look_at_what_they_share(self):
        self.new_engine(FAKE_NC_SHIFT="0.8")
        record = self.verify()
        self.assertEqual(record["says"], "far")
        self.assertIn("look at what both paths share (the weights, the K/V cache, the attention, the experts)", record["sentence"])

    def test_a_long_item_alone_that_is_far_is_named_with_the_attention_past_2048_tokens(self):
        self.new_engine(FAKE_NC_SHIFT_LONG="8")
        record = self.verify()
        self.assertEqual(record["says"], "far", record["figures"])
        self.assertEqual([(row["item"], row["path"]) for row in record["rows"] if row["class"] != "within"], [("long", "decode")])
        self.assertIn("only the long item is not within there: look at the attention past 2,048 tokens and at the memory that grows past --kv-init", record["sentence"])

    def test_an_engine_worse_than_its_base_repeats_itself_and_not_degraded_is_unsure_and_the_numerics_come_before_any_adoption(self):
        self.base_engine(FAKE_NC_NOISE="0.3")
        self.new_engine(FAKE_NC_NOISE="0.37", FAKE_NC_SEED="s1")  # worse than the floor, and a mean KL20 within twice of it
        record = self.verify()
        self.assertEqual(record["says"], "unsure", record["sentence"])
        self.assertEqual({found["class"] for found in record["figures"].values()} - {"within"}, {"worse"})
        self.assertTrue(record["sentence"].startswith("unsure: the new engine is worse than the base's own repetition and not degraded: "), record["sentence"])
        self.assertTrue(record["sentence"].endswith("the numerics (ncnumerics) come before any adoption"), record["sentence"])

    def test_more_confident_flips_than_the_limit_makes_of_the_floor_is_worse_though_the_means_are_within(self):
        with mock.patch.object(same.ncnumerics, "long_limits", return_value={"mean": 1.0, "p95": 1.0, "top1": 0.0, "flips": -1}):
            self.new_engine(FAKE_NC_NOISE="0.01", FAKE_NC_SEED="new")
            self.base_engine(FAKE_NC_NOISE="0.01")
            record = self.verify()
        self.assertEqual(record["says"], "unsure")
        self.assertEqual({found["class"] for found in record["figures"].values()}, {"worse"})

    def test_the_words_of_a_verdict(self):
        within, worse, degraded = ({"class": word} for word in ("within", "worse", "degraded"))
        self.assertEqual(same.verdict_word({"read": within, "decode": within}), "same")
        self.assertEqual(same.verdict_word({"read": within, "decode": worse}), "unsure")
        self.assertEqual(same.verdict_word({"read": worse, "decode": degraded}), "far")
        self.assertEqual(same.verdict_word({"read": degraded, "decode": within}), "far")
        self.assertEqual(same.verdict_word(None), "unsure")  # no row was left to compare: nothing shows that it is the same

    def test_the_positions_that_the_bases_own_read_forces_are_left_out_of_every_figure(self):
        """A position that the base's read forces (its top token above `FORCED_ABOVE`) is the template's and not the engine's: counted in no figure, as `ncnumerics.own_rows` leaves them out."""
        with mock.patch.object(ncnumerics, "FORCED_ABOVE", 0.2):  # in the fake engine's distributions many positions have a top token over 0.2
            record = self.verify()
        self.assertLess(record["items"]["counted"], 104)
        self.assertEqual(sum(row["counted"] for row in record["rows"] if row["path"] == "read"), record["items"]["counted"])

    def test_no_position_left_to_compare_is_unsure_and_says_so(self):
        with mock.patch.object(ncnumerics, "FORCED_ABOVE", 0.0):
            record = self.verify()
        self.assertEqual((record["says"], record["figures"], record["items"]["counted"]), ("unsure", None, 0))
        self.assertIn("no position was left to compare", record["sentence"])


class OptionsTest(SameBase):
    def test_an_option_that_the_bases_help_does_not_name_is_left_out_for_its_engine_and_named_in_the_record(self):
        self.extra("--promote", "5", "--expert-heat", "128")
        self.base_engine(FAKE_NC_UNKNOWN="--promote,--mtp-adaptive")  # an older build
        record = self.verify()
        self.assertEqual(record["says"], "same", record["sentence"])
        (_, _, base), (_, _, new) = self.starts()
        self.assertNotIn("--promote", base["argv"])
        self.assertNotIn("--mtp-adaptive", base["argv"])
        self.assertIn("--expert-heat", base["argv"])
        self.assertEqual(new["argv"][new["argv"].index("--promote") + 1], "5")  # the new engine has all of them
        self.assertEqual(record["left_out"], ["--promote", "--mtp-adaptive"])
        self.assertIn("options that the base's engine does not name were left out for it: --promote, --mtp-adaptive", record["sentence"])
        self.assertNotIn("--promote", record["argv"]["base"])
        self.assertIn("--promote", record["argv"]["new"])

    def test_the_new_arms_k_v_type_is_both_engines_so_an_option_that_rounds_is_no_reason_to_fail(self):
        self.row_config["kv"] = "q8_0"  # the matrix's row gives the type
        record = self.verify(spec=self.new_spec())
        self.assertEqual(record["says"], "same", record["sentence"])
        for _, _, call in self.starts():
            self.assertEqual(call["argv"][call["argv"].index("--kv") + 1], "q8_0")

    def test_words_that_the_forced_decode_refuses_are_not_checked_and_the_sentence_says_which(self):
        self.extra("--lookup", "3")
        record = self.verify()
        self.assertEqual(record["says"], "not checked")
        self.assertTrue(record["sentence"].startswith("not checked: the arm's engine arguments hold --lookup: the engine's forced decode takes no n-gram lookup"), record["sentence"])
        self.assertEqual(self.starts(), [])


class NotCheckedTest(SameBase):
    def test_a_base_engine_without_dump_list_is_not_checked_in_one_sentence_and_no_engine_is_started(self):
        self.base_engine(FAKE_NC_NO_PATCH="1")
        record = self.verify()
        self.assertEqual(record["says"], "not checked")
        self.assertTrue(record["sentence"].startswith("not checked: the base's engine %s was built without --dump-list: its --help does not name it" % self.nc_exe), record["sentence"])
        self.assertIn("scripts/build-strata-nemochonk.sh", record["sentence"])
        self.assertEqual((self.starts(), record["figures"], record["key"]), ([], None, None))
        self.assertEqual(self.record_file()["says"], "not checked")  # written: the exploration's record says so

    def test_a_new_engine_without_dump_list_is_not_checked_either(self):
        self.new_engine(FAKE_NC_NO_PATCH="1")
        record = self.verify()
        self.assertEqual(record["says"], "not checked")
        self.assertIn("the new engine %s was built without --dump-list" % self.variant_exe[VARIANT], record["sentence"])
        self.assertEqual(self.starts(), [])

    def test_a_help_that_cannot_be_read_is_not_checked(self):
        with mock.patch.object(same.flags, "help_text", side_effect=same.flags.FlagsError("cannot run /x --help: no such file")):
            record = self.verify()
        self.assertEqual(record["says"], "not checked")
        self.assertIn("the --help of an engine cannot be read: cannot run /x --help: no such file", record["sentence"])

    def test_a_variant_that_cannot_be_loaded_is_not_checked(self):
        record = self.verify(spec=self.spec(variant="nc-gone"))
        self.assertEqual(record["says"], "not checked")
        self.assertIn("an engine of the pair cannot be planned", record["sentence"])
        self.assertIn("no variant nc-gone", record["sentence"])

    def test_a_not_checked_is_not_a_result_and_the_next_run_looks_again(self):
        self.base_engine(FAKE_NC_NO_PATCH="1")
        self.assertEqual(self.verify()["says"], "not checked")
        self.base_engine()  # built again with the patch
        self.assertEqual(self.verify()["says"], "same")
        self.assertEqual(self.record_file()["says"], "same")

    def test_an_arm_of_another_engine_and_an_arm_that_runs_the_bases_binary_have_nothing_to_check(self):
        for spec in (self.spec(), self.new_spec(engine="llama-vulkan")):
            with self.subTest(engine=spec.engine, variant=spec.variant):
                self.assertIsNone(self.verify(spec=spec))
        self.assertEqual((self.starts(), os.path.exists(os.path.join(self.c.dir, "same"))), ([], False))

    def test_an_arm_of_the_variant_against_a_base_of_the_same_variant_has_nothing_to_check(self):
        self.assertIsNone(self.verify(against=same.Against(VARIANT)))


class ItemsTest(SameBase):
    def test_without_a_numerics_directory_the_texts_are_the_shipped_ones_made_into_ids_by_the_engines_own_tokenizer(self):
        record = self.verify()
        self.assertIn("the engine's tokenizer, from the texts that overgear ships for its workloads (quick, u2, u5, and long64k.txt for the long item), the forced ids being the text's own next tokens",
                      record["items"]["from"])
        self.assertEqual(record["items"]["prompts"], [{"name": name, "ids": 8, "forced": 28} for name in ("quick", "u2", "u5")])
        (_, _, base), _ = self.starts()
        by_name = {item[0]: item for item in base["items"]}
        quick = by_name["quick-read"]
        self.assertEqual(len(quick[1]), 8 + 28)  # a read item has the ids and the whole continuation: one pass gives every position of it
        self.assertIsNone(quick[2])
        self.assertEqual(by_name["quick-decode"][1], quick[1][:8])  # a decode item has the ids and forces the continuation
        self.assertEqual(by_name["quick-decode"][2], quick[1][8:])
        self.assertEqual(by_name["quick-again-read"][1:], quick[1:])  # the second copy is the same item under another name
        self.assertEqual((len(by_name["long-read"][1]), len(by_name["long-decode"][2])), (60 + 24, 24))
        self.assertEqual(record["items"]["long"], {"tokens": 60, "forced": 24, "kv_init": None, "why": "60 tokens: the arm has no --elastic, so nothing grows past a --kv-init"})

    def test_with_a_numerics_directory_the_prompts_and_the_forced_ids_are_the_references_and_the_long_item_is_its_long_prompt(self):
        self.patch(same, "LONG_SPARSE", 30)  # the directory's long prompt has 40 tokens and 24 to force
        self.nc_plan()
        rows = self.make_reference()
        record = self.verify()
        self.assertEqual(record["says"], "same", record["sentence"])
        self.assertEqual(record["items"]["from"], "three prompts of the numerics directory %s, with the reference's own continuations forced, and its long prompt cut to 30 tokens" % self.nc_dir())
        chosen = [row["name"] for row in rows]
        self.assertEqual([each["name"] for each in record["items"]["prompts"]], chosen)  # three of the plan's three prompts
        (_, _, base), (_, _, new) = self.starts()
        by_name = {item[0]: item for item in new["items"]}
        for index, name in enumerate(chosen):
            self.assertEqual(by_name[name + "-decode"][1:], [prompt_ids(index), continuation(index)])  # the reference's own continuation is forced
        long = self.long_row()
        self.assertEqual(by_name["long-decode"][1:], [long["ids"][:30], (long["ids"] + long["cont"])[30:54]])  # the text's own next tokens, taken from the ids that the directory has
        self.assertEqual(record["items"]["long"]["tokens"], 30)
        self.assertEqual(len(base["items"]), 2 * len(new["items"]))

    def test_the_numerics_directory_of_another_model_file_is_not_used(self):
        self.nc_plan()
        self.make_reference()
        plan = read_json(self.nc_dir("PLAN.json"))
        plan["model"] = [{**plan["model"][0], "sha256": "0" * 64}]
        fsio.write_json(self.nc_dir("PLAN.json"), plan)
        self.assertTrue(self.verify()["items"]["from"].startswith("the engine's tokenizer"))

    def test_a_long_prompt_of_the_directory_that_is_too_short_is_made_by_the_tokenizer_and_the_record_says_so(self):
        self.nc_plan()
        self.make_reference()  # a long prompt of 40 tokens and 24 to force; the item is 60 tokens
        record = self.verify()
        self.assertIn("its long prompt having 64 tokens, the long text of long64k.txt as the engine's tokenizer makes it", record["items"]["from"])
        self.assertEqual(record["items"]["long"]["tokens"], 60)

    def test_the_long_item_goes_past_kv_init_when_that_is_forty_seconds_of_reading_or_less_and_else_stops_at_12000_tokens(self):
        self.patch(same, "LONG_SPARSE", 12000)
        self.patch(ncnumerics, "LONG_PAST", 1500)  # the constants of the real check, not the tests' small ones
        self.patch(ncnumerics, "LONG_FORCED", 256)
        for args, speed, tokens, text in (
                (["--ctx", "1048576"], None, 12000, "the arm has no --elastic"),
                (["--ctx", "1048576", "--elastic", "1", "--kv-init", "32768"], 900.0, 34268, "34268 tokens, 1500 past --kv-init 32768: about 38 s of reading at 900 tok/s"),
                (["--ctx", "1048576", "--elastic", "1", "--kv-init", "32768"], None, 12000, "short of --kv-init 32768: 34268 tokens (past it) would be about 49 s of reading at 700 tok/s, over the 40 s"),
                (["--ctx", "1048576", "--elastic", "1", "--kv-init", "65536"], 900.0, 12000, "67036 tokens (past it) would be about 74 s of reading at 900 tok/s"),
                (["--ctx", "16600", "--elastic", "1", "--kv-init", "16384"], 5000.0, 12000, "short of --kv-init 16384"),  # past it (17884) would not fit the context with the forced tokens
                (["--ctx", "8192"], None, 7936, "7936 tokens: the arm has no --elastic")):  # no more than the context holds with the forced ones
            with self.subTest(args=args, speed=speed):
                found, why = same.long_count(args, speed)
                self.assertEqual(found, tokens)
                self.assertIn(text, why)

    def test_the_long_item_takes_the_speed_of_the_bases_own_cold_reads(self):
        arm = made_up("A1", {"w4": [70.0, 71.0, 72.0]}, reads={"w4": [900.0, 1100.0, 1000.0]})
        self.assertEqual(same.read_speed(arm), 1000.0)
        self.assertIsNone(same.read_speed(made_up("A1", {"u2": [70.0]})))
        arm.update(variant="nc-old", binary_sha256="abc")
        self.assertEqual(same.against_of(arm), same.Against("nc-old", 1000.0))

    def test_the_record_says_which_long_item_it_made_and_why(self):
        self.extra("--elastic", "1", "--kv-init", "300")
        self.patch(same, "READ_TOK_S", 100.0)  # 305 tokens at 100 tok/s is 3 s
        record = self.verify()
        self.assertEqual(record["items"]["long"]["tokens"], 305)  # kv-init 300 and LONG_PAST 5
        self.assertEqual(record["items"]["long"]["kv_init"], 300)
        self.assertIn("305 tokens, 5 past --kv-init 300: about 3 s of reading at 100 tok/s", record["items"]["long"]["why"])
        self.patch(same, "READ_TOK_S", 1.0)  # at 1 tok/s it would be 305 s, over the 40
        again = self.verify("x2")
        self.assertEqual(again["items"]["long"]["tokens"], 60)
        self.assertIn("short of --kv-init 300: 305 tokens (past it) would be about 305 s of reading at 1 tok/s, over the 40 s", again["items"]["long"]["why"])


class ReuseTest(SameBase):
    def test_a_second_exploration_of_the_same_pair_loads_nothing_and_copies_the_record(self):
        first = self.verify("x1")
        self.assertEqual(len(self.starts()), 2)
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the GPU was held")):
            second = self.verify("x2")
        self.assertEqual(len(self.starts()), 2)  # no engine was started
        self.assertEqual((second["says"], second["reused_from"], second["name"]), (first["says"], same.record_path(self.c, "x1"), "x2"))
        self.assertEqual({key: value for key, value in second.items() if key not in ("reused_from", "name", "made")}, {key: value for key, value in first.items() if key not in ("reused_from", "name", "made")})
        self.assertEqual(self.record_file("x2"), json.loads(json.dumps(second)))
        self.assertTrue(any("checked before" in note for note in self.notes), self.notes)

    def test_the_same_name_again_is_done_before(self):
        self.verify("x1")
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the GPU was held")):
            self.assertEqual(self.verify("x1")["says"], "same")
        self.assertEqual(len(self.starts()), 2)

    def test_another_option_another_binary_other_limits_are_another_pair_and_load_again(self):
        self.verify("x1")
        self.extra("--promote", "5")
        self.verify("x2")  # another command line
        self.assertEqual(len(self.starts()), 4)
        self.new_engine(FAKE_NC_SHIFT_READ="0.8")  # another binary
        self.verify("x3")
        self.assertEqual(len(self.starts()), 6)
        self.frozen = {**self.frozen, "kl": {**self.frozen["kl"], "floor_within": 3.0}}
        self.verify("x4")  # other limits: the verdict is not the same one
        self.assertEqual(len(self.starts()), 8)

    def test_a_name_that_holds_the_check_of_another_pair_is_refused(self):
        self.verify("x1")
        self.new_engine(FAKE_NC_SHIFT_READ="0.8")
        with self.assertRaisesRegex(same.SameError, "holds the check of another pair .*give another name"):
            self.verify("x1")

    def test_a_not_checked_is_never_copied(self):
        self.base_engine(FAKE_NC_NO_PATCH="1")
        self.verify("x1")
        self.base_engine()
        self.assertEqual(self.verify("x2")["reused_from"], None)
        self.assertEqual(len(self.starts()), 2)

    def test_the_gpu_is_held_once_for_the_starts_and_not_at_all_for_a_check_that_needs_none(self):
        with mock.patch.object(series, "gpu_hold", wraps=series.gpu_hold) as hold:
            self.verify("x1")
            self.assertEqual(hold.call_count, 1)
            self.assertIn("same x1 of t1", hold.call_args.args[2])
            self.verify("x2")  # copied
            self.assertEqual(hold.call_count, 1)

    def test_a_hold_that_the_caller_has_is_not_asked_for_again(self):
        """The reservation of a test's hold is None (no launcher answers): a hold that the caller has is told by the function that gives it, not by what it yields."""
        real = series.gpu_hold
        with real(self.c, self.cfg, "a test", self.notes.append) as rid, mock.patch.object(series, "gpu_hold", side_effect=AssertionError("held again")):
            self.assertEqual(self.verify("x1", hold=lambda: contextlib.nullcontext(rid))["says"], "same")

    def test_a_start_that_was_made_is_not_made_again_when_the_other_one_failed(self):
        self.new_engine(FAKE_NC_FAIL="3")
        with self.assertRaises(same.SameError):
            self.verify("x1")
        self.assertEqual([which for which, _, _ in self.starts()], ["base", "new"])
        self.new_engine()
        self.assertEqual(self.verify("x1")["says"], "same")
        self.assertEqual([which for which, _, _ in self.starts()], ["base", "new", "new"])  # the base's dumps were vouched for by their sidecar


class FailureTest(SameBase):
    def test_a_start_that_fails_is_no_verdict_and_names_why_and_writes_no_record(self):
        self.new_engine(FAKE_NC_FAIL="3")
        with self.assertRaisesRegex(same.SameError, r"the engine exited with code 3: .*engine\.log.*out of memory"):
            self.verify()
        self.assertFalse(os.path.exists(same.record_path(self.c, "x1")))

    def test_a_dump_that_is_cut_is_refused(self):
        self.new_engine(FAKE_NC_SHORT="100")
        with self.assertRaisesRegex(same.SameError, "holds .* bytes"):
            self.verify()

    def test_an_item_that_fails_stops_the_start_at_it(self):
        self.base_engine(FAKE_NC_FAIL_ITEM="u2-decode")
        with self.assertRaisesRegex(same.SameError, "the engine exited with code 1"):
            self.verify()

    def test_a_reservation_that_was_lost_is_not_swallowed(self):
        with mock.patch.object(same.ncnumerics.launcher, "check_held", side_effect=same.ncnumerics.launcher.LauncherError(409, "reservation_lost", "the launcher dropped the reservation")):
            with self.assertRaises(same.ncnumerics.launcher.LauncherError):
                self.verify()
        self.assertEqual(self.starts(), [])


class FileTest(SameBase):
    def test_a_record_that_is_not_one_is_refused_and_the_directory_lists_the_ones_that_are(self):
        self.verify("x1")
        os.makedirs(os.path.join(self.c.dir, "same", "bad"))
        fsio.write_json(os.path.join(self.c.dir, "same", "bad", "SAME.json"), {"version": 0})
        with self.assertRaisesRegex(same.SameError, "is not a record of this check"):
            same.read_record(os.path.join(self.c.dir, "same", "bad", "SAME.json"))
        with self.assertRaisesRegex(same.SameError, "cannot read"):
            same.read_record(os.path.join(self.c.dir, "same", "none.json"))
        self.assertEqual([os.path.basename(os.path.dirname(path)) for path, _ in same.records(self.c.dir)], ["x1"])
        self.assertEqual(same.records(os.path.join(self.work, "nowhere")), [])

    def test_the_newest_record_with_a_verdict_of_the_key_is_found_and_a_not_checked_never(self):
        self.verify("x1")
        first = same.records(self.c.dir)[0][1]
        self.assertEqual(same.find_record(self.c.dir, first["key"])[0], same.record_path(self.c, "x1"))
        self.assertIsNone(same.find_record(self.c.dir, first["key"], skip=same.record_path(self.c, "x1")))
        self.assertIsNone(same.find_record(self.c.dir, {**first["key"], "items": "other"}))

    def test_the_far_sentence_names_the_arm_that_runs_the_far_binary_and_the_figures(self):
        self.new_engine(FAKE_NC_SHIFT_DECODE="0.8")
        record = self.verify("x1")
        identity = record["new"]["identity"]
        arms_ = {"B1": {"binary_sha256": identity}, "A1": {"binary_sha256": record["base"]["identity"]}, "C1": {}}
        said = same.far_sentence(self.c.dir, arms_)
        self.assertTrue(said.startswith("arm B1 runs an engine that the check same/x1/SAME.json found far from its base's (the decode path is degraded: mean KL20 0.0"), said)
        self.assertTrue(said.endswith("the engine may no longer compute the model; run its numerics before any speed counts"), said)
        self.assertNotIn("A1", said)
        self.assertIsNone(same.far_sentence(self.c.dir, {"A1": {"binary_sha256": record["base"]["identity"]}}))
        self.assertIsNone(same.far_sentence(os.path.join(self.work, "nowhere"), arms_))
        self.assertEqual(same.summary(record, "/f"), {"says": "far", "sentence": record["sentence"], "file": "/f", "reused_from": None})


class ExploreBase(SameBase):
    """`explore.run` with the base `s1/A1` that ran the fake engine as it is, and a stand-in of the timed arm that writes the record where `arms.run_arm` would."""

    def setUp(self):
        super().setUp()
        self.intake("done")  # the numerics tests' base skips the phases before the numerics: an exploration needs the intake done
        self.run_arm = mock.Mock(side_effect=self.fake_run_arm)
        patch = mock.patch.object(arms, "run_arm", self.run_arm)
        patch.start()
        self.addCleanup(patch.stop)
        self.result = {"u2": around(85)}
        self.fields: dict = {}
        self.base_arm = {"model_id": self.model_id, "engine": ncnumerics.ENGINE, "options": {"max_context": CONTEXT}}
        directory = os.path.join(self.c.dir, "series", "s1")
        os.makedirs(os.path.join(directory, "arms"))
        fsio.write_json(os.path.join(directory, "SERIES.json"), {"sid": "s1", "kind": "abba", "arms": [], "order": ["A1", "A2", "B1", "B2"],
                                                                 "compare": [{"old": ["A1", "A2"], "new": ["B1", "B2"], "workloads": ["u2"], "targets": {}}]})
        path = os.path.join(directory, "RULES.json")
        rules.write(path, {"runs": 3, "warmup": 0})
        rules.freeze(path)
        self.write_base()

    def write_base(self, **fields) -> None:
        identity = ncnumerics.engine_identity(self.cfg)
        for name, centre in (("A1", 78), ("A2", 78.5), ("B1", 80), ("B2", 80.5)):
            arm = made_up(name, {"u2": around(centre)}, model_id=self.model_id, options={"max_context": CONTEXT}, engine=ncnumerics.ENGINE, binary_sha256=identity, **fields)
            directory = os.path.join(self.c.dir, "series", "s1", "arms", name)
            os.makedirs(directory, exist_ok=True)
            fsio.write_json(os.path.join(directory, "arm.json"), arm)

    def fake_run_arm(self, spec, out_dir, rules_given, config, root="/", note=print, invariants=None, **kwargs):
        arm = made_up(spec.name, self.result, model_id=self.model_id, options={"max_context": CONTEXT}, engine=ncnumerics.ENGINE, variant=spec.variant,
                      binary_sha256="the variant's" if spec.variant else ncnumerics.engine_identity(config), **self.fields)
        directory = os.path.join(out_dir, spec.name)
        os.makedirs(directory, exist_ok=True)
        fsio.write_json(os.path.join(directory, "arm.json"), arm)
        return arm

    def explore(self, name: str = "t1x", arm: dict | None = None, against: str = "s1/A1") -> dict:
        return explore.run(self.c, self.cfg, arm or {**self.base_arm, "variant": VARIANT}, against, ["u2"], name, root=self.root, note=self.notes.append)

    def explore_dir(self, *names: str, name: str = "t1x") -> str:
        return os.path.join(self.c.dir, "explore", name, *names)


class ExploreTest(ExploreBase):
    def test_an_engine_that_is_the_same_is_checked_before_the_arm_runs_and_the_arm_then_runs(self):
        found = self.explore()
        self.assertEqual(self.run_arm.call_count, 1)
        self.assertEqual([which for which, _, _ in self.starts()], ["base", "new"])
        self.assertEqual((found["says"], found["withheld"], found["failed"]), ("better", None, None))
        self.assertEqual((found["same"]["says"], found["same"]["file"], found["same"]["reused_from"]), ("same", same.record_path(self.c, "t1x"), None))
        self.assertTrue(found["same"]["sentence"].startswith("same: the new engine computes the base's distributions"))
        self.assertFalse([note for note in found["notes"] if "engine" in note and "distributions" in note])  # a check that found nothing is quiet in the notes
        self.assertEqual(sorted(os.listdir(self.explore_dir())), ["EXPLORE.json", "EXPLORE.md", "SAME.json", "arm.json"])
        self.assertEqual(read_json(self.explore_dir("SAME.json")), read_json(same.record_path(self.c, "t1x")))
        self.assertEqual(read_json(self.explore_dir("EXPLORE.json")), json.loads(json.dumps(found)))
        text = slurp(self.explore_dir("EXPLORE.md"))
        self.assertIn("Engine check (`overgear.same`", text)
        self.assertIn("**same**", text)
        self.assertEqual(explore.describe(found, "/f")[1][:15], "  engine check:")

    def test_the_check_is_made_in_the_hold_of_the_arm_before_the_wait_for_a_quiet_machine_and_the_arm(self):
        order = []
        real_verify, real_wait = same.verify, series._wait_for_quiet
        with mock.patch.object(same, "verify", side_effect=lambda *args, **kwargs: order.append("same") or real_verify(*args, **kwargs)), \
                mock.patch.object(series, "_wait_for_quiet", side_effect=lambda *args, **kwargs: order.append("quiet") or real_wait(*args, **kwargs)), \
                mock.patch.object(series, "gpu_hold", wraps=series.gpu_hold) as hold:
            self.run_arm.side_effect = lambda *args, **kwargs: order.append("arm") or self.fake_run_arm(*args, **kwargs)
            self.explore()
        self.assertEqual((order, hold.call_count), (["same", "quiet", "arm"], 1))  # one hold: the check does not take its own

    def test_a_far_engine_runs_no_timed_arm_and_every_cell_says_unclear_with_the_figures(self):
        self.new_engine(FAKE_NC_SHIFT_DECODE="0.8")
        found = self.explore()
        self.assertEqual(self.run_arm.call_count, 0)
        sentence = found["same"]["sentence"]
        self.assertTrue(sentence.startswith("far: the new engine does not compute the base's distributions"), sentence)
        self.assertEqual((found["says"], found["withheld"], found["failed"], found["answers"], found["incomparable"]), ("unclear", sentence, None, None, []))
        self.assertEqual(found["cells"], {"u2": {"says": "unclear", "why": sentence, "requests": {}}})
        self.assertIn("the timed arm was not run: " + sentence, found["notes"])
        self.assertEqual(found["same"]["says"], "far")
        self.assertEqual(sorted(os.listdir(self.explore_dir())), ["EXPLORE.json", "EXPLORE.md", "SAME.json"])  # no arm.json: no arm ran
        self.assertEqual((found["explored"]["variant"], found["explored"]["binary_sha256"] is not None, found["explored"]["engine"]), (VARIANT, True, ncnumerics.ENGINE))
        text = slurp(self.explore_dir("EXPLORE.md"))
        self.assertIn(sentence, text)
        self.assertIn("**far**", text)

    def test_a_far_exploration_is_not_run_again(self):
        self.new_engine(FAKE_NC_SHIFT_DECODE="0.8")
        first = self.explore()
        with mock.patch.object(series, "gpu_hold", side_effect=AssertionError("the GPU was held")):
            self.assertEqual(self.explore(), first)
        self.assertIn("  u2: unclear: " + first["same"]["sentence"], explore.describe(first, "/f"))

    def job(self, arm: dict, name: str) -> tuple:
        """`explore-run` as a command: (exit code, what it printed)."""
        path = os.path.join(self.work, name + ".json")
        fsio.write_json(path, {"name": name, **arm})
        out = io.StringIO()
        with mock.patch.object(explore.firemine_config, "load", lambda *args, **kwargs: self.cfg), contextlib.redirect_stdout(out):
            code = cli.main(["explore-run", "t1", path, "--against", "s1/A1", "--workloads", "u2", "--name", name, "--root", self.root])
        return code, out.getvalue()

    def test_the_job_of_a_far_engine_exits_0_and_prints_the_sentence_and_that_of_a_failed_check_exits_1(self):
        self.new_engine(FAKE_NC_SHIFT_DECODE="0.8")
        code, out = self.job({**self.base_arm, "variant": VARIANT}, "j1")
        self.assertEqual(code, 0)
        self.assertIn("explore j1: unclear", out)
        self.assertIn("  u2: unclear: far: the new engine does not compute the base's distributions", out)
        self.new_engine(FAKE_NC_FAIL="3")
        code, out = self.job({**self.base_arm, "variant": VARIANT}, "j2")
        self.assertEqual(code, 1)
        self.assertIn("the check that the engine computes the base's distributions failed, and no speed was read", out)
        self.new_engine()
        code, out = self.job({**self.base_arm, "variant": VARIANT}, "j3")
        self.assertEqual(code, 0)
        self.assertIn("  engine check: same: the new engine computes the base's distributions", out)

    def test_an_unsure_engine_runs_the_arm_and_the_sentence_says_the_numerics_come_first(self):
        self.base_engine(FAKE_NC_NOISE="0.3")
        self.write_base()
        self.new_engine(FAKE_NC_NOISE="0.37", FAKE_NC_SEED="s1")
        found = self.explore()
        self.assertEqual(self.run_arm.call_count, 1)
        self.assertEqual((found["same"]["says"], found["says"], found["withheld"]), ("unsure", "better", None))  # the speed stands, and is not an adoption
        self.assertIn(found["same"]["sentence"], found["notes"])
        self.assertIn("the numerics (ncnumerics) come before any adoption", found["same"]["sentence"])

    def test_an_engine_that_cannot_be_checked_runs_the_arm_and_says_why_in_a_note(self):
        self.base_engine(FAKE_NC_NO_PATCH="1")
        self.write_base()
        found = self.explore()
        self.assertEqual(self.run_arm.call_count, 1)
        self.assertEqual(found["same"]["says"], "not checked")
        self.assertTrue(found["same"]["sentence"].startswith("not checked: the base's engine "), found["same"]["sentence"])
        self.assertIn(found["same"]["sentence"], found["notes"])
        self.assertEqual(self.starts(), [])

    def test_a_start_that_fails_fails_the_exploration_with_that_reason_and_no_speed_is_read(self):
        self.new_engine(FAKE_NC_FAIL="3")
        found = self.explore()
        self.assertEqual(self.run_arm.call_count, 0)
        self.assertTrue(found["failed"].startswith("the check that the engine computes the base's distributions failed, and no speed was read: the engine exited with code 3"), found["failed"])
        self.assertEqual((found["says"], found["cells"], found["same"], found["withheld"]), ("unclear", {}, None, None))
        self.assertEqual(sorted(os.listdir(self.explore_dir())), ["EXPLORE.json", "EXPLORE.md"])
        self.assertIn("failed", explore.describe(found, "/f")[1])

    def test_an_engine_that_an_update_broke_leaves_no_record_and_is_explored_once_it_is_mended(self):
        """An exploration that has its record is never run again, whatever the record says. The update may end while the check is at work: the first engine has run, and its start is not made again."""
        real, planned = arms.check_arm, []

        def check_arm(app, spec, reading, memory=True, measured=None):
            planned.append(memory)  # true for the plan that is made at a start
            if planned.count(True) > made:
                raise arms.EngineBroken("Il motore della variante %s non parte dopo l'aggiornamento: manca la libreria libamdhip64.so.7." % spec.variant)
            return real(app, spec, reading, memory)

        for made in (-1, 0, 1):  # the starts of the check that were made when the engine breaks: -1 is before anything is planned
            planned.clear()
            with self.subTest(made=made), mock.patch.object(arms, "check_arm", check_arm):
                with self.assertRaisesRegex(arms.EngineBroken, "manca la libreria libamdhip64.so.7"):
                    self.explore()
                self.assertEqual((self.run_arm.call_count, len(self.starts()), os.path.exists(self.explore_dir("EXPLORE.json"))), (0, max(made, 0), False))
        self.assertEqual((self.explore()["says"], [which for which, _, _ in self.starts()]), ("better", ["base", "new"]))

    def test_an_arm_that_runs_the_bases_binary_has_no_check_and_a_record_that_says_none(self):
        found = self.explore(arm=dict(self.base_arm))
        self.assertEqual((found["says"], found["same"], self.run_arm.call_count), ("better", None, 1))
        self.assertEqual((self.starts(), sorted(os.listdir(self.explore_dir()))), ([], ["EXPLORE.json", "EXPLORE.md", "arm.json"]))

    def test_a_second_exploration_of_a_far_variant_loads_nothing_and_runs_no_arm(self):
        self.new_engine(FAKE_NC_SHIFT_DECODE="0.8")
        self.explore("t1x")
        found = self.explore("t2x")
        self.assertEqual((len(self.starts()), self.run_arm.call_count), (2, 0))
        self.assertEqual((found["same"]["says"], found["same"]["reused_from"], found["says"]), ("far", same.record_path(self.c, "t1x"), "unclear"))
        self.assertTrue(found["withheld"].startswith("far: "))

    def test_a_second_exploration_of_the_same_variant_loads_nothing(self):
        self.explore("t1x")
        self.assertEqual(len(self.starts()), 2)
        found = self.explore("t2x")
        self.assertEqual(len(self.starts()), 2)
        self.assertEqual((found["same"]["says"], found["same"]["reused_from"]), ("same", same.record_path(self.c, "t1x")))
        self.assertEqual(self.run_arm.call_count, 2)

    def test_a_job_that_was_killed_after_the_arm_judges_it_with_the_check_it_made(self):
        self.new_engine(FAKE_NC_SHIFT_DECODE="0.8")
        record = same.verify(self.c, self.cfg, explore._spec({**self.base_arm, "variant": VARIANT}, "t1x", ["u2"]), same.against_of(read_json(os.path.join(self.c.dir, "series", "s1", "arms", "A1", "arm.json"))),
                             self.frozen, "t1x", root=self.root, note=self.notes.append)
        self.assertEqual(record["says"], "far")
        os.makedirs(self.explore_dir())
        fsio.write_json(self.explore_dir("arm.json"), made_up("t1x", self.result, model_id=self.model_id, options={"max_context": CONTEXT}, engine=ncnumerics.ENGINE, variant=VARIANT, binary_sha256="b"))
        found = self.explore()
        self.assertEqual((self.run_arm.call_count, found["same"]["says"]), (0, "far"))

    def test_a_base_whose_engine_was_built_again_since_its_series_ran_is_said_in_a_note(self):
        self.base_engine(FAKE_NC_NOISE="0")  # another file than the one the base's arms recorded
        found = self.explore()
        self.assertEqual(found["same"]["says"], "same")
        old, now = read_json(os.path.join(self.c.dir, "series", "s1", "arms", "A1", "arm.json"))["binary_sha256"], ncnumerics.engine_identity(self.cfg)
        self.assertIn("the base s1/A1 was built again since its series ran (it recorded the engine %s... and the engine of now is %s...): the check compared the new engine with the engine of now"
                      % (old[:12], now[:12]), found["notes"])
        self.new_engine(FAKE_NC_SHIFT_DECODE="0.8")
        self.assertTrue(any("was built again" in note for note in self.explore("t2x")["notes"]))  # a far exploration says it too
        self.write_base()
        self.assertFalse(any("was built again" in note for note in self.explore("t3x")["notes"]))

    def test_an_arm_that_is_another_engine_than_nemochonk_has_no_check(self):
        found = self.explore(arm={**self.base_arm, "engine": "llama-vulkan"})
        self.assertIsNone(found["same"])

    def test_the_arm_that_failed_keeps_the_check_in_its_record(self):
        self.fields = {"failed": "engine exited before it was ready"}
        found = self.explore()
        self.assertEqual((found["failed"], found["same"]["says"]), ("engine exited before it was ready", "same"))

    def series_listing(self) -> list:
        found = []
        for base, _, names in os.walk(os.path.join(self.c.dir, "series")):
            found += [os.path.relpath(os.path.join(base, name), self.c.dir) for name in names]
        return sorted(found)


class ImproveTest(ExploreBase):
    def test_improves_hands_explore_through_the_same_door(self):
        """`improve` explores with `explore.run`; a far engine is a record it reads like any other."""
        from overgear import improve
        self.new_engine(FAKE_NC_SHIFT_DECODE="0.8")
        hands = improve.Hands.__new__(improve.Hands)
        hands.campaign, hands.config, hands.root, hands.note = self.c, self.cfg, self.root, self.notes.append
        record = hands.explore(self.new_spec(), "s1/A1", ["u2"], "improve-r1-e1")
        self.assertEqual((record["says"], record["failed"], record["same"]["says"], self.run_arm.call_count), ("unclear", None, "far", 0))
        self.assertEqual({workload: cell["says"] for workload, cell in record["cells"].items()}, {"u2": "unclear"})


class SeriesTest(ExploreBase):
    def test_a_series_that_compares_an_arm_of_a_far_binary_says_not_evaluated_and_starts_no_engine(self):
        self.new_engine(FAKE_NC_SHIFT_DECODE="0.8")
        record = same.verify(self.c, self.cfg, self.new_spec(), self.against, self.frozen, "x1", root=self.root, note=self.notes.append)
        self.assertEqual(record["says"], "far")
        calls = len(self.starts())
        results = {name: read_json(os.path.join(self.c.dir, "series", "s1", "arms", name, "arm.json")) for name in ("A1", "A2", "B1", "B2")}
        for name in ("B1", "B2"):
            results[name]["binary_sha256"], results[name]["variant"] = record["new"]["identity"], VARIANT
        entry = {"old": ["A1", "A2"], "new": ["B1", "B2"], "workloads": ["u2"], "targets": {}}
        cells, _ = seriesresult._cells(entry, results, {}, rules.fill(rules.resolve({})), None, self.c.dir)
        word = cells["u2"]["word"]
        self.assertTrue(word.startswith("not evaluated (arm B1 runs an engine that the check same/x1/SAME.json found far from its base's (the decode path is degraded"), word)
        self.assertIn("arm B2 runs an engine", word)
        self.assertIn("run its numerics before any speed counts", word)
        self.assertIn("far from its base's", cells["u2"]["answers"]["says"])
        self.assertEqual(len(self.starts()), calls)
        plain, _ = seriesresult._cells(entry, results, {}, rules.fill(rules.resolve({})), None)  # asked for no look: as before
        self.assertFalse(plain["u2"]["word"].startswith("not evaluated (arm B1 runs"))
        results["B1"]["binary_sha256"] = results["B2"]["binary_sha256"] = results["A1"]["binary_sha256"]
        again, _ = seriesresult._cells(entry, results, {}, rules.fill(rules.resolve({})), None, self.c.dir)
        self.assertNotIn("runs an engine", again["u2"]["word"])


class CommandTest(SameBase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(same.firemine_config, "load", lambda *args, **kwargs: self.cfg)
        patch.start()
        self.addCleanup(patch.stop)
        self.new_file = self.arm_file("newarm", variant=VARIANT)
        self.base_file = self.arm_file("basearm")
        self.intake("done")

    def command(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def test_the_commands_are_registered_and_the_documented_line_parses(self):
        cli.build_parser()
        for name in ("same", "same-run"):
            self.assertIn(name, cli.COMMANDS)
        code, _, err = self.command("same", "t1", self.new_file, "--against", self.base_file, "--root", self.root)
        self.assertEqual((code, err), (0, ""))

    def test_it_submits_the_job_with_everything_it_needs_and_the_arms_name_is_the_default_name(self):
        code, out, _ = self.command("same", "t1", self.new_file, "--against", self.base_file, "--root", self.root)
        self.assertEqual(code, 0)
        self.assertEqual(self.submitted, [["same-run", "t1", os.path.abspath(self.new_file), "--against", os.path.abspath(self.base_file), "--name", "newarm"]])
        self.assertIn("announced j1", out)
        self.assertEqual([spec.name for spec in self.check_arms.call_args.args[1]], ["newarm"])  # the arm is checked as every arm is
        self.command("same", "t1", self.new_file, "--against", self.base_file, "--name", "other", "--root", self.root)
        self.assertEqual(self.submitted[-1][-2:], ["--name", "other"])

    def refused(self, pattern: str, *argv: str) -> None:
        before = len(self.submitted)
        code, out, err = self.command(*argv)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*%s" % pattern)
        self.assertEqual(len(self.submitted), before)

    def test_what_is_refused_is_refused_before_a_job(self):
        self.refused("is this arm.* another engine|arm .* runs llama-vulkan: this check is of strata-nemochonk", "same", "t1", self.arm_file("llama", engine="llama-vulkan"), "--against", self.base_file, "--root", self.root)
        self.refused("runs llama-vulkan: this check is of strata-nemochonk", "same", "t1", self.new_file, "--against", self.arm_file("llama2", engine="llama-vulkan"), "--root", self.root)
        self.refused("the base arm is of the model other and the arm of", "same", "t1", self.new_file, "--against", self.arm_file("othermodel", model_id="other"), "--root", self.root)
        self.refused("cannot read|No such file", "same", "t1", os.path.join(self.work, "none.json"), "--against", self.base_file, "--root", self.root)
        self.refused("arm name 'a b' is not one directory name", "same", "t1", self.new_file, "--against", self.base_file, "--name", "a b", "--root", self.root)
        self.intake("skipped")
        self.refused("intake is skipped", "same", "t1", self.new_file, "--against", self.base_file, "--root", self.root)

    def test_the_model_that_drives_the_command_is_refused_when_it_is_the_campaigns_own(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.model_id}):
            self.refused("the model that drives you", "same", "t1", self.new_file, "--against", self.base_file, "--root", self.root)

    def test_the_job_prints_the_sentence_and_the_file_and_exits_1_only_for_far(self):
        code, out, err = self.command("same-run", "t1", self.new_file, "--against", self.base_file, "--name", "n1", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("same n1: same: the new engine computes the base's distributions", out)
        self.assertIn("items: the engine's tokenizer", out)
        self.assertIn("file: " + same.record_path(self.c, "n1"), out)
        self.new_engine(FAKE_NC_SHIFT_DECODE="0.8")
        code, out, _ = self.command("same-run", "t1", self.new_file, "--against", self.base_file, "--name", "n2", "--root", self.root)
        self.assertEqual(code, 1)
        self.assertIn("same n2: far: the new engine does not compute", out)

    def test_the_job_copies_a_pair_that_was_checked_and_says_so(self):
        self.command("same-run", "t1", self.new_file, "--against", self.base_file, "--name", "n1", "--root", self.root)
        calls = len(self.starts())
        code, out, _ = self.command("same-run", "t1", self.new_file, "--against", self.base_file, "--name", "n2", "--root", self.root)
        self.assertEqual((code, len(self.starts())), (0, calls))
        self.assertIn("copied from %s: the pair was checked before and nothing was loaded" % same.record_path(self.c, "n1"), out)

    def test_the_job_says_when_the_two_binaries_are_one(self):
        code, out, _ = self.command("same-run", "t1", self.base_file, "--against", self.base_file, "--name", "n1", "--root", self.root)
        self.assertEqual((code, out), (0, "same: the arm and the base run one binary: there is nothing to compare\n"))

    def test_the_job_names_the_options_that_the_bases_engine_does_not_have(self):
        self.extra("--promote", "5")
        self.base_engine(FAKE_NC_UNKNOWN="--promote")
        code, out, _ = self.command("same-run", "t1", self.new_file, "--against", self.base_file, "--name", "n1", "--root", self.root)
        self.assertEqual(code, 0)
        self.assertIn("left out for the base's engine: --promote", out)

    def test_the_job_of_a_start_that_fails_is_one_line_and_exit_1(self):
        self.new_engine(FAKE_NC_FAIL="3")
        code, out, err = self.command("same-run", "t1", self.new_file, "--against", self.base_file, "--name", "n1", "--root", self.root)
        self.assertEqual(code, 1)
        self.assertNotIn("same n1:", out)  # no sentence: no verdict
        self.assertRegex(err, r"^overgear: the engine exited with code 3")
        self.assertFalse(os.path.exists(same.record_path(self.c, "n1")))


class DocumentsTest(SameBase):
    def test_every_key_of_a_record_and_of_its_parts_is_explained_under_its_heading(self):
        self.new_engine(FAKE_NC_SHIFT_DECODE="0.8")
        record = self.verify()
        self.assertNotEqual(record["says"], "not checked", record["sentence"])  # only a check that was made has the items and the figures
        told = section("REFERENCE.md", "Files of a check of two engines")
        keys = set(record) | set(record["key"]) | set(record["items"]) | set(record["items"]["long"]) | set(record["items"]["prompts"][0]) | set(record["figures"]["read"]) | set(record["figures"]["read"]["flips"])
        keys |= set(record["figures"]["read"]["new"]) | set(record["rows"][0]) | set(record["worst"][0]) | set(record["base"]) | {"read", "decode"}
        named = lambda key: "`%s`" % key in told or '"%s"' % key in told  # a key is named in code font, alone or among the keys of an object
        self.assertEqual(sorted(key for key in keys if not named(key)), [])
        self.assertEqual(sorted(key for key in same.RECORD_KEYS if not named(key)), [])

    def test_the_summary_in_an_explorations_record_is_in_the_files_of_an_exploration(self):
        record = self.verify()
        shown = "{%s}" % ", ".join('"%s"' % key for key in same.summary(record, "/f"))
        self.assertIn(shown, flat(section("REFERENCE.md", "Files of an exploration")))
        self.assertIn("`same`", section("REFERENCE.md", "Files of an exploration"))

    def test_the_judged_rules_are_the_ones_the_verdict_reads(self):
        self.assertEqual(sorted(same.judged_rules(rules.DEFAULTS["kl"])), sorted(same.JUDGED_RULES))

    def test_the_fake_engine_lists_what_a_start_gives_it(self):
        self.assertIn("--dump-list", fake_nemochonk.help_text(True))
        self.assertNotIn("--dump-list", fake_nemochonk.help_text(False))
        with mock.patch.dict(os.environ, {"FAKE_NC_UNKNOWN": "--promote"}):
            self.assertNotIn("--promote", fake_nemochonk.help_text(True))
            self.assertIn("--expert-heat", fake_nemochonk.help_text(True))


class DocumentedNumbersTest(unittest.TestCase):
    def test_the_words_and_the_numbers_the_documents_give_are_the_codes(self):
        for name, words in (("REFERENCE.md", (same.SAME, same.UNSURE, same.FAR, same.NOT_CHECKED)), ("PROCEDURE.md", (same.SAME, same.UNSURE, same.FAR)), ("RULES.md", (same.UNSURE, same.FAR))):
            for word in words:
                self.assertIn("`%s`" % word, flat(doc(name)), name)
        self.assertEqual((same.LONG_READ_S, same.LONG_SPARSE, same.SHORT_ITEMS), (40.0, 12000, 3))
        self.assertIn("%d s of reading" % same.LONG_READ_S, flat(doc("REFERENCE.md")))
        self.assertIn("%s tokens" % format(same.LONG_SPARSE, ","), flat(doc("REFERENCE.md")))
        self.assertIn("(%s) tokens" % format(ncnumerics.LONG_PAST, ","), flat(doc("REFERENCE.md")))
        self.assertIn("700 tok/s", flat(doc("REFERENCE.md")))
        self.assertEqual(same.READ_TOK_S, 700.0)


if __name__ == "__main__":
    unittest.main()
