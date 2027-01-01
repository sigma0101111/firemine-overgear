"""The clock limits against the power-offs (firemine/limits.py): what was installed, what is in force, and the sentence that the user reads for a missing one. The machine is a made-up root."""
import os
import tempfile
import unittest

from firemine import config, limits

CONF = "etc/firemine/gpu-stability.conf"
CARD, INTEGRATED = "sys/class/drm/card1/device/", "sys/class/drm/card2/device/"
CLOCKS, CONTROL = "pp_od_clk_voltage", "power/control"
# as the two cards of the reference machine write them: the memory's clock and the range have lines of the same form
CARD_CLOCKS = ("OD_SCLK:\n0: 500Mhz\n1: %dMhz\nOD_MCLK:\n0: 97Mhz\n1: %dMHz\nOD_RANGE:\nSCLK:     500Mhz       5000Mhz\nMCLK:      97Mhz       1500Mhz\n"
               "VDDGFX_OFFSET:    -450mv          0mv\nOD_VDDGFX_OFFSET:\n0mV\n")
INTEGRATED_CLOCKS = "OD_SCLK:\n0:        600Mhz\n1:       %dMhz\nOD_RANGE:\nSCLK:     600Mhz       2200Mhz\n"
CARD_LIMIT = {"name": "il limite di 2500 MHz della scheda video", "installed": 2500}
CPU_LIMIT = {"name": "il limite di 4300 MHz del processore", "installed": 4300}
SCRIPT = os.path.join(config.REPO_ROOT, "scripts", "gpu-stability.sh")


class LimitsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.put(CONF, 'LEVERS="gfxoff runpm profile clock=2500 cpu=4300"\n')
        self.put(CARD + "device", "0x744c\n")
        self.put(CARD + CLOCKS, CARD_CLOCKS % (2500, 1250))
        self.put(CARD + CONTROL, "on\n")  # `runpm` is applied: the card does not sleep
        self.put(INTEGRATED + "device", "0x13c0\n")
        self.put(INTEGRATED + CLOCKS, INTEGRATED_CLOCKS % 2200)
        self.cores(4300, 4300, 4300, 4300)

    def path(self, relative: str) -> str:
        return os.path.join(self.root, relative)

    def put(self, relative: str, text: str) -> None:
        os.makedirs(os.path.dirname(self.path(relative)), exist_ok=True)
        with open(self.path(relative), "w", encoding="utf-8") as stream:
            stream.write(text)

    def break_(self, relative: str) -> None:
        """The file is there and its read answers with an error, as that of the clocks of a card that sleeps."""
        os.unlink(self.path(relative))
        os.makedirs(self.path(relative))

    def cores(self, *mhz) -> None:
        for number, clock in enumerate(mhz):
            self.put("sys/devices/system/cpu/cpufreq/policy%d/scaling_max_freq" % number, "%d000\n" % clock)

    def test_both_limits_in_force_are_no_fault(self):
        self.assertEqual(limits.installed(self.root), {"clock": 2500, "cpu": 4300})
        self.assertEqual(limits.in_force(self.root), {"clock": 2500, "cpu": 4300})
        self.assertEqual(limits.missing(self.root), [])
        self.assertIsNone(limits.sentence(self.root))

    def test_a_clock_limit_without_overdrive_is_missing(self):
        os.unlink(self.path(CARD + CLOCKS))  # no kernel parameter, no file
        self.assertEqual(limits.missing(self.root), [{**CARD_LIMIT, "now": None}])
        self.assertEqual(limits.sentence(self.root),
                         "Il limite di 2500 MHz della scheda video, messo contro gli spegnimenti, non è attivo (adesso: nessun limite). Riavvia il PC e scegli la voce normale nel menu di avvio. "
                         "Se dopo il riavvio manca ancora, in un terminale: sudo " + SCRIPT + " install gfxoff runpm profile clock=2500 cpu=4300, poi riavvia di nuovo.")
        self.put(CARD + CLOCKS, "\n")  # a driver that makes the file all the same writes nothing in it
        self.assertEqual(limits.missing(self.root), [{**CARD_LIMIT, "now": None}])

    def test_a_higher_clock_than_the_installed_one_is_missing(self):
        self.put(CARD + CLOCKS, CARD_CLOCKS % (3005, 1250))
        self.assertEqual(limits.missing(self.root), [{**CARD_LIMIT, "now": 3005}])
        self.assertIn("non è attivo (adesso: 3005 MHz). Riavvia", limits.sentence(self.root))
        os.unlink(self.path(CARD + CLOCKS))
        self.cores(5998, 5998, 5998, 5998)
        self.assertEqual(limits.missing(self.root), [{**CARD_LIMIT, "now": None}, {**CPU_LIMIT, "now": 5998}])
        self.assertEqual(limits.sentence(self.root),
                         "Il limite di 2500 MHz della scheda video e il limite di 4300 MHz del processore, messi contro gli spegnimenti, non sono attivi (adesso: nessun limite, 5998 MHz). "
                         "Riavvia il PC e scegli la voce normale nel menu di avvio. Se dopo il riavvio mancano ancora, in un terminale: sudo " + SCRIPT
                         + " install gfxoff runpm profile clock=2500 cpu=4300, poi riavvia di nuovo.")

    def test_one_core_with_a_higher_clock_is_enough(self):
        self.cores(4300, 4300, 5998, 4300)
        self.assertEqual(limits.missing(self.root), [{**CPU_LIMIT, "now": 5998}])
        self.assertTrue(limits.sentence(self.root).startswith("Il limite di 4300 MHz del processore, messo contro gli spegnimenti, non è attivo (adesso: 5998 MHz). "))

    def test_a_lower_limit_than_the_installed_one_is_in_force(self):
        self.put(CARD + CLOCKS, CARD_CLOCKS % (2200, 1250))
        self.cores(4000, 3800, 4300, 4300)
        self.assertEqual(limits.missing(self.root), [])

    def test_a_machine_with_no_conf_file_holds_nothing_to_it(self):
        os.unlink(self.path(CARD + CLOCKS))
        self.cores(5998, 5998, 5998, 5998)
        for words in ("gfxoff runpm profile", ""):  # levers that are no limit
            self.put(CONF, 'LEVERS="%s"\n' % words)
            self.assertEqual((limits.installed(self.root), limits.missing(self.root)), ({}, []))
        os.unlink(self.path(CONF))
        self.assertEqual((limits.installed(self.root), limits.missing(self.root), limits.sentence(self.root)), ({}, [], None))
        self.put(CONF, 'LEVERS="cpu=4300"\n')  # one alone: the other is not asked for
        self.assertEqual(limits.missing(self.root), [{**CPU_LIMIT, "now": 5998}])

    def test_the_integrated_card_and_the_memory_clock_are_not_looked_at(self):
        self.put(INTEGRATED + CLOCKS, INTEGRATED_CLOCKS % 2900)
        self.put(CARD + CLOCKS, CARD_CLOCKS % (2500, 2600))
        self.assertEqual(limits.missing(self.root), [])  # neither is held to the limit of the card
        os.unlink(self.path(CARD + CLOCKS))
        self.put(INTEGRATED + CLOCKS, INTEGRATED_CLOCKS % 2200)
        self.assertEqual(limits.in_force(self.root)["clock"], None)  # nor stands for it
        self.put(CARD + "device", "0x7551\n")  # another card than the one that the limits were installed for
        self.cores(5998, 5998, 5998, 5998)
        self.assertEqual(limits.missing(self.root), [])

    def test_a_file_that_cannot_be_read_says_none(self):
        """The other limit is in force, so no limit is known to be missing."""
        core = "sys/devices/system/cpu/cpufreq/policy2/scaling_max_freq"
        for relative, levers, control, known in ((CARD + CLOCKS, "gfxoff runpm profile clock=2500 cpu=4300", "on", {"cpu": 4300}), (CARD + CLOCKS, "clock=2500 cpu=4300", "auto", {"cpu": 4300}),
                                                 (core, "gfxoff runpm profile clock=2500 cpu=4300", "on", {"clock": 2500}), (CONF, "", "on", {"clock": 2500, "cpu": 4300})):
            with self.subTest(relative, levers=levers):
                self.setUp()
                self.put(CONF, 'LEVERS="%s"\n' % levers)
                self.put(CARD + CONTROL, control + "\n")
                self.break_(relative)
                self.assertEqual(limits.in_force(self.root), known)
                self.assertEqual((limits.missing(self.root), limits.sentence(self.root)), (None, None))

    def test_a_processor_without_its_limit_is_named_while_the_card_cannot_be_read(self):
        """Each limit is judged by itself: what nobody can say of one does not hide the other."""
        self.break_(CARD + CLOCKS)
        self.cores(5998, 5998, 5998, 5998)
        self.assertEqual(limits.missing(self.root), [{**CPU_LIMIT, "now": 5998}])
        self.assertTrue(limits.sentence(self.root).startswith("Il limite di 4300 MHz del processore, messo contro gli spegnimenti, non è attivo (adesso: 5998 MHz). "))
        self.setUp()
        self.break_("sys/devices/system/cpu/cpufreq/policy2/scaling_max_freq")
        os.unlink(self.path(CARD + CLOCKS))
        self.assertEqual(limits.missing(self.root), [{**CARD_LIMIT, "now": None}])

    def test_a_card_that_may_sleep_though_runpm_is_installed_has_no_limit(self):
        """One unit applies the levers at the start of the PC. Where the card may sleep it did not run, and neither did the clocks get their limits."""
        self.break_(CARD + CLOCKS)
        self.put(CARD + CONTROL, "auto\n")
        self.assertEqual(limits.missing(self.root), [{**CARD_LIMIT, "now": None}])
        self.assertIn("non è attivo (adesso: nessun limite). Riavvia", limits.sentence(self.root))
        self.cores(5998, 5998, 5998, 5998)
        self.assertEqual(limits.missing(self.root), [{**CARD_LIMIT, "now": None}, {**CPU_LIMIT, "now": 5998}])
        self.put(CONF, 'LEVERS="runpm cpu=4300"\n')  # the card has no limit to lose
        self.assertEqual(limits.missing(self.root), [{**CPU_LIMIT, "now": 5998}])


if __name__ == "__main__":
    unittest.main()
