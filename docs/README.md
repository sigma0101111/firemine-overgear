# firemine documentation

Start with the [project README](../README.md) (in Italian: [README.it.md](../README.it.md)).

| If you want to | Read |
|---|---|
| run firemine: commands, configuration, which engine runs which model, the HTTP API, pictures and clips, Claude Code and opencode | [The launcher](multi-engine.md) |
| install a model at full speed and find out what slows it | [overgear](../overgear/docs/README.md) |
| know what speed to expect, and how it was measured | [Measurements on the RX 7900 XTX](amd-rdna3.md), and the older ones on the [R9700](amd-rdna4.md) |
| know whether your card was tried, and send the figures of yours | [The table of cards](cards.md) |
| know which settings matter, and which were tried for nothing | [Speed and quality settings](optimizations.md) |
| prepare a model for Strata, or solve a problem with it | [Strata in firemine](../engines/README.md) |
| change the code, or let an AI agent change it | [The guide for contributors and agents](agent-guide.md), [AGENTS.md](../AGENTS.md), [CONTRIBUTING.md](../CONTRIBUTING.md) |
| know what you may do with the code | [The licence in plain words](legal/README.md) |

The documents are in English; the Control Center's page and overgear's questions are in Italian.

Upstream's own guides to Strata are in its checkout, `~/.cache/firemine/strata/docs`, once `scripts/build-strata.sh` has run.
`scripts/firemine --help`, `scripts/overgear --help` and each command's `--help` are the exact source for options.
