<!-- anchor: ## What would make the models faster here -->
{{heading}}

overgear moved the pin of `{{family}}` on {{date}}: bump `{{bump}}`, dossier `{{dossier}}`. This record is made from the bump's own files (`BUMP.json` and the results of its final batch) and is committed with the build script, the patch files and their table; nothing in it is typed by hand.

| | |
|---|---|
| Engine | `{{family}}` |
| Pin | from `{{pin_from}}` ({{ref_from}}) to `{{pin_to}}` ({{ref}}, committed {{commit_date}}) |

Firemine's patches were replayed on the new commit in the order the build script applies them (`git apply --check`: the context must match exactly, with no fuzz and no three-way merge). `clean`: it applies. `ported`: a code job carried it over. `upstream`: the new commit has the change, so the patch is dropped.

{{patches_table}}

Checks: {{checks}}

{{models}}
