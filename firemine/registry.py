"""Registered models: explicit paths only (never globbed, never chosen by modification time).

<data>/registry.json holds each model's path, options (such as an explicit Strata pack) and its
last descriptor with the size and mtime of every file it was read from; a changed file, or a
descriptor written by an older classifier, is classified again the next time the registry is listed. A model may also carry the start
adopted for it (`options["start"]`, `Registry.set_start`) and, beside its options, what real starts of it measured of the card's memory
(`measured_memory`, `Registry.set_measured`) and in how large steps a prompt of it can be read (`measured_steps`, `Registry.set_steps`).
"""
from __future__ import annotations

import os
import time

from . import classify as classify_module
from .jsonstore import JsonStore

SCHEMA_VERSION = 1


class RegistryError(ValueError):
    def __init__(self, code: str, message: str, **params):
        super().__init__(message)
        self.code = code
        self.message = message
        self.params = params


def file_signature(paths: list) -> list:
    out = []
    for path in paths:
        try:
            stat = os.stat(path)
            out.append([path, stat.st_size, stat.st_mtime_ns])
        except OSError:
            out.append([path, None, None])
    return out


def watched_paths(descriptor: dict) -> list:
    """The files whose change makes the registry classify a model again: its own, and for an image or video model the
    text encoder, the VAE and the folders they are found in (media.py), so a companion file added later is seen."""
    return list(descriptor["files"]) + list((descriptor.get("media") or {}).get("watch") or [])


class Registry:
    def __init__(self, data_dir: str, classify=classify_module.classify):
        self.data_dir = data_dir
        self._classify = classify
        self._store = JsonStore(os.path.join(data_dir, "registry.json"), SCHEMA_VERSION, {"models": []}, good=True)

    def describe(self, path: str, options: dict | None = None) -> dict:
        """Classify without registering (raises classify.Rejection)."""
        options = options or {}
        return self._classify(path, pack_dir=options.get("pack_dir"), data_dir=self.data_dir)

    def add(self, descriptor: dict, options: dict | None = None) -> dict:
        entry = {"id": descriptor["id"], "name": descriptor["name"], "path": descriptor["path"],
                 "added_at": time.time(), "options": options or {}, "descriptor": descriptor,
                 "descriptor_version": classify_module.DESCRIPTOR_VERSION,
                 "signature": file_signature(watched_paths(descriptor)), "error": None}
        with self._store.update() as data:
            for existing in data["models"]:
                if existing["path"] == descriptor["path"] or existing["id"] == descriptor["id"]:
                    raise RegistryError("already_registered", "%s is already registered as %s"
                                        % (descriptor["path"], existing["id"]), id=existing["id"])
            data["models"].append(entry)
        return entry

    def remove(self, model_id: str) -> bool:
        with self._store.update() as data:
            kept = [m for m in data["models"] if m["id"] != model_id]
            removed = len(kept) != len(data["models"])
            data["models"] = kept
        return removed

    def set_start(self, model_id: str, start: dict | None) -> dict:
        """Adopt `start` ({"engine": str, "options": dict, "config_patch": dict | None}) for the model: `App.start_engine` begins a start of
        that engine with these options, and the request's own win key by key. The `config_patch`, which may be missing, holds what the engine
        has beside its options (its own arguments, its variables, the K/V type: `config.PATCHABLE`), laid over the launcher's configuration
        for that start alone. None removes the start. Stored in the entry's options, beside what it was registered with (the classifier
        ignores it). Raises RegistryError("unknown_model") for an id that is not registered."""
        with self._store.update() as data:
            for entry in data["models"]:
                if entry["id"] == model_id:
                    if start is None:
                        entry["options"].pop("start", None)
                    else:
                        entry["options"]["start"] = start
                    return entry
        raise RegistryError("unknown_model", "no registered model %r" % model_id, id=model_id)

    def set_measured(self, model_id: str, engine: str, figures: dict | None) -> dict:
        """Keep what real starts of the model on `engine` measured of the card's memory (`overgear memfit`): the rows of that engine are then made with it in the place of the matrix's
        formula (`App.decide`, `matrix._llama_measured`, which reads these keys). `figures` has what the starts ran with (`kv_bytes`, `ubatch`, `draft_ubatch`, `drafter`), the two costs
        (`context_bytes_per_token`, and `beside_weights_bytes`, which no context changes), the longest context that a start held and the most that one took of the card (`holds`: `context`,
        `vram_bytes`) and where they come from (`of`, the registry id of the model that was measured, `build`, the sha256 of the engine's binary, and `at`). None takes the engine's away.
        They are the entry's own key and no start option: a new classification leaves them, and they go with the entry. Raises RegistryError("unknown_model") for an id that is not
        registered."""
        with self._store.update() as data:
            for entry in data["models"]:
                if entry["id"] == model_id:
                    kept = {name: value for name, value in {**entry.pop("measured_memory", {}), engine: figures}.items() if value is not None}
                    if kept:
                        entry["measured_memory"] = kept
                    return entry
        raise RegistryError("unknown_model", "no registered model %r" % model_id, id=model_id)

    def measured(self, model_id: str) -> dict:
        """{engine: figures} of what `set_measured` keeps for the model, {} for a model with none and for an id that is not registered."""
        return next((entry.get("measured_memory") or {} for entry in self._store.read()["models"] if entry["id"] == model_id), {})

    def set_steps(self, model_id: str, engine: str, figures: dict) -> dict:
        """Keep the larger steps that a prompt of the model can be read in on `engine` while few cells of the context are in use, as `overgear steps` measured them: the rows of that engine take them from here
        (`matrix.llama_steps`). `figures` has what the start ran with (`kv_bytes`, `ubatch`, `experts_on_host`, `drafter`: `matrix.llama_steps_with`), its `context`, `steps` ([[tokens of a step, the most cells in use for it], ...], []
        when none fits what the start reserves), the MiB of the reserved buffers (`reserved_mib`) and those that the steps add to the K/V cache (`adds_mib`), and where they come from (`build`, `at`). They take the place of
        those of the same start at the same context, and of no other: the steps of a short context are not those of a long one. The entry's own key, as `measured_memory` is. Raises RegistryError("unknown_model") for an id that is not registered."""
        with self._store.update() as data:
            for entry in data["models"]:
                if entry["id"] == model_id:
                    start = lambda found: [found.get(key) for key in ("kv_bytes", "ubatch", "experts_on_host", "drafter", "context")]  # noqa: E731
                    others = [found for found in entry.get("measured_steps", {}).get(engine, []) if start(found) != start(figures)]
                    entry["measured_steps"] = {**entry.get("measured_steps", {}), engine: sorted([*others, figures], key=lambda found: found["context"])}
                    return entry
        raise RegistryError("unknown_model", "no registered model %r" % model_id, id=model_id)

    def steps(self, model_id: str) -> dict:
        """{engine: [figures, ...]} of what `set_steps` keeps for the model, the shortest context first, {} for a model with none and for an id that is not registered."""
        return next((entry.get("measured_steps") or {} for entry in self._store.read()["models"] if entry["id"] == model_id), {})

    def get(self, model_id: str):
        for entry in self.list():
            if entry["id"] == model_id:
                return entry
        return None

    def list(self) -> list:
        """All entries, re-classifying those whose files or descriptor version changed."""
        entries = self._store.read()["models"]
        if not any(self._stale(e) for e in entries):
            return entries
        with self._store.update() as data:
            for entry in data["models"]:
                if self._stale(entry):
                    self._refresh(entry)
            return data["models"]

    @staticmethod
    def _stale(entry: dict) -> bool:
        return (entry.get("descriptor_version") != classify_module.DESCRIPTOR_VERSION
                or file_signature([path for path, _, _ in entry["signature"]]) != entry["signature"])

    def _refresh(self, entry: dict) -> None:
        try:
            descriptor = self.describe(entry["path"], entry.get("options"))
        except classify_module.Rejection as rejection:
            entry["error"] = rejection.to_dict()
            entry["descriptor_version"] = classify_module.DESCRIPTOR_VERSION
            entry["signature"] = file_signature([path for path, _, _ in entry["signature"]])
            return
        entry.update(descriptor=descriptor, name=descriptor["name"], error=None,
                     descriptor_version=classify_module.DESCRIPTOR_VERSION,
                     signature=file_signature(watched_paths(descriptor)))
