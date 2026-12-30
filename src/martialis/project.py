"""A project folder: configuration file, documents, ontology and state."""

from __future__ import annotations

import os
import shutil
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

import yaml
from dotenv import set_key

from martialis.config import Settings
from martialis.errors import ConfigError

CONFIG_NAME = "martialis.yaml"
EXAMPLES = ("contracts", "maintenance")


def create_project(folder: Path, example: str | None = None) -> Path:
    """Create a project, empty or from an example, and return its configuration file."""
    target = folder / CONFIG_NAME
    if target.exists():
        raise ConfigError(f"{target} already exists")
    folder.mkdir(parents=True, exist_ok=True)
    if example:
        if example not in EXAMPLES:
            raise ConfigError(f"Unknown example '{example}'. Available: {', '.join(EXAMPLES)}")
        with as_file(files("martialis") / "examples" / example) as source:
            ignore = shutil.ignore_patterns(".martialis", "__pycache__")
            shutil.copytree(source, folder, dirs_exist_ok=True, ignore=ignore)
        return target
    (folder / "documents").mkdir(exist_ok=True)
    (folder / "ontology").mkdir(exist_ok=True)
    target.write_text((files("martialis") / "template.yaml").read_text("utf-8"), encoding="utf-8")
    return target


def update_config(path: Path, changes: dict[str, dict[str, Any]]) -> Settings:
    """Change some options of the configuration file. Comments in the file are not kept."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for section, values in changes.items():
        data[section] = {**(data.get(section) or {}), **values}
    # Validate a copy first: an invalid value must not leave a broken file behind.
    draft = path.with_name(f".{path.name}.tmp")
    try:
        draft.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        Settings.load(draft)
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)
    return Settings.load(path)


def store_secret(path: Path, name: str, value: str) -> None:
    """Save a key in the ``.env`` file next to the configuration, readable only by the user."""
    env = path.parent / ".env"
    env.touch(mode=0o600, exist_ok=True)
    set_key(str(env), name, value)
    os.environ[name] = value
