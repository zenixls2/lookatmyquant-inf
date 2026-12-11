"""Shared compile-time features for every standalone native build entry point."""
import json
import os
from pathlib import Path

DEFAULT = Path(__file__).with_name("native_build_config.json")


def configuration():
    path = Path(os.environ.get("NATIVE_BUILD_CONFIG", DEFAULT)).expanduser()
    settings = json.loads(path.read_text())
    if (not isinstance(settings, dict) or set(settings) != {"disable_debug"} or
            type(settings["disable_debug"]) is not bool):
        raise ValueError("build config must contain exactly disable_debug: true/false")
    return settings


def compiler_flags():
    disabled = configuration()["disable_debug"]
    return [f"-DNATIVE_DISABLE_DEBUG={int(disabled)}", "-g0" if disabled else "-g"]
