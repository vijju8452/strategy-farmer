"""Strategy registry with auto-discovery."""
from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
from pathlib import Path
from typing import Dict, List, Tuple, Type

from strategies.base import Strategy

_STRATEGY_CACHE: Dict[str, Type[Strategy]] = {}
_DISCOVERY_DONE = False


def _discover() -> None:
    global _DISCOVERY_DONE
    if _DISCOVERY_DONE:
        return
    package_path = Path(__file__).resolve().parent.parent / "strategies"
    for module_info in pkgutil.iter_modules([str(package_path)]):
        if module_info.name.startswith("__"):
            continue
        module_name = f"strategies.{module_info.name}"
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[registry] failed to import {module_name}: {exc}")
            continue
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, Strategy) and obj is not Strategy:
                instance: Strategy = obj()  # type: ignore[call-arg]
                key = instance.name
                _STRATEGY_CACHE[key] = obj
    _DISCOVERY_DONE = True


def list_strategies() -> List[Tuple[str, Type[Strategy], str, List[str]]]:
    _discover()
    result = []
    for cls in _STRATEGY_CACHE.values():
        inst = cls()
        result.append((inst.name, cls, inst.version, list(inst.tags)))
    return sorted(result, key=lambda x: x[0])


def _load_param_override(name: str) -> Dict[str, object]:
    path = Path("params_override") / f"{name}.json"
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[registry] failed to load override for {name}: {exc}")
    return {}


def load(name: str) -> Strategy:
    _discover()
    if name not in _STRATEGY_CACHE:
        raise KeyError(f"Strategy {name} not found")
    cls = _STRATEGY_CACHE[name]
    instance = cls()
    override = _load_param_override(name)
    if override:
        instance.PARAMS = {**instance.PARAMS, **override}
    return instance


__all__ = ["list_strategies", "load"]
