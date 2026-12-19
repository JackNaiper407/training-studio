"""`studio` command line.

    studio check                      this machine's training device + a quick PyTorch test
    studio registry check [--path D]  validate registry/*.json
    studio config check FILE          validate a run config against the registry and show the result
"""

from __future__ import annotations

import argparse
import sys

from studio.core.config import ConfigError, load_run_config, resolve_run
from studio.core.licenses import DESCRIPTION
from studio.core.registry import RegistryError, load_registry


def _print_problems(title: str, problems: list[str]) -> int:
    print(f"{title} ({len(problems)} problem{'s' if len(problems) != 1 else ''}):", file=sys.stderr)
    for p in problems:
        print(f"  - {p}", file=sys.stderr)
    return 1


def cmd_check(_: argparse.Namespace) -> int:
    from studio.runner.check import main as check_main  # imports torch, so only load when asked

    return check_main()


def cmd_registry_check(args: argparse.Namespace) -> int:
    try:
        reg = load_registry(args.path)
    except RegistryError as e:
        return _print_problems("Registry is invalid", e.problems)
    print("Registry OK")
    for name in ("tasks", "plugins", "models", "adapters", "compute", "datasets", "projects", "gpus"):
        print(f"  {name:<9}: {len(getattr(reg, name))}")
    return 0


def cmd_config_check(args: argparse.Namespace) -> int:
    try:
        reg = load_registry(args.registry)
    except RegistryError as e:
        return _print_problems("Registry is invalid", e.problems)
    try:
        run = resolve_run(load_run_config(args.file), reg)
    except ConfigError as e:
        return _print_problems(f"{args.file} is invalid", e.problems)

    print(f"{args.file}: OK")
    print(f"  task     : {run.task.name}")
    print(f"  model    : {run.model.name} ({run.model.ref}) · {run.model.license}")
    print(f"  plug-in  : {run.plugin.name}")
    print(f"  dataset  : {run.dataset.name} · {run.dataset.format} · {run.dataset.license}")
    print(f"  data path: {run.dataset.path or '(not set)'}")
    print(f"  compute  : {run.compute.name} · device {run.config.device}")
    print(f"  license  : {run.license_class} ({DESCRIPTION[run.license_class]})"
          + ("; export needs confirmation" if run.needs_export_confirmation else ""))
    print(f"  preset   : {run.config.preset}")
    print("  settings : " + ", ".join(f"{k}={v}" for k, v in run.settings.items()))
    if run.bake_off:
        print("  bake-off : " + ", ".join(m.name for m in run.bake_off))
    for w in run.warnings:
        print(f"  ! {w}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="studio", description="Training Studio command line")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="show this machine's training device and test PyTorch").set_defaults(func=cmd_check)

    registry = sub.add_parser("registry", help="registry commands").add_subparsers(dest="action", required=True)
    rc = registry.add_parser("check", help="validate registry/*.json")
    rc.add_argument("--path", help="registry folder (default: the repo's registry/)")
    rc.set_defaults(func=cmd_registry_check)

    config = sub.add_parser("config", help="run config commands").add_subparsers(dest="action", required=True)
    cc = config.add_parser("check", help="validate a run config against the registry")
    cc.add_argument("file", help="path to a run config (YAML)")
    cc.add_argument("--registry", help="registry folder (default: the repo's registry/)")
    cc.set_defaults(func=cmd_config_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
