"""Translate a trusted project TOML into ordinary, parser-validated CLI defaults."""

import argparse
import tomllib
from pathlib import Path


def project_args(parser, argv: list[str], paths: tuple[str, ...]) -> list[str]:
    path = None
    for i, value in enumerate(argv):
        if value == "-config" and i + 1 < len(argv):
            path = argv[i + 1]
        elif value.startswith("-config="):
            path = value.split("=", 1)[1]
    if path is None:
        return argv
    project = Path(path).expanduser().resolve()
    try:
        table = tomllib.loads(project.read_text())
    except (OSError, ValueError) as exc:
        parser.error(f"-config {project}: {exc}")
    parser._ffs_apply_spelling_aliases()
    actions = parser._option_string_actions
    explicit = {actions[key].dest for arg in argv if (key := arg.split("=", 1)[0]) in actions}
    if "fmt" in explicit:
        explicit.update(("final_fmt", "glm_fmt"))
    if "glm_ortvec" in explicit:
        explicit.update(("glm_ortvec_add", "glm_ortvec_remove"))
    defaults = []
    for key, value in table.items():
        flag = "-" + key
        action = actions.get(flag)
        if not action or action.dest in {
            "config",
            "help",
            "version",
            "exec",
            "show_plan",
            "save_plan",
        }:
            parser.error(f"{project}: unsupported project option {key!r}")
        if action.dest in explicit:
            continue
        if isinstance(value, bool):
            if not value:
                inverse = key.removeprefix("no_") if key.startswith("no_") else "no_" + key
                if "-" + inverse in actions:
                    flag = "-" + inverse
                elif action.nargs == 0 and not action.default:
                    continue
                else:
                    parser.error(f"{project}: use a value for {key}")
            if actions[flag].nargs not in (0, "?"):
                parser.error(f"{project}: {key} needs a value")
            defaults.append(flag)
            continue
        if action.nargs == 0:
            parser.error(f"{project}: {key} needs true or false")
        values = value if isinstance(value, list) else [value]
        rows = values if values and isinstance(values[0], list) else [values]
        if len(rows) > 1 and not isinstance(
            action, (argparse._AppendAction, argparse._ExtendAction)
        ):
            parser.error(f"{project}: {key} does not accept repeated entries")
        for row in rows:
            if not isinstance(row, list) or not all(type(v) in (str, int, float) for v in row):
                parser.error(f"{project}: invalid values for {key}")
            args = list(map(str, row))
            for i, arg in enumerate(args):
                if action.dest in paths or (
                    action.dest in ("prebuilt_contrasts", "glm_stim_vec") and i == 1
                ):
                    args[i] = str(project.parent / Path(arg).expanduser())
            if key.endswith("_opts") and len(args) == 1:
                defaults.append(f"{flag}={args[0]}")
            else:
                defaults.extend([flag, *args])
    return defaults + argv
