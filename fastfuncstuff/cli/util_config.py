"""ffs_util_config -- tell fastfuncstuff where AFNI, FSL, MATLAB, SPM's TPM and the rest live.

Run it once after installing, and again when something moves. It looks on PATH, in the
environment and in the usual folders, shows what it found, and writes
~/.config/fastfuncstuff/config.toml. The ffs tools, the benchmark and the demo read that
file, so nothing needs exporting in a shell startup file.

Nothing here is required: a tool that needs a missing entry says so. An environment
variable (named beside each entry in the file) still overrides the file for one job, and a
command-line flag overrides both.

A rerun keeps every entry that still works. Where it now finds something else it asks (in
a terminal) or says so (elsewhere); -redetect takes the new finds.

Examples:
    ffs_util_config                              # find everything, write the file
    ffs_util_config -show                        # what is in use now, and why
    ffs_util_config -set afni=~/abin tpm=~/spm25/tpm/TPM.nii
    ffs_util_config -fetch_tpm                   # no SPM? download its tissue priors
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

from fastfuncstuff import site_config as sc
from fastfuncstuff.cli_help import FfsArgumentParser


def _build_parser():
    p = FfsArgumentParser(prog="ffs_util_config", description=__doc__)
    p.add_argument("-show", action="store_true",
                   help="Print each entry, its value and where the value came from. Writes nothing.")  # fmt: skip
    p.add_argument("-set", nargs="+", metavar="NAME=PATH",
                   help="Set entries by hand. Either form works: a program inside the folder, or\n"
                   "the folder holding the program.\n" + "\n".join(
                       f"  {s.key:<17} {sc.KIND[s.kind]:<8} {s.what}" for s in sc.SETTINGS.values()))  # fmt: skip
    p.add_argument("-unset", nargs="+", metavar="NAME", choices=list(sc.SETTINGS),
                   help="Leave these entries out of the file.")  # fmt: skip
    p.add_argument("-redetect", action="store_true",
                   help="Replace working entries with what is found now, without asking.")  # fmt: skip
    p.add_argument("-fetch_tpm", action="store_true",
                   help="Download SPM's TPM.nii (from SPM's GitHub) if there is none here.")  # fmt: skip
    p.add_argument("-yes", action="store_true", help="Ask nothing: keep entries that work.")
    p.add_argument("-dry_run", action="store_true", help="Print the file instead of writing it.")
    return p


def _version(key: str, path: str) -> str:
    """AFNI's and FSL's version: with two installs, the folder alone does not say which."""
    if key == "fsl":
        try:
            with open(f"{path}/etc/fslversion") as f:
                return "FSL " + f.read().split(":")[0].strip()
        except OSError:
            return ""
    if key != "afni":
        return ""
    try:
        out = subprocess.run([f"{path}/afni", "-ver"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    # "Precompiled binary linux_ubuntu_24_64: Dec 20 2026 (Version AFNI_26.3.18 'Name')"
    m = re.search(r":\s*(\w+ +\d+ \d{4}) \(Version (AFNI_[\w.]+)", out.stdout)
    return f"{m[2]}, built {m[1]}" if m else ""


def _same(a: str, b: str) -> bool:
    return a == b or os.path.realpath(a) == os.path.realpath(b)


def _line(key: str, value: str | None, note: str) -> None:
    ver = _version(key, value) if value else ""
    print(f"  {key:<17} {sc.KIND[sc.SETTINGS[key].kind]:<8} {value or '-'}" + (f"   [{'; '.join(x for x in (ver, note) if x)}]"
                                           if ver or note else ""))  # fmt: skip


def _parse_set(pairs: list[str], error) -> dict[str, str]:
    out = {}
    for pair in pairs:
        key, eq, value = pair.partition("=")
        key = key.strip().lower()
        if not eq or key not in sc.SETTINGS:
            error(f"-set takes NAME=PATH, NAME one of {', '.join(sc.SETTINGS)}: got {pair!r}")
        value = sc.coerce(key, os.path.abspath(os.path.expanduser(value.strip())))
        if not sc.valid(key, value):
            s = sc.SETTINGS[key]
            need = f" holding {' or '.join(s.signature)}" if s.signature else ""
            error(f"{key} wants a {sc.KIND[s.kind]}{need} ({s.what}); {value} is not one")
        out[key] = value
    return out


def show() -> None:
    p = sc.config_path()
    print(f"Config file: {p} {'' if p and p.is_file() else '(not written yet)'}".rstrip())
    stored = sc.load()
    section = None
    for s in sc.SETTINGS.values():
        if s.section != section:
            section = s.section
            print(f"\n{section}")
        value, src = sc.source(s.key)
        notes = {"environment": f"from ${s.env}", "config": "", "search": "found, not in the file",
                 "missing": f"none: {s.what}"}[src]  # fmt: skip
        if src == "environment" and not sc.valid(s.key, value):
            notes += ", but it is not there"
        old = stored.get(s.key)
        if old and src == "environment" and value and not _same(old, value):
            notes += f", over the file's {old}"
        elif old and src in ("search", "missing"):
            notes += f"; the file's {old} is gone"
        _line(s.key, value, notes)


def detect(redetect: bool, ask: bool) -> dict[str, str]:
    """The file's new contents: working entries kept, gone ones replaced, gaps filled."""
    stored = sc.load()
    out: dict[str, str] = {}
    section = None
    for s in sc.SETTINGS.values():
        if s.section != section:
            section = s.section
            print(f"\n{section}")
        env = os.path.expanduser(os.environ.get(s.env, "").strip())
        finds = ([env] if sc.valid(s.key, env) else []) + sc.candidates(s.key)
        found = finds[0] if finds else None
        old = stored.get(s.key)
        works = sc.valid(s.key, old)
        note = ""
        if old and works and found and not _same(old, found):
            if redetect:
                note = f"was {old}"
            elif ask and input(
                f"  {s.key}: the file has {old}\n    now found {found} "
                f"{_version(s.key, found)}\n    use the new one? [y/N] "
            ).strip().lower().startswith("y"):
                note = f"was {old}"
            else:
                note, found = f"kept; also found {found}", old
        elif old and works:
            found = old
        elif old:
            note = f"the file's {old} is gone"
        if found:
            out[s.key] = found
            if s.key == "afni":  # a second AFNI is the usual surprise
                for other in {os.path.realpath(o): o for o in finds}.values():
                    if not _same(other, found) and other not in note:
                        ver = _version("afni", other)
                        note += (
                            ("; " if note else "")
                            + f"also here: {other}"
                            + (f" ({ver})" if ver else "")
                        )
        _line(s.key, found, note or ("" if found else f"none: {s.what}"))
    return out


def main(argv: list[str] | None = None) -> int:
    p = _build_parser()
    args = p.parse_args(argv)
    if args.show:
        show()
        return 0
    if sc.config_path() is None:
        p.error("FFS_CONFIG=none: there is no config file to write")
    chosen = _parse_set(args.set or [], p.error)
    ask = sys.stdin.isatty() and not args.yes and not args.dry_run

    if args.set or args.unset:  # a small edit: leave everything else as it is
        values = {**sc.load(), **chosen}
        for k in args.unset or []:
            values.pop(k, None)
        for k in chosen:
            _line(k, values[k], "set")
    else:
        print("Looking for the programs and files fastfuncstuff can use")
        values = detect(args.redetect, ask)
        while ask:
            pair = input(
                "\nSet or correct one (NAME=PATH; the second column says folder, program or file),\n"
                "or Enter to finish: "
            ).strip()
            if not pair:
                break
            try:
                values |= _parse_set([pair], _refuse)
            except ValueError as exc:
                print(f"  {exc}")

    if args.fetch_tpm and not values.get("tpm"):
        values["tpm"] = str(_fetch_tpm())
        _line("tpm", values["tpm"], "downloaded")
    if args.dry_run:
        print("\n" + sc.render(values), end="")
        return 0
    path = sc.save(values)
    print(f"\nWrote {path} ({len(values)} of {len(sc.SETTINGS)} entries).")
    for k in values:
        s = sc.SETTINGS[k]
        env = os.environ.get(s.env, "").strip()
        if env and not _same(os.path.expanduser(env), values[k]):
            print(f"note: ${s.env} is set to {env}, which overrides the file's {k}.")
    if not values.get("tpm"):
        print("No TPM.nii (ffs_segment needs one): rerun with -fetch_tpm to download SPM's.")
    return 0


def _refuse(msg: str):
    raise ValueError(msg)


def _fetch_tpm():
    from fastfuncstuff.benchmark.fetch import download
    from fastfuncstuff.demo.tools import TPM_URL

    dest = sc.downloaded_tpm()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"Downloading {TPM_URL}")
    download(TPM_URL, part)
    part.replace(dest)
    return dest


if __name__ == "__main__":
    sys.exit(main())
