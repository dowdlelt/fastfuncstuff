"""Read-only views of the same family plans and task designs the script uses."""

from pathlib import Path

from . import config, emit, glm
from .family import family_dir, signature
from .plan import Plan, effective_anat_source


def _model(task, runs, opt, root, folder):
    from fastfuncstuff.design.spec import load_spec

    path = folder / glm.spec_path(task, opt)
    events = emit.events_for_task(task, runs, root, opt)
    state = "new design" if events else "skipped (no events)"
    if not opt.run_glm:
        state = "disabled"
    requested, skipped = glm.nuisance_specs(task, opt, runs)
    selected = requested if events and opt.run_glm else []
    if events and opt.run_glm and path.is_file() and not opt.glm_spec_overwrite:
        selected = load_spec(path).nuisance
        state = glm._kept_status(path, task, opt, runs)
    names = list(dict.fromkeys(s.label for s in selected))
    rest = opt.rest_analysis if glm.rest_target(opt, runs) else []
    fc_names = (
        list(dict.fromkeys(n.label for n in requested if n.label != "denoise"))
        if "fc" in rest
        else []
    )
    sources = {}
    for key, entry in config.GLM_ORTVEC.items():
        required = entry.get("requires")
        if key in names:
            status = "in design"
        elif key in fc_names:
            status = "FC nuisance"
        elif key == "denoise" and (len(runs) < 2 or not events):
            status = "off"
        elif key == "micare" and not any(p.bold.is_multiecho for p in runs):
            status = "off"
        elif required and not getattr(opt, required):
            status = "requested but unavailable" if key in skipped else "off"
        elif entry["transform"] == "deriv":
            status = "available from motion"
        else:
            status = "saved for inspection"
        sources[key] = status
    return dict(
        rest=rest,
        fc_nuisance=fc_names,
        selection=(
            [("HRF full fit" if len(runs) == 1 else "HRF cross-validation")]
            if opt.run_glm and opt.hrfopt and events
            else []
        )
        + (
            [("denoise skipped (one run)" if len(runs) == 1 else "denoise cross-validation")]
            if opt.run_glm and opt.denoise and events
            else []
        ),
        task=task,
        runs=len(runs),
        events=events,
        design=str(path),
        state=state,
        nuisance=names,
        sources=sources,
        blur_mm=emit._task_blur(opt, task),
    )


def describe(plan: Plan, root: str, work_dir: str) -> dict:
    opt = plan.options
    families = []
    for label, sub in [(family_dir(f), p) for f, p in plan.family_plans] or [(".", plan)]:
        so = sub.options
        folder = Path(work_dir) / label
        runs = []
        first = emit._first_by_session(sub)
        fmt = ".nii" + so.fmt
        lane = emit._primary_lane(sub)
        for pr in sub.runs:
            anchor = first[pr.bold.session]
            surface = emit.surface_chain(pr) if so.surface_target else []
            echoes = range(1, pr.bold.n_echoes + 1) if pr.bold.is_multiecho else []
            base = emit._xrun_base(pr, anchor, lane)
            runs.append(
                dict(
                    id=emit._frag(pr),
                    session=pr.bold.session,
                    run=pr.bold.run,
                    ref_fmap=pr.ref_fmap_id,
                    xrun_base=base.replace("$FMT", so.fmt) if base else None,
                    surface_chain=surface,
                    surface_files=emit.chain_files(pr, fmt, so, tokens=surface),
                    echo_inputs=[str(path) for path in pr.bold.echo_mags],
                    echo_chains=[
                        dict(
                            volume=emit.chain_files(pr, fmt, so, echo=e),
                            surface=emit.chain_files(pr, fmt, so, tokens=surface, echo=e),
                        )
                        for e in echoes
                    ],
                    task=pr.bold.task,
                    input=str(pr.bold.mag_path),
                    fieldmap=pr.fmap.fmap_id if pr.fmap else None,
                    field_kind=("GRE" if pr.fmap.is_b0 else "PE") if pr.fmap else "",
                    inherited=pr.fmap_inherited,
                    sbref=pr.use_sbref,
                    multiecho=pr.bold.is_multiecho,
                    transforms=list(reversed(pr.warp_chain)),
                    application_files=emit.chain_files(pr, fmt, so),
                    model_input=str(folder / emit.model_input(pr, so, so.final_fmt)),
                    output=str(folder / f"stage10.final.{emit._frag(pr)}.nii{so.final_fmt}"),
                )
            )
        models = [_model(t, prs, so, root, folder) for t, prs in glm.runs_by_task(sub).items()]
        skipped = []
        for key, token, reason in [
            ("xrun", "wxrun_lin", "reference run only"),
            ("xfmap", "xfmap_lin", "no other fieldmap group"),
            ("xses", "xses_lin", "one session"),
            ("anat", "anat_lin", "EPI output"),
        ]:
            if not any(token in r["transforms"] for r in runs):
                skipped.append(f"{key} ({reason})")
        families.append(
            dict(
                folder=label,
                geometry=signature(sub.runs[0].bold).describe(),
                reference=sub.ref_session,
                lane=lane,
                borrowed=bool(so.ref_file or so.grand_reference),
                anat_source=effective_anat_source(sub) if so.go_to_anat else None,
                runs=runs,
                models=models,
                skipped=skipped,
            )
        )
    return dict(
        subject=plan.subject,
        run_glm=opt.run_glm,
        recipe=opt.recipe,
        device=opt.device,
        work_dir=work_dir,
        space="MNI" if opt.do_mni else "anatomical" if opt.go_to_anat else "EPI",
        anatomy=opt.anat_path,
        skull_strip=bool(opt.anat_path and opt.anat_skull),
        anat_method=opt.anat_nonlin_method
        if opt.anat_nonlin
        else "rigid"
        if opt.go_to_anat
        else "off",
        formats=["nii" + ext for ext in (opt.fmt, opt.final_fmt, opt.glm_fmt)],
        surfaces=opt.surface_target or [],
        surface_glm=opt.surface_glm,
        surface_blur_mm=opt.surface_glm_blur,
        slice_timing=opt.slicetiming_method,
        ica_blur_mm=opt.ica_blur,
        fc_atlas=opt.fc_atlas,
        fc_seed=opt.fc_seed_1d,
        micare=(opt.micare_mode + (" (tedana)" if opt.micare_backend == "tedana" else ""))
        if opt.micare
        else "off",
        nordic=opt.want_nordic,
        motsim=opt.motsim,
        physio=opt.physio,
        backends={k: getattr(opt, k + "_backend") for k in config.NL_STAGE_KEYS},
        stage_options={k: opt.stage_opts(k) for k in config.STAGE_OPT_KEYS},
        families=families,
    )


def summary(report: dict, view: str = "overview") -> str:
    lines = [
        f"sub-{report['subject']}  ·  {report['recipe']}  ·  {report['device']}",
        f"Output  {report['space']}  ·  {report['work_dir']}",
        "Working / final / stats  " + " / ".join(report["formats"]),
        f"Anatomy  {report['anatomy'] or '—'}  ·  {report['anat_method']}",
        f"Slice timing  {report['slice_timing']}  ·  NORDIC {report['nordic']}  ·  Physio {report['physio']}",
    ]
    if report["micare"] != "off":
        lines.append("MICARE  " + report["micare"])
    if report["surfaces"]:
        lines.append("Surfaces  " + ", ".join(report["surfaces"]))
    for family in report["families"]:
        lines.append(
            f"\n{family['folder']}  ·  {len(family['runs'])} run(s)  ·  reference session {family['reference'] or '—'}"
        )
        if view != "analysis":
            lines.append("  " + family["geometry"])
            for run in family["runs"]:
                lines.append(f"  {run['id']}  " + " → ".join(run["transforms"]))
                if run["fieldmap"]:
                    origin = "inherited" if run["inherited"] else "assigned"
                    lines.append(f"    {run['field_kind']} {run['fieldmap']} ({origin})")
                if view == "registration":
                    lines += [
                        f"    {run['input']} → {run['output']}",
                        *("    " + s for s in run["application_files"]),
                    ]
            if family["skipped"]:
                lines.append("  Skipped  " + ", ".join(family["skipped"]))
            if view == "registration":
                tokens = {t.removeprefix("w") for run in family["runs"] for t in run["transforms"]}
                for key, backend in report["backends"].items():
                    if key in tokens and (key != "anat_nl" or report["anat_method"] == "register"):
                        lines.append(f"  {key}  {backend}  {report['stage_options'][key]}")
        if view != "registration":
            for model in family["models"]:
                lines.append(f"  {model['task']}  ·  {model['runs']} run(s)  ·  {model['state']}")
                lines.append("    GLM nuisance  " + (", ".join(model["nuisance"]) or "none"))
                for source, status in model["sources"].items():
                    if status not in ("off", "in design"):
                        lines.append(f"    {source:<16} {status}")
                if model["selection"]:
                    lines.append("    " + ", ".join(model["selection"]))
                if "fc" in model["rest"]:
                    lines.append("    FC nuisance  " + (", ".join(model["fc_nuisance"]) or "none"))
                if "ica" in model["rest"]:
                    lines.append(f"    ICA blur (mm)  {report['ica_blur_mm'] or 'off'}")
                if view == "analysis":
                    if model["blur_mm"]:
                        lines.append(f"    GLM blur (mm)  {model['blur_mm']}")
                    if model["events"] and report["run_glm"]:
                        lines.append("    " + model["design"])
                    lines.extend("    " + s for s in model["events"])
    return "\n".join(lines)
