"""Component classification by tedana decision trees.

A port of tedana's ``ComponentSelector`` and the selection nodes used by its bundled
``tedana_orig``, ``meica`` and ``minimal`` trees (tedana is LGPL-2.1, relicensed here
under the GPL as that license permits; the tree JSON files in ``trees/`` are tedana's).
Any tree in tedana's JSON format that uses these nodes runs unchanged.

The table is a few dozen rows, so this is plain pandas; what matters is reproducing
tedana's decisions exactly, including its quirks (noted inline), so a component is
accepted here exactly when tedana would accept it.
"""

from __future__ import annotations

import json
import operator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import scoreatpercentile

from fastfuncstuff.micare.metrics import decision_table_score, f_bounds

TREE_DIR = Path(__file__).parent / "trees"
BUILTIN_TREES = ("tedana_orig", "meica", "minimal")
_OPS = {">": operator.gt, ">=": operator.ge, "==": operator.eq, "<=": operator.le, "<": operator.lt}


def load_tree(tree: str) -> dict:
    path = TREE_DIR / f"{tree}.json" if tree in BUILTIN_TREES else Path(tree)
    if not path.is_file():
        raise FileNotFoundError(f"No decision tree {tree!r} (built in: {', '.join(BUILTIN_TREES)})")
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Elbows and helpers (tedana.selection.selection_utils)
# ---------------------------------------------------------------------------


def getelbow(arr: Any, return_val: bool = False):
    arr = np.sort(np.asarray(arr, dtype=float))[::-1]
    n = arr.shape[0]
    coords = np.array([np.arange(n), arr])
    p = coords - coords[:, 0].reshape(2, 1)
    b = p[:, -1]
    b_hat = np.reshape(b / np.sqrt((b**2).sum()), (2, 1))
    proj = p - np.dot(b_hat.T, p) * np.tile(b_hat, (1, n))
    idx = np.sqrt((proj**2).sum(axis=0)).argmax()
    return arr[idx] if return_val else idx


def kappa_elbow_kundu(table: pd.DataFrame, n_independent: int, comps2use: list[int]):
    kappas = table.loc[comps2use, "kappa"].to_numpy()
    _, _, f01 = f_bounds(n_independent)
    nonsig = kappas[kappas < f01]
    all_elbow = getelbow(kappas, return_val=True)
    if nonsig.size >= 6:
        nonsig_elbow = getelbow(nonsig, return_val=True)
        elbow = np.min((nonsig_elbow, all_elbow))
    else:
        elbow, nonsig_elbow = all_elbow, None
    # tedana quirk: positions within comps2use are used as table labels. Identical when
    # comps2use is every component, which is how the bundled trees call it.
    high = np.squeeze(np.argwhere(kappas > all_elbow))
    varex_upper_p = np.median(table.loc[high, "variance explained"])
    return elbow, all_elbow, nonsig_elbow, varex_upper_p


def get_extend_factor(n_vols: int | None = None, extend_factor: float | None = None) -> float:
    if extend_factor:
        return float(extend_factor)
    if n_vols is None:
        raise ValueError("get_extend_factor needs n_vols or extend_factor")
    if n_vols < 90:
        return 3.0
    if n_vols < 110:
        return 2.0 + (n_vols - 90) / 20.0
    return 2.0


class Selector:
    """Runs a decision tree over a component table (tedana ``ComponentSelector``)."""

    def __init__(self, tree: str | dict, n_echos: int, n_vols: int, n_independent: int | None):
        self.tree = load_tree(tree) if isinstance(tree, str) else tree
        self.cross: dict[str, Any] = {
            "n_echos": n_echos,
            "n_vols": n_vols,
            "n_independent_echos": n_independent,
        }
        self.node_idx = 0
        self.table: pd.DataFrame = pd.DataFrame()
        self.status: pd.DataFrame = pd.DataFrame()

    # -- bookkeeping --------------------------------------------------------

    @property
    def n_indep(self) -> int:
        return self.cross["n_independent_echos"] or self.cross["n_echos"]

    def comps(self, decide: Any) -> list[int]:
        cls = self.table["classification"]
        if isinstance(decide, (str, int)):
            decide = [decide]
        if decide[0] == "all":
            return list(range(len(self.table)))
        if all(isinstance(d, str) for d in decide):
            out: set[int] = set()
            for d in decide:
                out |= set(self.table.index[cls == d].tolist())
            return sorted(out)
        return list(decide)

    def _tag(self, idx, tag: str | None) -> None:
        if tag is None:
            return
        new = {s.strip() for s in tag.split(",")}
        for i in idx:
            cur = self.table.at[i, "classification_tags"]
            have = set(cur.split(",")) if isinstance(cur, str) and cur else set()
            self.table.at[i, "classification_tags"] = ",".join(sorted(have | new))

    def classify(
        self,
        decision: pd.Series,
        if_true: str,
        if_false: str,
        tag_if_true: str | None = None,
        tag_if_false: str | None = None,
    ) -> None:
        for state, new, tag in ((True, if_true, tag_if_true), (False, if_false, tag_if_false)):
            idx = decision.index[np.asarray(decision) == state]
            if idx.empty:
                continue
            if new != "nochange":
                self.table.loc[idx, "classification"] = new
            self._tag(idx, tag)
        self.status[f"Node {self.node_idx}"] = self.table["classification"]

    def _value(self, val: Any, comps: list[int]) -> Any:
        if isinstance(val, str):
            if val in self.table.columns:
                return self.table.loc[comps, val].copy()
            if val in self.cross:
                return self.cross[val]
            raise ValueError(f"{val} is neither a component metric nor a cross-component metric")
        return val

    def _scale(self, val: Any) -> Any:
        return self.cross[val] if isinstance(val, str) else val

    # -- nodes --------------------------------------------------------------

    def manual_classify(
        self,
        decide_comps,
        new_classification,
        clear_classification_tags=False,
        tag=None,
        dont_warn_reclassify=False,
        **_,
    ):
        comps = self.comps(decide_comps)
        if comps:
            self.classify(pd.Series(True, index=comps), new_classification, "nochange", tag)
        if clear_classification_tags:
            self.table["classification_tags"] = ""

    def dec_left_op_right(
        self,
        if_true,
        if_false,
        decide_comps,
        op,
        left,
        right,
        left_scale=1,
        right_scale=1,
        op2=None,
        left2=None,
        right2=None,
        left2_scale=1,
        right2_scale=1,
        op3=None,
        left3=None,
        right3=None,
        left3_scale=1,
        right3_scale=1,
        tag_if_true=None,
        tag_if_false=None,
        **_,
    ):
        comps = self.comps(decide_comps)
        if not comps:
            return
        clauses = [(op, left, right, left_scale, right_scale)]
        if op2 is not None:
            clauses.append((op2, left2, right2, left2_scale, right2_scale))
        if op3 is not None:
            clauses.append((op3, left3, right3, left3_scale, right3_scale))
        decision = None
        for o, lft, rgt, ls, rs in clauses:
            stmt = _OPS[o](
                self._scale(ls) * self._value(lft, comps), self._scale(rs) * self._value(rgt, comps)
            )
            decision = stmt if decision is None else decision * stmt
        if not isinstance(decision, pd.Series):
            decision = pd.Series(bool(decision), index=comps)
        self.classify(decision, if_true, if_false, tag_if_true, tag_if_false)

    def dec_variance_lessthan_thresholds(
        self,
        if_true,
        if_false,
        decide_comps,
        var_metric="variance explained",
        single_comp_threshold=0.1,
        all_comp_threshold=1.0,
        tag_if_true=None,
        tag_if_false=None,
        **_,
    ):
        comps = self.comps(decide_comps)
        if not comps:
            return
        variance = self.table.loc[comps, var_metric]
        decision = variance < single_comp_threshold
        while variance[decision].sum() > all_comp_threshold:
            decision[variance == variance[decision].max()] = False
        self.classify(decision, if_true, if_false, tag_if_true, tag_if_false)

    def calc_median(self, decide_comps, metric_name, median_label, **_):
        comps = self.comps(decide_comps)
        if comps:
            self.cross[f"median_{median_label}"] = np.median(self.table.loc[comps, metric_name])

    def calc_kappa_elbow(self, decide_comps, **_):
        comps = self.comps(decide_comps)
        if comps:
            out = kappa_elbow_kundu(self.table, self.n_indep, comps)
            for k, val in zip(
                (
                    "kappa_elbow_kundu",
                    "kappa_allcomps_elbow",
                    "kappa_nonsig_elbow",
                    "varex_upper_p",
                ),
                out,
                strict=True,
            ):
                self.cross[k] = val

    def calc_rho_elbow(
        self, decide_comps, subset_decide_comps="unclassified", rho_elbow_type="kundu", **_
    ):
        comps = self.comps(decide_comps)
        if not comps:
            return
        subset = self.comps(subset_decide_comps)
        f05, _, _ = f_bounds(self.n_indep)
        all_elbow = getelbow(self.table.loc[comps, "rho"].to_numpy(), return_val=True)
        if not subset:
            uncl_elbow, elbow = None, all_elbow
        else:
            uncl_elbow = getelbow(self.table.loc[subset, "rho"], return_val=True)
            if rho_elbow_type == "kundu":
                elbow = np.mean((all_elbow, uncl_elbow, f05))
            else:
                elbow = np.maximum(all_elbow, uncl_elbow)
        name = f"rho_elbow_{rho_elbow_type}"
        self.cross.update(
            {
                name: elbow,
                "rho_allcomps_elbow": all_elbow,
                "rho_unclassified_elbow": uncl_elbow,
                "elbow_f05": f05,
            }
        )

    def dec_classification_doesnt_exist(
        self,
        new_classification,
        decide_comps,
        class_comp_exists,
        at_least_num_exist=1,
        tag=None,
        **_,
    ):
        comps = self.comps(decide_comps)
        exist = self.comps(class_comp_exists)
        if comps and len(exist) < at_least_num_exist:
            self.classify(pd.Series(True, index=comps), new_classification, "nochange", tag)

    def dec_reclassify_high_var_comps(self, new_classification, decide_comps, tag=None, **_):
        comps = self.comps(decide_comps)
        if not comps:
            return
        keep = list(comps)
        for _ in range(3):
            tmp = self.table.loc[keep].sort_values(by=["variance explained"], ascending=False)
            diff = tmp["variance explained"].diff(-1).fillna(0)
            keep = tmp.loc[diff < self.cross["varex_upper_p"]].index.values
        decision = pd.Series(True, index=comps)
        decision.loc[keep] = False
        self.classify(decision, new_classification, "nochange", tag)

    def calc_varex_thresh(
        self, decide_comps, thresh_label, percentile_thresh, num_highest_var_comps=None, **_
    ):
        label = (thresh_label or "").lower()
        name = f"varex_{label}_thresh" if label else "varex_thresh"
        comps = self.comps(decide_comps)
        if isinstance(num_highest_var_comps, str):
            num_highest_var_comps = self.cross.get(num_highest_var_comps)
        if not comps:
            return
        varex = self.table.loc[comps, "variance explained"]
        if num_highest_var_comps is None:
            self.cross[name] = scoreatpercentile(varex, percentile_thresh)
        else:
            n = min(int(num_highest_var_comps), len(comps))
            self.cross[name] = scoreatpercentile(
                np.sort(varex.to_numpy())[::-1][:n], percentile_thresh
            )
        self.cross[f"{label}_perc" if label else "perc"] = percentile_thresh

    def calc_extend_factor(self, extend_factor=None, **_):
        self.cross["extend_factor"] = get_extend_factor(self.cross["n_vols"], extend_factor)

    def calc_max_good_meanmetricrank(self, decide_comps, metric_suffix=None, **_):
        name = (
            f"max_good_meanmetricrank_{metric_suffix}"
            if metric_suffix
            else "max_good_meanmetricrank"
        )
        comps = self.comps(decide_comps)
        if comps:
            self.cross[name] = self.cross["extend_factor"] * len(comps)

    def calc_varex_kappa_ratio(self, decide_comps, **_):
        comps = self.comps(decide_comps)
        if not comps:
            return
        t = self.table.loc[comps]
        rate = (np.nanmax(t["kappa"]) - np.nanmin(t["kappa"])) / (
            np.nanmax(t["variance explained"]) - np.nanmin(t["variance explained"])
        )
        self.cross["kappa_rate"] = rate
        self.table["varex kappa ratio"] = (
            rate * self.table["variance explained"] / self.table["kappa"]
        )

    def calc_revised_meanmetricrank_guesses(self, decide_comps, restrict_factor=2, **_):
        comps = self.comps(decide_comps)
        if not comps:
            return
        t = self.table.loc[comps]
        k_el, r_el = self.cross["kappa_elbow_kundu"], self.cross["rho_elbow_kundu"]
        num_acc = int(
            np.mean([np.sum((t["kappa"] > k_el) & (t["rho"] < r_el)), np.sum(t["kappa"] > k_el)])
        )
        score = decision_table_score(
            descending=[
                t["kappa"].to_numpy(),
                t["dice_FT2"].to_numpy(),
                t["signal-noise_t"].to_numpy(),
                t["countsigFT2"].to_numpy(),
            ],
            ascending=[t["countnoise"].to_numpy()],
        )
        col = f"d_table_score_node{self.node_idx}"
        self.table[col] = np.nan
        self.table.loc[comps, col] = score
        self.cross.update(
            {
                "num_acc_guess": num_acc,
                "conservative_guess": num_acc / restrict_factor,
                "restrict_factor": restrict_factor,
            }
        )

    # -- driver -------------------------------------------------------------

    def select(self, table: pd.DataFrame) -> Selector:
        self.table = table.copy()
        self.table["classification"] = "unclassified"
        self.table["classification_tags"] = ""
        self.status = self.table[["Component", "classification"]].rename(
            columns={"classification": "initialized classification"}
        )
        for idx, node in enumerate(self.tree["nodes"]):
            self.node_idx = idx
            params = {**node.get("parameters", {}), **node.get("kwargs", {})}
            params = {k: (self.cross[k] if v is None else v) for k, v in params.items()}
            fn = getattr(self, node["functionname"], None)
            if fn is None:
                raise NotImplementedError(f"decision-tree node {node['functionname']!r}")
            fn(**params)
        return self

    @property
    def n_likely_bold(self) -> int:
        return int(self.table["classification_tags"].str.contains("Likely BOLD").sum())

    @property
    def accepted(self) -> np.ndarray:
        return self.table.index[self.table["classification"] == "accepted"].to_numpy()

    @property
    def rejected(self) -> np.ndarray:
        return self.table.index[self.table["classification"] == "rejected"].to_numpy()
