"""Final all-driver deployment fit for the reliability-gated hybrid (RGH).

Run only after the outer evaluation has confirmed the frozen protocol.  This
script fits the final rule experts, CNN calibration, reliability gates and
inner-style temporal decoders using the all-driver out-of-fold cross-fitted
CNN scores (one held-out outer-fold model score per driver) and rule scores that are
cross-fitted over the same driver groups, then writes
``experiments/hybrid/deploy_config.json`` for live deployment with the chosen
fold's unified backbone.  It is NOT a held-out estimate.

Run from the repository root with the rule-based environment::

    .\\venv\\Scripts\\python.exe src\\rgh_deploy.py --fold 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

THESIS_ROOT = Path(__file__).resolve().parents[1]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
SRC_ROOT = THESIS_ROOT / "src"
for _path in (str(SRC_ROOT), str(THESIS_ROOT)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import rgh_common as common  # noqa: E402
from hybrid.alarm import selection_scoring  # noqa: E402
import rgh_select as rs  # noqa: E402
from hybrid import (  # noqa: E402
    DISTRACTION_RULE_FEATURES,
    DROWSINESS_RULE_FEATURES,
    load_config,
)
from hybrid.features import DISTRACTION_LIVE_RULE_FEATURES  # noqa: E402
from hybrid.hybrid_live import live_distraction_params  # noqa: E402

FOLDS_PATH = common.FOLDS_PATH
FEATURES_DIR = common.FEATURES_DIR
DEFAULT_CONFIG = common.CONFIG_PATH
DEFAULT_DEPLOY = common.HYBRID_DIR / "deploy_config.json"


def outer_test_groups() -> list[list[str]]:
    """Driver groups that the out-of-fold CNN scores were computed on."""
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))["folds"]
    return [list(folds[key]["test_drivers"]) for key in sorted(folds)]


def _aligned_indices(source_ids: np.ndarray, target_ids: np.ndarray) -> np.ndarray:
    lookup = {int(row_id): pos for pos, row_id in enumerate(source_ids)}
    return np.asarray([lookup[int(row_id)] for row_id in target_ids], dtype=np.int64)


def _combine_test_scores(
    row_ids: np.ndarray, prefix: str, fold_files: list[Path]
) -> dict[str, np.ndarray]:
    n = len(row_ids)
    fields = {
        "drowsy": ["raw_prob", "smooth_prob", "score", "threshold"],
        "yawning": ["raw_prob", "smooth_prob", "score", "threshold"],
        "distracted": ["raw_prob", "smooth_prob", "threshold"],
    }[prefix]
    arrays = {
        "raw_prob": np.full(n, np.nan),
        "smooth_prob": np.full(n, np.nan),
        "score": np.full(n, np.nan),
        "threshold": np.full(n, np.nan),
    }
    filled = np.zeros(n, dtype=np.int32)
    for path in fold_files:
        cf = np.load(path)
        cf_ids = np.asarray(cf["row_ids"], dtype=np.int64)
        order = _aligned_indices(row_ids, cf_ids)
        split = np.asarray(cf["split"], dtype=np.int64)
        if path.name.startswith("drowsiness"):
            mask = split[order] == 2
            test_positions = np.where(mask)[0]
            for name in fields:
                key = f"{prefix}_{name}" if name != "score" else f"{prefix}_score"
                if key not in cf.files:
                    continue
                values = np.asarray(cf[key], dtype=np.float64)
                arrays[name][test_positions] = values[order[test_positions]]
            filled[test_positions] += 1
        else:
            mask = (split[order] == 2) & np.asarray(
                cf["available"], dtype=bool
            )[order]
            test_positions = np.where(mask)[0]
            for name in fields:
                values = np.asarray(cf[f"{name}" if name != "score" else "smooth_prob"],
                                    dtype=np.float64)
                if name == "score":
                    continue
                arrays[name][test_positions] = values[order[test_positions]]
            filled[test_positions] += 1
    if (filled != 1).any():
        raise SystemExit(
            f"deployment score assembly for {prefix}: expected one test fold per row, "
            f"got counts {np.unique(filled, return_counts=True)}"
        )
    return arrays, filled


def load_deploy_state(
    manifest_rows: list[dict], deploy_fold: int
) -> dict[str, rs.HeadData]:
    rule = rs._load_rule_array(FEATURES_DIR / f"drowsiness_rule_fold{deploy_fold}.npz")
    row_ids = np.asarray(rule["row_ids"], dtype=np.int64)
    rows = [manifest_rows[int(row_id)] for row_id in row_ids]
    rule_names = tuple(rule["feature_names"])
    if rule_names != tuple(DROWSINESS_RULE_FEATURES):
        lookup = {name: pos for pos, name in enumerate(rule_names)}
        values = np.asarray(rule["values"], dtype=np.float64)[
            :, [lookup[name] for name in DROWSINESS_RULE_FEATURES]
        ]
        rule_names = tuple(DROWSINESS_RULE_FEATURES)
    else:
        values = np.asarray(rule["values"], dtype=np.float64)
    fold_files = [
        FEATURES_DIR / f"drowsiness_crossfit_fold{k}.npz" for k in (1, 2, 3, 4, 5)
    ]
    drivers = [str(row["driver"]) for row in rows]
    sessions = [str(row["session"]) for row in rows]
    frames = np.asarray([int(row["frame_index"]) for row in rows], dtype=np.int64)
    timestamps = np.asarray([float(row["timestamp"]) for row in rows], dtype=np.float64)
    validity_col = {name: index for index, name in enumerate(rule_names)}
    out: dict[str, rs.HeadData] = {}
    for head, mask_key, label_key, validity_feature in (
        ("drowsy", "m_drowsy", "y_drowsy", "ear_valid"),
        ("yawning", "m_yawning", "y_yawning", "mar_valid"),
    ):
        arrays, _ = _combine_test_scores(row_ids, head, fold_files)
        has_eye, has_mouth, has_face = np.ones((3, len(rows)), dtype=bool)
        # Use availability flags from the fold files that scored each row.
        for path in fold_files:
            cf = np.load(path)
            cf_ids = np.asarray(cf["row_ids"], dtype=np.int64)
            order = _aligned_indices(row_ids, cf_ids)
            split = np.asarray(cf["split"], dtype=np.int64)
            mask = split[order] == 2
            positions = np.where(mask)[0]
            if "has_eye" in cf.files:
                has_eye[positions] &= np.asarray(cf["has_eye"], dtype=bool)[order[positions]]
                has_mouth[positions] &= np.asarray(cf["has_mouth"], dtype=bool)[order[positions]]
                has_face[positions] &= np.asarray(cf["has_face"], dtype=bool)[order[positions]]
        labels = np.asarray([int(row[label_key]) for row in rows], dtype=np.float64)
        task_mask = np.asarray([int(row[mask_key]) == 1 for row in rows], dtype=bool)
        valid_values = values[:, validity_col[validity_feature]]
        rule_valid = np.isfinite(valid_values) & (valid_values >= 0.5)
        out[head] = rs.HeadData(
            head=head, fold=deploy_fold, row_ids=row_ids, rows=rows,
            drivers=drivers, sessions=sessions, frame_indices=frames,
            timestamps=timestamps, split=np.zeros(len(rows), dtype=np.int64),
            rule_names=rule_names, rule_values=values,
            raw_prob=arrays["raw_prob"], smooth_prob=arrays["smooth_prob"],
            score=arrays["score"], threshold=arrays["threshold"],
            has_eye=has_eye, has_mouth=has_mouth, has_face=has_face,
            view_gates=None, labels=labels, task_mask=task_mask,
            rule_valid=rule_valid, rule_validity_feature=validity_feature,
            nested_groups=outer_test_groups(),
        )
    return out


def load_deploy_distraction(
    manifest_rows: list[dict], aux: dict, deploy_fold: int
) -> rs.HeadData:
    rule = rs._load_rule_array(FEATURES_DIR / "distraction_rule.npz")
    row_ids = np.asarray(rule["row_ids"], dtype=np.int64)
    rows = [manifest_rows[int(row_id)] for row_id in row_ids]
    rule_names = tuple(rule["feature_names"])
    values = np.asarray(rule["values"], dtype=np.float64)
    if rule_names != tuple(DISTRACTION_RULE_FEATURES):
        lookup = {name: pos for pos, name in enumerate(rule_names)}
        values = values[:, [lookup[name] for name in DISTRACTION_RULE_FEATURES]]
        rule_names = tuple(DISTRACTION_RULE_FEATURES)
    live_values, _ = rs.load_live_rule_columns(deploy_fold, row_ids)
    values = np.column_stack([values, live_values])
    rule_names = rule_names + DISTRACTION_LIVE_RULE_FEATURES
    fold_files = [
        FEATURES_DIR / f"distraction_crossfit_fold{k}.npz" for k in (1, 2, 3, 4, 5)
    ]
    arrays, _ = _combine_test_scores(row_ids, "distracted", fold_files)
    gate_face, gate_eye, gate_mouth = np.full((3, len(rows)), np.nan)
    for path in fold_files:
        cf = np.load(path)
        cf_ids = np.asarray(cf["row_ids"], dtype=np.int64)
        order = _aligned_indices(row_ids, cf_ids)
        split = np.asarray(cf["split"], dtype=np.int64)
        available = np.asarray(cf["available"], dtype=bool)
        positions = np.where((split[order] == 2) & available[order])[0]
        for target, key in ((gate_face, "gate_face"), (gate_eye, "gate_eye"),
                            (gate_mouth, "gate_mouth")):
            target[positions] = np.asarray(cf[key], dtype=np.float64)[order[positions]]
    drivers = [str(row["driver"]) for row in rows]
    sessions = [str(row["session"]) for row in rows]
    frames = np.asarray([int(row["frame_index"]) for row in rows], dtype=np.int64)
    timestamps = np.asarray([float(row["timestamp"]) for row in rows], dtype=np.float64)
    labels = []
    task_mask = []
    for row in rows:
        aux_row = aux[(row["session"], int(row["frame_index"]))]
        labels.append(int(aux_row["y_observable"]))
        task_mask.append(int(aux_row["m_scorable"]) == 1)
    validity_col = {name: index for index, name in enumerate(rule_names)}
    valid_values = values[:, validity_col["pose_valid"]]
    rule_valid = np.isfinite(valid_values) & (valid_values >= 0.5)
    return rs.HeadData(
        head="distracted", fold=deploy_fold, row_ids=row_ids, rows=rows,
        drivers=drivers, sessions=sessions, frame_indices=frames,
        timestamps=timestamps, split=np.zeros(len(rows), dtype=np.int64),
        rule_names=rule_names, rule_values=values,
        raw_prob=arrays["raw_prob"], smooth_prob=arrays["smooth_prob"],
        score=arrays["smooth_prob"], threshold=arrays["threshold"],
        has_eye=np.asarray([int(row["v2_valid"]) == 1 for row in rows], dtype=bool),
        has_mouth=np.asarray([int(row["mar_available"]) == 1 for row in rows], dtype=bool),
        has_face=np.asarray([int(row["face_found"]) == 1 for row in rows], dtype=bool),
        view_gates=np.column_stack([gate_face, gate_eye, gate_mouth]),
        labels=np.asarray(labels, dtype=np.float64),
        task_mask=np.asarray(task_mask, dtype=bool),
        rule_valid=rule_valid, rule_validity_feature="pose_valid",
        nested_groups=outer_test_groups(),
    )


def fit_deploy_rule(data: rs.HeadData) -> dict:
    """Final-arm rule expert on all drivers, plus honest scores for the gate.

    The gate must see rule scores of the same quality as its out-of-fold CNN
    scores, so ``p_rule`` comes from experts that did not train on the driver.
    The saved expert is fitted on all drivers.
    """
    design = rs.CANDIDATE_ARMS[rs.FINAL_ARM]
    cols = rs.rule_feature_keep_indices(
        data.rule_names, drop_multiscale=False, head=data.head,
        feature_set=design["feature_set"], drop_groups=design["drop_groups"],
    )
    X = data.rule_values[:, cols]
    rule_l2 = float(rs.RULE_L2)

    def fit(mask: np.ndarray) -> dict:
        return rs.fit_logistic_l2(
            X[mask], data.labels[mask],
            rs.class_balanced_weights(data.labels[mask]), l2=rule_l2,
        )

    def raw_logit(core: dict, rows: np.ndarray) -> np.ndarray:
        Z = common.standardize_matrix(X[rows], core["mean"], core["scale"])
        return Z @ np.asarray(core["weights"]) + float(core["bias"])

    drivers = np.asarray(data.drivers, dtype=object)
    raw = np.full(len(data.rows), np.nan)
    for group in data.nested_groups:
        held_out = np.isin(drivers, list(group))
        if held_out.any():
            raw[held_out] = raw_logit(fit(data.task_mask & ~held_out), held_out)
    if np.isnan(raw).any():
        raise SystemExit(f"{data.head}: some drivers are in no outer test fold")
    platt_a, platt_b = rs.fit_platt_1d(
        raw[data.task_mask], data.labels[data.task_mask]
    )
    core = fit(data.task_mask)
    model = {
        "features": [data.rule_names[i] for i in cols],
        "mean": core["mean"], "scale": core["scale"],
        "weights": core["weights"], "bias": core["bias"],
        "platt_a": platt_a, "platt_b": platt_b, "l2": rule_l2,
        "feature_set": design["feature_set"],
        "drop_groups": list(design["drop_groups"]),
    }
    return {"model": model, "p_rule": common.sigmoid_np(platt_a * raw + platt_b)}


def train_deploy_gate(
    data: rs.HeadData,
    gate_features: Mapping[str, np.ndarray],
    feature_names: Sequence[str],
    *,
    p_cnn: np.ndarray,
    p_rule: np.ndarray,
    l2: float,
    steps: int,
) -> dict:
    names = [str(name) for name in feature_names]
    X = np.column_stack([np.asarray(gate_features[name], dtype=np.float64) for name in names])
    mask = data.task_mask
    mean, scale = common.fit_standardizer(X[mask])
    Z = common.standardize_matrix(X, mean, scale)
    Zt = Z[mask]
    y = data.labels[mask]
    w_sample = rs.class_balanced_weights(y)
    w_sum = max(float(w_sample.sum()), 1e-12)
    lct = common.logit_np(p_cnn[mask])
    lrt = common.logit_np(p_rule[mask])
    valid = np.asarray(data.rule_valid, dtype=bool)[mask]
    d = len(names)
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    b_final = 0.0
    m = np.zeros(d + 2, dtype=np.float64)
    v = np.zeros(d + 2, dtype=np.float64)
    for step in range(int(steps)):
        eta = Zt @ w + b
        g = common.sigmoid_np(eta)
        g_eff = np.where(valid, g, 1.0)
        dg_deta = np.where(valid, g * (1.0 - g), 0.0)
        z = g_eff * lct + (1.0 - g_eff) * lrt + b_final
        p = common.sigmoid_np(z)
        dL_dz = w_sample * (p - y) / w_sum
        grad_b_final = float(np.sum(dL_dz))
        grad_eta = dL_dz * (lct - lrt) * dg_deta
        grad_w = Zt.T @ grad_eta + l2 * w
        grad_b = float(np.sum(grad_eta))
        grad = np.concatenate([grad_w, [grad_b, grad_b_final]])
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** (step + 1))
        v_hat = v / (1.0 - beta2 ** (step + 1))
        update = rs.GATE_LR * m_hat / (np.sqrt(v_hat) + eps)
        w -= update[:d]
        b -= float(update[d])
        b_final -= float(update[d + 1])
    eta = Z[mask] @ w + b
    g = common.sigmoid_np(eta)
    g_eff = np.where(valid, g, 1.0)
    z = g_eff * lct + (1.0 - g_eff) * lrt + b_final
    final_a, final_b = rs.fit_platt_1d(z, y)
    return {
        "features": names, "mean": mean.tolist(), "scale": scale.tolist(),
        "weights": w.tolist(), "bias": float(b), "b_final": float(b_final),
        "force_cnn_on_invalid": True, "final_a": float(final_a),
        "final_b": float(final_b), "l2": float(l2), "best_step": int(steps),
        "inner_logloss": float("nan"),
    }


def _median(values: Sequence[float]) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 1.0
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


@selection_scoring(mixed=True)
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=4, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_DEPLOY)
    args = parser.parse_args()
    config = load_config(args.config)
    if not config.rgh_folds:
        raise SystemExit("frozen RGH config is required before deployment fit")
    document = json.loads(Path(args.config).read_text(encoding="utf-8"))
    manifest_rows = common.load_manifest()
    aux = common.load_aux()

    print(f"Building all-driver out-of-fold deployment data (fold {args.fold} rule features)...")
    state_heads = load_deploy_state(manifest_rows, args.fold)
    dist_data = load_deploy_distraction(manifest_rows, aux, args.fold)
    # Read selected decoder hyperparameters/l2 from the validated fold config.
    fold_docs = document["rgh"]["folds"]
    l2_by_head = {}
    steps_by_head = {}
    for head in ("drowsy", "yawning", "distracted"):
        l2_values = []
        step_values = []
        for fold_doc in fold_docs.values():
            bundle = fold_doc.get("heads", {}).get(head)
            if bundle is None:
                bundle = fold_doc["arms"]["rgh_logistic"][head]
            gate = bundle["gate"]
            l2_values.append(float(gate.get("l2", 1.0)))
            step_values.append(float(gate.get("best_step", 200)))
        l2_by_head[head] = _median(l2_values)
        steps_by_head[head] = int(max(50, round(_median(step_values))))

    deploy_heads = {}
    deploy_arms = {}
    # State heads.
    drowsy_data = state_heads["drowsy"]
    yawn_data = state_heads["yawning"]
    drowsy_outputs = {}
    yawn_outputs = {}
    for head, data, store in (
        ("drowsy", drowsy_data, drowsy_outputs),
        ("yawning", yawn_data, yawn_outputs),
    ):
        cnn_base = rs.build_cnn_base_features(data)
        cnn_cal = rs.fit_cnn_calibration(data)
        p_cnn = common.apply_cnn_calibration_numpy(cnn_cal, data.score)
        rule = fit_deploy_rule(data)
        gate_feats = rs.build_gate_features(
            data, cnn_base, p_cnn=p_cnn, p_rule=rule["p_rule"],
            rule_valid=data.rule_valid,
        )
        feature_names = gate_feature_names_for(head)
        gate_model = train_deploy_gate(
            data, gate_feats, feature_names,
            p_cnn=p_cnn, p_rule=rule["p_rule"],
            l2=l2_by_head[head], steps=steps_by_head[head],
        )
        _, _, p_final = common.gate_arrays_from_model(
            gate_model, gate_feats, p_cnn=p_cnn, p_rule=rule["p_rule"],
            rule_valid=data.rule_valid,
        )
        store["p_final"] = p_final
        deploy_arms[head] = {
            "rule_expert": rule["model"], "cnn_calibration": cnn_cal,
            "gate": gate_model,
            "rule_validity_feature": data.rule_validity_feature,
        }
        deploy_heads[head] = dict(deploy_arms[head])
        deploy_heads[head]["decoder"] = None

    # Distraction head.
    dist_cnn_base = rs.build_cnn_base_features(dist_data)
    dist_cal = rs.fit_cnn_calibration(dist_data)
    dist_p_cnn = common.apply_cnn_calibration_numpy(dist_cal, dist_data.score)
    dist_rule = fit_deploy_rule(dist_data)
    dist_gate_feats = rs.build_gate_features(
        dist_data, dist_cnn_base, p_cnn=dist_p_cnn,
        p_rule=dist_rule["p_rule"], rule_valid=dist_data.rule_valid,
    )
    dist_gate = train_deploy_gate(
        dist_data, dist_gate_feats, gate_feature_names_for("distracted"),
        p_cnn=dist_p_cnn, p_rule=dist_rule["p_rule"],
        l2=l2_by_head["distracted"], steps=steps_by_head["distracted"],
    )
    _, _, dist_p_final = common.gate_arrays_from_model(
        dist_gate, dist_gate_feats, p_cnn=dist_p_cnn,
        p_rule=dist_rule["p_rule"], rule_valid=dist_data.rule_valid,
    )
    deploy_arms["distracted"] = {
        "rule_expert": dist_rule["model"], "cnn_calibration": dist_cal,
        "gate": dist_gate,
        "rule_validity_feature": dist_data.rule_validity_feature,
    }
    deploy_heads["distracted"] = dict(deploy_arms["distracted"])
    deploy_heads["distracted"]["decoder"] = None

    # Decoder tuning on all-driver out-of-fold rows (deployment-only).
    # Yawning first, then drowsy given the yawning alarms, on all rows.
    state_tuning = rs.tune_fused_state_decoders(
        drowsy_data.rows, drowsy_data.sessions, drowsy_data.frame_indices,
        drowsy_outputs["p_final"], yawn_outputs["p_final"],
    )
    deploy_heads["drowsy"]["decoder"] = state_tuning["drowsy"].to_dict()
    deploy_heads["yawning"]["decoder"] = state_tuning["yawning"].to_dict()

    dist_tuning = rs.tune_distraction_decoder(
        dist_data.rows, dist_data.sessions, dist_data.frame_indices,
        dist_p_final, aux=aux,
    )
    deploy_heads["distracted"]["decoder"] = dist_tuning["params"].to_dict()

    deploy_document = {
        key: value for key, value in document.items() if key not in ("rgh", "rgh_deployment")
    }
    deploy_document["format"] = "rgh_hybrid_config_v1"
    deploy_document["description"] = (
        "RGH all-driver deployment fit (not a held-out estimate), with the "
        "same design as the validated final arm. Rule thresholds are those of "
        f"the live rule system for fold {args.fold}; "
        "RGH experts/gates/calibrations/decoders were fitted on cross-fitted "
        "outer-fold scores over all available drivers for live deployment with "
        f"the fold-{args.fold} unified backbone."
    )
    deploy_document["rgh"] = {
        "format": "rgh_fold_models_v1",
        "deployment": {
            "trained_on": "all-driver outer out-of-fold cross-fitted CNN scores",
            "deploy_fold": int(args.fold),
            "note": "deployment-only fit; use experiments/hybrid/config.json for the held-out evaluation",
        },
        "folds": {
            str(args.fold): {
                "heads": deploy_heads,
                "selected_arm": rs.FINAL_ARM,
                "fused_yawning_arms": [rs.FINAL_ARM],
                "live_rule_params": live_distraction_params(args.fold),
                "arms": {
                    rs.FINAL_ARM: {
                        head: {key: value for key, value in deploy_arms[head].items()}
                        for head in ("drowsy", "yawning", "distracted")
                    }
                },
                "arm_decoders": {
                    rs.FINAL_ARM: {
                        "drowsy": deploy_heads["drowsy"]["decoder"],
                        "yawning": deploy_heads["yawning"]["decoder"],
                        "distracted": deploy_heads["distracted"]["decoder"],
                    }
                },
            }
        },
    }
    args.out.write_text(json.dumps(deploy_document, indent=2) + "\n", encoding="utf-8")
    print(f"Deployment RGH config -> {args.out}")
    print(
        f"Deployment inner-style diagnostics (all-driver OOF, not held-out): "
        f"drowsy macroF1={state_tuning['inner_metrics']['macro_f1']:.3f} "
        f"distraction recall={dist_tuning['inner_metrics']['event_recall']:.3f}"
    )


def gate_feature_names_for(head: str) -> list[str]:
    from hybrid.features import gate_feature_names
    return gate_feature_names(head)


if __name__ == "__main__":
    main()
