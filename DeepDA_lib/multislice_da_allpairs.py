"""Temporal multislice DA with all-pairs delta refinement for DeepDA.

This module preserves the external DeepDA call signature while changing the
time-update algorithm:

1. Forward filter:
   - by default, each slice starts from the original static prior.
   - optionally, build each later-slice prior from the previous analysis mean
     plus the original prior anomaly field.
   - assimilate only observations that belong to the current slice.

2. Pair-delta refinement:
   - assimilate adjacent-slice observed differences.
   - assimilate cross-slice observed differences for all requested slice pairs.

No explicit monotonic soft constraints are added here. The temporal information
comes from optional forecast persistence and delta observations.
"""

from __future__ import annotations

import numpy as np

from DeepDA_lib import DeepDA_psm, DeepDA_tools, LMR_DA, modules_nc


SCALAR_PROXY_TYPES = {
    "bayesreg_uk37",
    "bayesreg_tex86",
    "tex86h_forward",
    "cgenie_caco3",
    "cgenie_sur_pH",
    "cgenie_caco3_13c",
    "cgenie_sur_DIC_13c",
    "cgenie_ben_Cib_13c",
    "cgenie_ben_o2",
}

D18O_PROXY_TYPES = {"bayesreg_d18o_pooled", "deepmip_d18o"}
MGCA_PROXY_TYPES = {
    "bayesreg_mgca_pooled_bcp",
    "bayesreg_mgca_pooled_red",
    "deepmip_mgca",
}
MGCA_LOG_PROXY_TYPES = {
    "bayesreg_mgca_pooled_bcp",
    "bayesreg_mgca_pooled_red",
}

PROXY_TYPE_TO_RKEY = {
    "bayesreg_d18o_pooled": "d18o",
    "deepmip_d18o": "d18o",
    "bayesreg_mgca_pooled_bcp": "mgca",
    "bayesreg_mgca_pooled_red": "mgca",
    "deepmip_mgca": "mgca",
    "bayesreg_tex86": "tex",
    "tex86h_forward": "tex",
    "bayesreg_uk37": "uk",
    "cgenie_caco3": "caco3",
    "cgenie_caco3_13c": "caco3_d13c",
    "cgenie_sur_dic_13c": "sforam_d13c",
    "cgenie_ben_cib_13c": "bforam_d13c",
    "cgenie_sur_ph": "ph",
    "cgenie_ben_o2": "ben_do",
}

STATE_ALIAS_TO_VARIABLES = {
    "d18o": ["ocn_sur_temp"],
    "mgca": ["ocn_sur_temp"],
    "tex": ["ocn_sur_temp"],
    "tex86": ["ocn_sur_temp"],
    "uk": ["ocn_sur_temp"],
    "sst": ["ocn_sur_temp"],
    "temp": ["ocn_sur_temp", "ocn_temp"],
    "sat": ["atm_temp"],
    "ph": ["misc_pH"],
    "pco2": ["atm_pCO2"],
    "caco3": ["sed_CaCO3"],
    "caco3_d13c": ["sed_CaCO3_13C_corr"],
    "caco313c": ["sed_CaCO3_13C_corr"],
    "sforam": ["ocn_sur_Foram_13C", "ocn_sur_DIC_13C"],
    "sforam_d13c": ["ocn_sur_Foram_13C", "ocn_sur_DIC_13C"],
    "bforam": ["ocn_ben_Cib_13C"],
    "bforam_d13c": ["ocn_ben_Cib_13C"],
    "ben_do": ["ocn_ben_O2", "ocn_ben_o2"],
    "sur_do": ["ocn_sur_O2", "ocn_sur_o2"],
    "o2": ["ocn_sur_O2", "ocn_ben_O2", "ocn_sur_o2", "ocn_ben_o2"],
}


def _core_setting(yml_dict, key, default):
    return yml_dict.get("core", {}).get(key, default)


def _norm_key(value):
    text = str(value).strip().lower()
    for old, new in [
        ("δ", "d"),
        ("^", ""),
        (" ", "_"),
        ("-", "_"),
        ("/", "_"),
        ("__", "_"),
    ]:
        text = text.replace(old, new)
    text = text.replace("d13c", "d13c")
    text = text.replace("13_c", "13c")
    text = text.replace("18_o", "18o")
    if text in {"18o", "d18_o"}:
        return "d18o"
    if text in {"tex86", "tex_86"}:
        return "tex"
    if text in {"caco3_13c", "caco313c"}:
        return "caco3_d13c"
    if text in {"ph", "p_h"}:
        return "ph"
    if text in {"bendo", "ben_o2", "ben_do"}:
        return "ben_do"
    return text


def _proxy_rscale_key(proxy_type):
    return PROXY_TYPE_TO_RKEY.get(_norm_key(proxy_type), _norm_key(proxy_type))


def _as_positive_scale(value, default=1.0):
    if value is None:
        return default
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            return default
        value = value[0]
    try:
        scale = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(scale) or scale <= 0:
        return default
    return scale


def _is_disabled_scale(value):
    if value is None:
        return False
    if isinstance(value, str):
        return _norm_key(value) in {"off", "none", "false", "disable", "disabled", "no_update", "skip"}
    if isinstance(value, (bool, np.bool_)):
        return not bool(value)
    try:
        return np.isfinite(float(value)) and float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _proxy_base_rscale(base_rscale_by_proxy, proxy_type):
    if not base_rscale_by_proxy:
        return 1.0
    proxy_key = _proxy_rscale_key(proxy_type)
    for key in (proxy_key, _norm_key(proxy_type), str(proxy_type)):
        if key in base_rscale_by_proxy:
            return _as_positive_scale(base_rscale_by_proxy[key], 1.0)
        norm = _norm_key(key)
        for cfg_key, cfg_value in base_rscale_by_proxy.items():
            if _norm_key(cfg_key) == norm:
                return _as_positive_scale(cfg_value, 1.0)
    return 1.0


def _target_scale_multiplier(raw_scale, base_scale, mode, default_multiplier=1.0):
    if _is_disabled_scale(raw_scale):
        return np.inf
    if raw_scale is None:
        return default_multiplier
    raw = _as_positive_scale(raw_scale, np.nan)
    if not np.isfinite(raw):
        return default_multiplier
    mode = _norm_key(mode)
    if mode in {"final", "absolute", "target", "direct"}:
        base_scale = _as_positive_scale(base_scale, 1.0)
        return raw / base_scale
    if mode in {"multiplier", "relative", "factor"}:
        return raw
    raise ValueError("Unsupported cross Rscale mode '{}'. Use 'final' or 'multiplier'.".format(mode))


def _matrix_for_proxy(cross_rscale_matrix, proxy_type):
    if not cross_rscale_matrix:
        return {}

    proxy_key = _proxy_rscale_key(proxy_type)
    norm_proxy_type = _norm_key(proxy_type)
    for key in (proxy_key, norm_proxy_type, str(proxy_type)):
        if key in cross_rscale_matrix and isinstance(cross_rscale_matrix[key], dict):
            return cross_rscale_matrix[key]
        norm = _norm_key(key)
        for cfg_key, cfg_value in cross_rscale_matrix.items():
            if _norm_key(cfg_key) == norm and isinstance(cfg_value, dict):
                return cfg_value
    return {}


def _variable_row_map(prior_variable_dict, prior_variable_dict_3d, dum_ijmax, dum_dmax, state_dim):
    row_map = {}
    start = 0

    for var in prior_variable_dict or []:
        end = min(start + int(dum_ijmax), state_dim)
        if start < end:
            row_map.setdefault(var, []).extend(range(start, end))
        start += int(dum_ijmax)

    dmax = int(dum_dmax) if dum_dmax is not None else 0
    for var in prior_variable_dict_3d or []:
        length = int(dum_ijmax) * dmax
        end = min(start + length, state_dim)
        if start < end:
            row_map.setdefault(var, []).extend(range(start, end))
        start += length

    return row_map


def _rows_for_target(target_key, row_map, state_dim):
    key = _norm_key(target_key)
    if key in {"default", "self"}:
        return np.array([], dtype=int)
    if key in {"all", "*"}:
        return np.arange(state_dim, dtype=int)

    variables = []
    if key in STATE_ALIAS_TO_VARIABLES:
        variables.extend(STATE_ALIAS_TO_VARIABLES[key])
    for var in row_map:
        if _norm_key(var) == key:
            variables.append(var)

    rows = []
    for var in variables:
        rows.extend(row_map.get(var, []))
    if not rows:
        return np.array([], dtype=int)
    return np.array(sorted(set(rows)), dtype=int)


def cross_rscale_row_vector(
    cross_rscale_matrix,
    proxy_type,
    state_dim,
    prior_variable_dict=None,
    prior_variable_dict_3d=None,
    dum_ijmax=None,
    dum_dmax=None,
    base_rscale_by_proxy=None,
    cross_rscale_mode="final",
):
    """Return per-state-row R multipliers for one proxy observation.

    Values are multiplicative factors applied on top of the proxy-specific
    observation error already stored in ``ob_err0_full`` / ``ob_err_comb``.
    Missing proxy-target entries default to 1.0.
    """
    scales = np.ones((state_dim,), dtype=float)
    proxy_cfg = _matrix_for_proxy(cross_rscale_matrix, proxy_type)
    if not proxy_cfg:
        return scales

    base_scale = _proxy_base_rscale(base_rscale_by_proxy, proxy_type)
    default_scale = 1.0
    for key in ("default", "all", "*"):
        if key in proxy_cfg:
            default_scale = _target_scale_multiplier(proxy_cfg[key], base_scale, cross_rscale_mode, 1.0)
            break
    scales[:] = default_scale

    if dum_ijmax is None:
        return scales
    row_map = _variable_row_map(
        prior_variable_dict or [],
        prior_variable_dict_3d or [],
        dum_ijmax,
        dum_dmax,
        state_dim,
    )
    for target_key, raw_scale in proxy_cfg.items():
        if _norm_key(target_key) in {"default", "all", "*"}:
            continue
        rows = _rows_for_target(target_key, row_map, state_dim)
        if rows.size:
            scales[rows] = _target_scale_multiplier(raw_scale, base_scale, cross_rscale_mode, default_scale)
    return scales


def _row_scale_groups(row_scales):
    row_scales = np.asarray(row_scales, dtype=float)
    valid_scales = row_scales[np.isfinite(row_scales) & (row_scales > 0)]
    for scale in np.unique(valid_scales):
        rows = np.where(np.isclose(row_scales, scale))[0]
        if rows.size:
            yield rows, float(scale)


def _all_unity(row_scales):
    row_scales = np.asarray(row_scales, dtype=float)
    return np.all(np.isfinite(row_scales)) and np.allclose(row_scales, 1.0)


def enkf_update_array_cross_rscale(x_state, obvalue, ye, ob_err, loc, row_scales=None):
    if row_scales is None or _all_unity(row_scales):
        return LMR_DA.enkf_update_array(x_state, obvalue, ye, ob_err, loc=loc)

    x_state = np.asarray(x_state, dtype=float)
    loc = np.asarray(loc, dtype=float) if loc is not None else np.ones((x_state.shape[0],), dtype=float)
    xa = np.copy(x_state)
    for rows, scale in _row_scale_groups(row_scales):
        xa[rows, :] = LMR_DA.enkf_update_array(
            x_state[rows, :],
            obvalue,
            ye,
            ob_err * scale,
            loc=loc[rows],
        )
    return xa


def get_temporal_settings(yml_dict):
    legacy_future_weight = _core_setting(yml_dict, "timeslice_smoother_future_weight", 1.0)
    legacy_adjacent = _core_setting(yml_dict, "timeslice_use_backward_delta", True)
    pair_max_lag = _core_setting(yml_dict, "timeslice_pair_max_lag", None)
    if pair_max_lag is not None:
        pair_max_lag = int(pair_max_lag)

    forecast_mode = str(_core_setting(yml_dict, "timeslice_forecast_mode", "static")).lower()
    forecast_aliases = {
        "none": "static",
        "off": "static",
        "false": "static",
        "static_prior": "static",
        "persistence": "damped_persistence",
        "damped": "damped_persistence",
    }
    forecast_mode = forecast_aliases.get(forecast_mode, forecast_mode)
    if forecast_mode not in {"static", "damped_persistence"}:
        raise ValueError(
            "Unsupported timeslice_forecast_mode '{}'. Use 'static' or "
            "'damped_persistence'.".format(forecast_mode)
        )

    return {
        "forecast_mode": forecast_mode,
        "prior_blend": float(_core_setting(yml_dict, "timeslice_prior_blend", 0.15)),
        "anomaly_scale": float(_core_setting(yml_dict, "timeslice_anomaly_scale", 0.75)),
        "delta_process_var": float(_core_setting(yml_dict, "timeslice_delta_process_var", 0.0)),
        "use_adjacent_delta": bool(_core_setting(yml_dict, "timeslice_use_adjacent_delta", legacy_adjacent)),
        "use_all_pairs_delta": bool(_core_setting(yml_dict, "timeslice_use_all_pairs_delta", True)),
        "pair_iterations": int(_core_setting(yml_dict, "timeslice_pair_iterations", 1)),
        "pair_past_weight": float(_core_setting(yml_dict, "timeslice_pair_past_weight", 1.0)),
        "pair_future_weight": float(_core_setting(yml_dict, "timeslice_pair_future_weight", legacy_future_weight)),
        "pair_lag_decay": float(_core_setting(yml_dict, "timeslice_pair_lag_decay", 1.0)),
        "pair_max_lag": pair_max_lag,
    }


def _use_localization(loc_rad):
    if loc_rad is None:
        return False
    try:
        return bool(np.isfinite(loc_rad))
    except TypeError:
        return bool(loc_rad)


def _select_ob_err(ob_err0_full, ob_err_comb, proxy_err_eval, obi, reconi):
    if proxy_err_eval in ["proxy_err_psm_mp"]:
        return ob_err_comb[obi, reconi]
    return ob_err0_full[obi, reconi]


def _transform_obvalue(proxy_type, obvalue, psm_baymag_ln):
    if not np.isfinite(obvalue):
        return np.nan

    if proxy_type in MGCA_LOG_PROXY_TYPES and psm_baymag_ln in ["yes"]:
        if obvalue <= 0:
            return np.nan
        return np.log(obvalue)

    return obvalue


def _valid_observation(obvalue, ob_err):
    return np.isfinite(obvalue) and np.isfinite(ob_err) and ob_err > 0


def _calculate_ye(
    yml_dict,
    proxies,
    proxy_psm_type_dict_df,
    obi,
    x_state,
    proxy_assim2,
    proxy_psm_type,
    dum_lon_offset,
    dum_imax,
    dum_jmax,
    xb_sal,
    xb_ph,
    xb_omega,
    geologic_age,
):
    proxy_type = proxy_psm_type_dict_df[0][obi]

    if proxy_type in SCALAR_PROXY_TYPES:
        return DeepDA_psm.cal_ye_cgenie(
            yml_dict,
            proxies,
            obi,
            x_state,
            proxy_assim2,
            proxy_psm_type,
            dum_lon_offset,
            dum_imax,
            dum_jmax,
        )

    if proxy_type in D18O_PROXY_TYPES:
        return DeepDA_psm.cal_ye_cgenie_d18O(
            yml_dict,
            proxies,
            obi,
            x_state,
            xb_sal,
            xb_ph,
            proxy_assim2,
            proxy_psm_type,
            dum_lon_offset,
            dum_imax,
            dum_jmax,
        )

    if proxy_type in MGCA_PROXY_TYPES:
        return DeepDA_psm.cal_ye_cgenie_mgca(
            yml_dict,
            proxies,
            obi,
            x_state,
            proxy_type,
            dum_lon_offset,
            dum_imax,
            dum_jmax,
            xb_sal,
            xb_ph,
            xb_omega,
            geologic_age,
        )

    return np.full((x_state.shape[1],), np.nan)


def _covloc_vector(loc_rad, yo_loc, state_dim, dum_jmax, dum_imax, cgenie_grid):
    if not _use_localization(loc_rad):
        return np.ones((state_dim,), dtype=float)

    covloc = modules_nc.covloc_eval(loc_rad, yo_loc, dum_jmax, dum_imax, cgenie_grid)
    covloc = np.asarray(covloc, dtype=float).reshape(-1)
    repeat_n = int(state_dim / covloc.shape[0])
    return np.tile(covloc, repeat_n)


def _forecast_from_previous(prev_analysis, base_prior, prior_blend, anomaly_scale):
    base_prior = np.asarray(base_prior)
    prev_analysis = np.asarray(prev_analysis)

    base_mean = np.nanmean(base_prior, axis=1)
    prev_mean = np.nanmean(prev_analysis, axis=1)
    prev_mean = np.where(np.isfinite(prev_mean), prev_mean, base_mean)

    base_anom = base_prior - base_mean[:, None]
    fcst_mean = ((1.0 - prior_blend) * prev_mean) + (prior_blend * base_mean)
    return fcst_mean[:, None] + (anomaly_scale * base_anom)


def _raw_kcov(x_state, ye):
    xbm = np.nanmean(x_state, axis=1)
    xbp = np.subtract(x_state, xbm[:, None])
    ye_centered = np.subtract(ye, np.nanmean(ye))
    dot_product, valid_counts = LMR_DA.nan_dot_2d(xbp, np.transpose(ye_centered))

    with np.errstate(invalid="ignore", divide="ignore"):
        kcov = dot_product / (valid_counts - 1)
    return kcov


def _apply_limits(x_state, yml_dict, prior_variable_dict, prior_variable_dict_3d, dum_ijmax, dum_dmax, log_level):
    return DeepDA_tools.deepda_hard_limit_new(
        x_state,
        yml_dict,
        prior_variable_dict,
        prior_variable_dict_3d,
        dum_ijmax,
        dum_dmax,
        log_level,
    )


def _forward_assimilate_slice(
    reconi,
    x_prior,
    yml_dict,
    proxies,
    proxy_psm_type_dict_df,
    obvalue_full,
    ob_err0_full,
    ob_err_comb,
    yo_all,
    proxy_assim2,
    proxy_psm_type,
    dum_lon_offset,
    dum_imax,
    dum_jmax,
    cgenie_grid,
    xb_sal,
    xb_ph,
    xb_omega,
    geologic_age,
    prior_variable_dict,
    prior_variable_dict_3d,
    dum_ijmax,
    dum_dmax,
    loc_rad,
    proxy_err_eval,
    psm_baymag_ln,
    saved_kcov,
    cross_rscale_matrix=None,
    base_rscale_by_proxy=None,
    cross_rscale_mode="final",
):
    log_level = yml_dict["log_level"]
    x_state = np.copy(x_prior)
    ob_len = obvalue_full.shape[0]

    for obi in range(ob_len):
        proxy_type = proxy_psm_type_dict_df[0][obi]
        yo_loc = yo_all[obi, :]
        ob_err = _select_ob_err(ob_err0_full, ob_err_comb, proxy_err_eval, obi, reconi)
        obvalue = _transform_obvalue(proxy_type, obvalue_full[obi, reconi], psm_baymag_ln)

        if not _valid_observation(obvalue, ob_err):
            if log_level > 2:
                print(f">>  ID Recon: {reconi}, obser: {obi}. Skip invalid obs.")
            continue

        ye = _calculate_ye(
            yml_dict,
            proxies,
            proxy_psm_type_dict_df,
            obi,
            x_state,
            proxy_assim2,
            proxy_psm_type,
            dum_lon_offset,
            dum_imax,
            dum_jmax,
            xb_sal,
            xb_ph,
            xb_omega,
            geologic_age,
        )

        if np.isnan(ye).all():
            if log_level > 1:
                print(f">> Skipping due to NaN in Ye at proxy index {obi} for {proxy_type}")
            continue

        covloc = _covloc_vector(loc_rad, yo_loc, x_state.shape[0], dum_jmax, dum_imax, cgenie_grid)

        if log_level > 1:
            print(
                ">>  Forward slice {}, obser {}. Loc {}. Mean of Ye {:.6f}, var {:.6f}, obs {:.6f}, obs_err {:.6f}".format(
                    reconi,
                    obi,
                    yo_loc,
                    np.nanmean(ye),
                    np.nanvar(ye, ddof=1),
                    obvalue,
                    ob_err,
                )
            )

        row_scales = cross_rscale_row_vector(
            cross_rscale_matrix,
            proxy_type,
            x_state.shape[0],
            prior_variable_dict,
            prior_variable_dict_3d,
            dum_ijmax,
            dum_dmax,
            base_rscale_by_proxy,
            cross_rscale_mode,
        )
        xa = enkf_update_array_cross_rscale(x_state, obvalue, ye, ob_err, covloc, row_scales)
        xa = _apply_limits(
            xa,
            yml_dict,
            prior_variable_dict,
            prior_variable_dict_3d,
            dum_ijmax,
            dum_dmax,
            log_level,
        )

        if saved_kcov is None:
            saved_kcov = _raw_kcov(x_state, ye)

        x_state = np.copy(xa)

    return x_state, saved_kcov


def _pair_schedule(recon_period_len, settings):
    max_lag = settings["pair_max_lag"]
    if max_lag is None:
        max_lag = recon_period_len - 1
    max_lag = max(1, min(int(max_lag), recon_period_len - 1))

    for lag in range(1, max_lag + 1):
        if lag == 1 and not settings["use_adjacent_delta"]:
            continue
        if lag > 1 and not settings["use_all_pairs_delta"]:
            continue
        for reconi in range(recon_period_len - lag - 1, -1, -1):
            yield reconi, reconi + lag, lag


def _pair_delta_refinement(
    xa_output_all,
    yml_dict,
    proxies,
    proxy_psm_type_dict_df,
    obvalue_full,
    ob_err0_full,
    ob_err_comb,
    yo_all,
    proxy_assim2,
    proxy_psm_type,
    dum_lon_offset,
    dum_imax,
    dum_jmax,
    cgenie_grid,
    xb_sal,
    xb_ph,
    xb_omega,
    geologic_age,
    prior_variable_dict,
    prior_variable_dict_3d,
    dum_ijmax,
    dum_dmax,
    loc_rad,
    proxy_err_eval,
    psm_baymag_ln,
    settings,
    cross_rscale_matrix=None,
    base_rscale_by_proxy=None,
    cross_rscale_mode="final",
):
    log_level = yml_dict["log_level"]
    recon_period_len = xa_output_all.shape[2]
    ob_len = obvalue_full.shape[0]
    state_dim = xa_output_all.shape[0]

    if recon_period_len < 2:
        return xa_output_all

    pair_past_weight = settings["pair_past_weight"]
    pair_future_weight = settings["pair_future_weight"]

    for iteration in range(settings["pair_iterations"]):
        if log_level > 1:
            print(">>  Pair-delta refinement iteration {} / {}".format(iteration + 1, settings["pair_iterations"]))

        for reconi, reconj, lag in _pair_schedule(recon_period_len, settings):
            x_i = np.copy(xa_output_all[:, :, reconi])
            x_j = np.copy(xa_output_all[:, :, reconj])
            updated_here = False
            lag_weight = settings["pair_lag_decay"] ** max(lag - 1, 0)

            for obi in range(ob_len):
                proxy_type = proxy_psm_type_dict_df[0][obi]
                yo_loc = yo_all[obi, :]

                ob_err_i = _select_ob_err(ob_err0_full, ob_err_comb, proxy_err_eval, obi, reconi)
                ob_err_j = _select_ob_err(ob_err0_full, ob_err_comb, proxy_err_eval, obi, reconj)
                ob_i = _transform_obvalue(proxy_type, obvalue_full[obi, reconi], psm_baymag_ln)
                ob_j = _transform_obvalue(proxy_type, obvalue_full[obi, reconj], psm_baymag_ln)

                if not (_valid_observation(ob_i, ob_err_i) and _valid_observation(ob_j, ob_err_j)):
                    continue

                ye_i = _calculate_ye(
                    yml_dict,
                    proxies,
                    proxy_psm_type_dict_df,
                    obi,
                    x_i,
                    proxy_assim2,
                    proxy_psm_type,
                    dum_lon_offset,
                    dum_imax,
                    dum_jmax,
                    xb_sal,
                    xb_ph,
                    xb_omega,
                    geologic_age,
                )
                ye_j = _calculate_ye(
                    yml_dict,
                    proxies,
                    proxy_psm_type_dict_df,
                    obi,
                    x_j,
                    proxy_assim2,
                    proxy_psm_type,
                    dum_lon_offset,
                    dum_imax,
                    dum_jmax,
                    xb_sal,
                    xb_ph,
                    xb_omega,
                    geologic_age,
                )

                if np.isnan(ye_i).all() or np.isnan(ye_j).all():
                    continue

                delta_obs = ob_j - ob_i
                ye_delta = ye_j - ye_i
                if np.isnan(ye_delta).all():
                    continue

                covloc = _covloc_vector(loc_rad, yo_loc, state_dim, dum_jmax, dum_imax, cgenie_grid)
                covloc_joint = np.concatenate(
                    (
                        pair_past_weight * lag_weight * covloc,
                        pair_future_weight * lag_weight * covloc,
                    )
                )

                x_joint = np.concatenate((x_i, x_j), axis=0)
                delta_err = ob_err_i + ob_err_j + (lag * settings["delta_process_var"])

                if log_level > 1:
                    pair_kind = "adjacent" if lag == 1 else "cross"
                    print(
                        ">>  {} pair ({}, {}). obser {}. delta_obs {:.6f}, mean Ye_delta {:.6f}, var {:.6f}".format(
                            pair_kind,
                            reconi,
                            reconj,
                            obi,
                            delta_obs,
                            np.nanmean(ye_delta),
                            np.nanvar(ye_delta, ddof=1),
                        )
                    )

                row_scales = cross_rscale_row_vector(
                    cross_rscale_matrix,
                    proxy_type,
                    state_dim,
                    prior_variable_dict,
                    prior_variable_dict_3d,
                    dum_ijmax,
                    dum_dmax,
                    base_rscale_by_proxy,
                    cross_rscale_mode,
                )
                row_scales_joint = np.concatenate((row_scales, row_scales))
                x_joint = enkf_update_array_cross_rscale(
                    x_joint,
                    delta_obs,
                    ye_delta,
                    delta_err,
                    covloc_joint,
                    row_scales_joint,
                )

                x_i = _apply_limits(
                    x_joint[:state_dim, :],
                    yml_dict,
                    prior_variable_dict,
                    prior_variable_dict_3d,
                    dum_ijmax,
                    dum_dmax,
                    log_level,
                )
                x_j = _apply_limits(
                    x_joint[state_dim:, :],
                    yml_dict,
                    prior_variable_dict,
                    prior_variable_dict_3d,
                    dum_ijmax,
                    dum_dmax,
                    log_level,
                )
                updated_here = True

            if updated_here:
                xa_output_all[:, :, reconi] = x_i
                xa_output_all[:, :, reconj] = x_j

    return xa_output_all


def run_temporal_multislice_da(
    yml_dict,
    proxies,
    proxy_psm_type_dict_df,
    Xb0,
    obvalue_full,
    ob_err0_full,
    ob_err_comb,
    yo_all,
    proxy_assim2,
    proxy_psm_type,
    dum_lon_offset,
    dum_imax,
    dum_jmax,
    cGENIEGrid,
    Xb_sal=None,
    Xb_ph=None,
    Xb_omega=None,
    geologic_age=None,
    prior_variable_dict=None,
    prior_variable_dict_3d=None,
    dum_ijmax=None,
    dum_dmax=None,
    locRad=None,
    proxy_err_eval=None,
    psm_baymag_ln="no",
    cross_rscale_matrix=None,
    base_rscale_by_proxy=None,
    cross_rscale_mode="final",
):
    """Run temporal multislice DA with all-pairs delta refinement."""

    log_level = yml_dict["log_level"]
    settings = get_temporal_settings(yml_dict)

    prior_variable_dict = prior_variable_dict or []
    prior_variable_dict_3d = prior_variable_dict_3d or []

    Xb0 = np.asarray(Xb0)
    recon_period_len = obvalue_full.shape[1]
    xa_output_all = np.full((Xb0.shape[0], Xb0.shape[1], recon_period_len), np.nan)
    saved_kcov = None

    if log_level > 1:
        print(
            ">>  All-pairs multislice DA settings: forecast_mode {}, prior_blend {:.3f}, anomaly_scale {:.3f}, adjacent_delta {}, all_pairs_delta {}, pair_iterations {}, pair_weights ({:.3f}, {:.3f}), pair_lag_decay {:.3f}, delta_process_var {:.6f}".format(
                settings["forecast_mode"],
                settings["prior_blend"],
                settings["anomaly_scale"],
                settings["use_adjacent_delta"],
                settings["use_all_pairs_delta"],
                settings["pair_iterations"],
                settings["pair_past_weight"],
                settings["pair_future_weight"],
                settings["pair_lag_decay"],
                settings["delta_process_var"],
            )
        )

    x_prior = np.copy(Xb0)
    for reconi in range(recon_period_len):
        if reconi == 0 or settings["forecast_mode"] == "static":
            x_prior = np.copy(Xb0)
            if reconi > 0 and log_level > 1:
                print(">>  Static prior for slice {} uses the original prior ensemble.".format(reconi))
        elif settings["forecast_mode"] == "damped_persistence":
            x_prior = _forecast_from_previous(
                xa_output_all[:, :, reconi - 1],
                Xb0,
                settings["prior_blend"],
                settings["anomaly_scale"],
            )
            x_prior = _apply_limits(
                x_prior,
                yml_dict,
                prior_variable_dict,
                prior_variable_dict_3d,
                dum_ijmax,
                dum_dmax,
                log_level,
            )
            if log_level > 1:
                print(">>  Forecast prior for slice {} built from slice {} analysis.".format(reconi, reconi - 1))

        xa_slice, saved_kcov = _forward_assimilate_slice(
            reconi=reconi,
            x_prior=x_prior,
            yml_dict=yml_dict,
            proxies=proxies,
            proxy_psm_type_dict_df=proxy_psm_type_dict_df,
            obvalue_full=obvalue_full,
            ob_err0_full=ob_err0_full,
            ob_err_comb=ob_err_comb,
            yo_all=yo_all,
            proxy_assim2=proxy_assim2,
            proxy_psm_type=proxy_psm_type,
            dum_lon_offset=dum_lon_offset,
            dum_imax=dum_imax,
            dum_jmax=dum_jmax,
            cgenie_grid=cGENIEGrid,
            xb_sal=Xb_sal,
            xb_ph=Xb_ph,
            xb_omega=Xb_omega,
            geologic_age=geologic_age,
            prior_variable_dict=prior_variable_dict,
            prior_variable_dict_3d=prior_variable_dict_3d,
            dum_ijmax=dum_ijmax,
            dum_dmax=dum_dmax,
            loc_rad=locRad,
            proxy_err_eval=proxy_err_eval,
            psm_baymag_ln=psm_baymag_ln,
            saved_kcov=saved_kcov,
            cross_rscale_matrix=cross_rscale_matrix,
            base_rscale_by_proxy=base_rscale_by_proxy,
            cross_rscale_mode=cross_rscale_mode,
        )
        xa_output_all[:, :, reconi] = xa_slice

        if log_level > 2:
            print(">>  ... temporal slice {} global mean is {}".format(reconi, np.nanmean(xa_slice)))

    xa_output_all = _pair_delta_refinement(
        xa_output_all=xa_output_all,
        yml_dict=yml_dict,
        proxies=proxies,
        proxy_psm_type_dict_df=proxy_psm_type_dict_df,
        obvalue_full=obvalue_full,
        ob_err0_full=ob_err0_full,
        ob_err_comb=ob_err_comb,
        yo_all=yo_all,
        proxy_assim2=proxy_assim2,
        proxy_psm_type=proxy_psm_type,
        dum_lon_offset=dum_lon_offset,
        dum_imax=dum_imax,
        dum_jmax=dum_jmax,
        cgenie_grid=cGENIEGrid,
        xb_sal=Xb_sal,
        xb_ph=Xb_ph,
        xb_omega=Xb_omega,
        geologic_age=geologic_age,
        prior_variable_dict=prior_variable_dict,
        prior_variable_dict_3d=prior_variable_dict_3d,
        dum_ijmax=dum_ijmax,
        dum_dmax=dum_dmax,
        loc_rad=locRad,
        proxy_err_eval=proxy_err_eval,
        psm_baymag_ln=psm_baymag_ln,
        settings=settings,
        cross_rscale_matrix=cross_rscale_matrix,
        base_rscale_by_proxy=base_rscale_by_proxy,
        cross_rscale_mode=cross_rscale_mode,
    )

    return xa_output_all, saved_kcov
