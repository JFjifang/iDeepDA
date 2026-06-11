"""Temporal multislice data assimilation helpers for DeepDA.

This module keeps the original DeepDA proxy interfaces intact and only
changes the assimilation algorithm:

1. Forward filter:
   - by default, each slice starts from the original static prior.
   - optionally, forecast the next slice prior from the previous slice
     analysis mean plus the original prior anomalies.
   - assimilate only observations that belong to the current slice.

2. Backward delta smoother:
   - for repeated sites with data in adjacent slices, assimilate the
     observed difference between slices.
   - by default only the earlier slice is updated in the smoother pass,
     which lets data-rich later slices pull sparse earlier slices without
     overwriting the later analysis.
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


def _core_setting(yml_dict, key, default):
    return yml_dict.get("core", {}).get(key, default)


def get_temporal_settings(yml_dict):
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
        "use_backward_delta": bool(_core_setting(yml_dict, "timeslice_use_backward_delta", True)),
        "smoother_future_weight": float(
            _core_setting(yml_dict, "timeslice_smoother_future_weight", 0.0)
        ),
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
                ">>  ID Recon: {}, obser: {}. Loc: {}. Mean of Ye {:.6f}, var {:.6f}, obs {:.6f}, obs_err {:.6f}".format(
                    reconi,
                    obi,
                    yo_loc,
                    np.nanmean(ye),
                    np.nanvar(ye, ddof=1),
                    obvalue,
                    ob_err,
                )
            )

        xa = LMR_DA.enkf_update_array(x_state, obvalue, ye, ob_err, loc=covloc)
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


def _backward_delta_smoother(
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
):
    log_level = yml_dict["log_level"]
    recon_period_len = xa_output_all.shape[2]
    ob_len = obvalue_full.shape[0]
    state_dim = xa_output_all.shape[0]

    for reconi in range(recon_period_len - 2, -1, -1):
        x_prev = np.copy(xa_output_all[:, :, reconi])
        x_next = np.copy(xa_output_all[:, :, reconi + 1])
        updated_here = False

        for obi in range(ob_len):
            proxy_type = proxy_psm_type_dict_df[0][obi]
            yo_loc = yo_all[obi, :]

            ob_err_prev = _select_ob_err(ob_err0_full, ob_err_comb, proxy_err_eval, obi, reconi)
            ob_err_next = _select_ob_err(ob_err0_full, ob_err_comb, proxy_err_eval, obi, reconi + 1)

            ob_prev = _transform_obvalue(proxy_type, obvalue_full[obi, reconi], psm_baymag_ln)
            ob_next = _transform_obvalue(proxy_type, obvalue_full[obi, reconi + 1], psm_baymag_ln)

            if not (_valid_observation(ob_prev, ob_err_prev) and _valid_observation(ob_next, ob_err_next)):
                continue

            ye_prev = _calculate_ye(
                yml_dict,
                proxies,
                proxy_psm_type_dict_df,
                obi,
                x_prev,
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
            ye_next = _calculate_ye(
                yml_dict,
                proxies,
                proxy_psm_type_dict_df,
                obi,
                x_next,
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

            if np.isnan(ye_prev).all() or np.isnan(ye_next).all():
                continue

            delta_obs = ob_next - ob_prev
            ye_delta = ye_next - ye_prev
            if np.isnan(ye_delta).all():
                continue

            covloc_prev = _covloc_vector(loc_rad, yo_loc, state_dim, dum_jmax, dum_imax, cgenie_grid)
            covloc_joint = np.concatenate(
                (
                    covloc_prev,
                    settings["smoother_future_weight"] * covloc_prev,
                )
            )

            x_joint = np.concatenate((x_prev, x_next), axis=0)
            delta_err = ob_err_prev + ob_err_next + settings["delta_process_var"]

            if log_level > 1:
                print(
                    ">>  Backward delta smoother pair ({}, {}). obser: {}. delta_obs {:.6f}, mean Ye_delta {:.6f}, var {:.6f}".format(
                        reconi,
                        reconi + 1,
                        obi,
                        delta_obs,
                        np.nanmean(ye_delta),
                        np.nanvar(ye_delta, ddof=1),
                    )
                )

            x_joint = LMR_DA.enkf_update_array(x_joint, delta_obs, ye_delta, delta_err, loc=covloc_joint)

            x_prev = _apply_limits(
                x_joint[:state_dim, :],
                yml_dict,
                prior_variable_dict,
                prior_variable_dict_3d,
                dum_ijmax,
                dum_dmax,
                log_level,
            )

            if settings["smoother_future_weight"] > 0:
                x_next = _apply_limits(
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
            xa_output_all[:, :, reconi] = x_prev
            if settings["smoother_future_weight"] > 0:
                xa_output_all[:, :, reconi + 1] = x_next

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
):
    """Run temporal multislice DA while keeping the original data interfaces."""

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
            ">>  Temporal multislice DA settings: forecast_mode {}, prior_blend {:.3f}, anomaly_scale {:.3f}, backward_delta {}, future_weight {:.3f}, delta_process_var {:.6f}".format(
                settings["forecast_mode"],
                settings["prior_blend"],
                settings["anomaly_scale"],
                settings["use_backward_delta"],
                settings["smoother_future_weight"],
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
                print(
                    ">>  Forecast prior for slice {} built from slice {} analysis.".format(
                        reconi, reconi - 1
                    )
                )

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
        )

        xa_output_all[:, :, reconi] = xa_slice

        if log_level > 2:
            print(">>  ... temporal slice {} global mean is {}".format(reconi, np.nanmean(xa_slice)))

    if settings["use_backward_delta"] and recon_period_len > 1:
        xa_output_all = _backward_delta_smoother(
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
        )

    return xa_output_all, saved_kcov
