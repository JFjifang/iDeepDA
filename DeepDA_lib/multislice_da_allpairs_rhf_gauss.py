"""Temporal multislice DA with CaCO3 RHF and d13C Gaussian anamorphosis.

This module keeps the same public entry point as ``multislice_da_allpairs``:

    run_temporal_multislice_da(...)

Two observation-dependent updates are added:

1. ``cgenie_caco3`` observations use a rank-histogram-filter style scalar
   update in observation space, followed by ensemble regression back to the
   full state.
2. d13C-related observations use empirical Gaussian anamorphosis. The
   predicted observation is mapped to Gaussian quantiles before EnKF; d13C
   state rows are updated in the transformed space and mapped back afterward.

Both options can be disabled in the YAML ``core`` section:

    timeslice_use_rhf_caco3: false
    timeslice_use_gaussian_d13c: false
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from DeepDA_lib import LMR_DA
from DeepDA_lib import multislice_da_allpairs as base


CACO3_RHF_PROXY_TYPES = {"cgenie_caco3"}
D13C_GAUSS_PROXY_TYPES = {
    "cgenie_caco3_13c",
    "cgenie_sur_DIC_13c",
    "cgenie_ben_Cib_13c",
}


def _core_bool(yml_dict, key, default):
    return bool(yml_dict.get("core", {}).get(key, default))


def _finite_ensemble(values):
    values = np.asarray(values, dtype=float)
    return np.isfinite(values)


def _empirical_z(values):
    values = np.asarray(values, dtype=float)
    z = np.full(values.shape, np.nan)
    mask = _finite_ensemble(values)
    n = int(mask.sum())
    if n < 3:
        return z
    ranks = stats.rankdata(values[mask], method="average")
    probs = (ranks - 0.5) / n
    z[mask] = stats.norm.ppf(np.clip(probs, 1.0e-6, 1.0 - 1.0e-6))
    return z


def _empirical_value_to_z(value, prior_values):
    if not np.isfinite(value):
        return np.nan
    prior_values = np.asarray(prior_values, dtype=float)
    prior_values = prior_values[np.isfinite(prior_values)]
    n = prior_values.size
    if n < 3:
        return np.nan
    sorted_values = np.sort(prior_values)
    left = np.searchsorted(sorted_values, value, side="left")
    right = np.searchsorted(sorted_values, value, side="right")
    rank_mid = 0.5 * (left + right) + 0.5
    prob = rank_mid / n
    prob = np.clip(prob, 1.0 / (2.0 * n), 1.0 - 1.0 / (2.0 * n))
    return float(stats.norm.ppf(prob))


def _empirical_error_to_z(value, obs_err, prior_values):
    if not (np.isfinite(value) and np.isfinite(obs_err) and obs_err > 0):
        return np.nan
    sigma = float(np.sqrt(obs_err))
    z_hi = _empirical_value_to_z(value + sigma, prior_values)
    z_lo = _empirical_value_to_z(value - sigma, prior_values)
    if not (np.isfinite(z_hi) and np.isfinite(z_lo)):
        prior_std = np.nanstd(prior_values, ddof=1)
        if not np.isfinite(prior_std) or prior_std <= 0:
            return np.nan
        return float(obs_err / (prior_std * prior_std))
    z_sigma = max(0.5 * abs(z_hi - z_lo), 1.0e-3)
    return float(z_sigma * z_sigma)


def _inverse_empirical_z(z_values, original_values):
    z_values = np.asarray(z_values, dtype=float)
    original_values = np.asarray(original_values, dtype=float)
    out = np.copy(original_values)
    mask = np.isfinite(original_values)
    n = int(mask.sum())
    if n < 3:
        return out
    sorted_original = np.sort(original_values[mask])
    sample_probs = (np.arange(n, dtype=float) + 0.5) / n
    z_probs = stats.norm.cdf(z_values[mask])
    z_probs = np.clip(z_probs, sample_probs[0], sample_probs[-1])
    out[mask] = np.interp(z_probs, sample_probs, sorted_original)
    return out


def _d13c_state_rows(prior_variable_dict, prior_variable_dict_3d, dum_ijmax, dum_dmax):
    rows = []
    start = 0
    for name in prior_variable_dict or []:
        stop = start + dum_ijmax
        if "13c" in str(name).lower():
            rows.extend(range(start, stop))
        start = stop

    depth_size = dum_ijmax * int(dum_dmax or 1)
    for name in prior_variable_dict_3d or []:
        stop = start + depth_size
        if "13c" in str(name).lower():
            rows.extend(range(start, stop))
        start = stop

    return np.asarray(rows, dtype=int)


def _transform_state_rows_to_z(x_state, rows):
    x_z = np.copy(x_state)
    originals = {}
    for row in rows:
        original = np.asarray(x_state[row, :], dtype=float)
        z = _empirical_z(original)
        if np.isfinite(z).sum() >= 3:
            originals[int(row)] = original
            x_z[row, :] = z
    return x_z, originals


def _inverse_state_rows_from_z(x_z, originals):
    x_out = np.copy(x_z)
    for row, original in originals.items():
        x_out[row, :] = _inverse_empirical_z(x_z[row, :], original)
    return x_out


def _rhf_posterior_ye(ye, obvalue, ob_err):
    ye = np.asarray(ye, dtype=float)
    ye_post = np.copy(ye)
    mask = _finite_ensemble(ye)
    n = int(mask.sum())
    if n < 3:
        return ye_post

    y = ye[mask]
    order = np.argsort(y)
    y_sorted = y[order]

    sigma2 = max(float(ob_err), 1.0e-12)
    weights = np.exp(-0.5 * ((y_sorted - obvalue) ** 2) / sigma2)
    weights_sum = np.sum(weights)
    if not np.isfinite(weights_sum) or weights_sum <= 0:
        return ye_post
    weights = weights / weights_sum

    posterior_mid_cdf = np.cumsum(weights) - 0.5 * weights
    q = (np.arange(n, dtype=float) + 0.5) / n

    xp = np.concatenate(([0.0], posterior_mid_cdf, [1.0]))
    fp = np.concatenate(([y_sorted[0]], y_sorted, [y_sorted[-1]]))
    y_post_sorted = np.interp(q, xp, fp)

    y_post = np.empty_like(y)
    y_post[order] = y_post_sorted
    ye_post[mask] = y_post
    return ye_post


def _regression_update_from_obspace_increment(x_state, ye, ye_post, loc):
    ye = np.asarray(ye, dtype=float)
    ye_post = np.asarray(ye_post, dtype=float)
    dy = ye_post - ye
    valid = np.isfinite(ye) & np.isfinite(dy)
    if valid.sum() < 3:
        return np.copy(x_state)

    ye_valid = ye[valid]
    var_y = np.nanvar(ye_valid, ddof=1)
    if not np.isfinite(var_y) or var_y <= 0:
        return np.copy(x_state)

    kcov = base._raw_kcov(x_state[:, valid], ye_valid)
    beta = kcov / var_y
    beta = np.where(np.isfinite(beta), beta, 0.0)
    if loc is not None:
        beta = beta * np.asarray(loc, dtype=float)

    x_new = np.copy(x_state)
    x_new[:, valid] = x_state[:, valid] + beta[:, None] * dy[valid][None, :]
    return x_new


def _rhf_update(x_state, obvalue, ye, ob_err, loc):
    ye_post = _rhf_posterior_ye(ye, obvalue, ob_err)
    return _regression_update_from_obspace_increment(x_state, ye, ye_post, loc)


def _gaussianized_enkf_update(x_state, obvalue, ye, ob_err, loc, transform_rows):
    z_ye = _empirical_z(ye)
    z_ob = _empirical_value_to_z(obvalue, ye)
    z_err = _empirical_error_to_z(obvalue, ob_err, ye)
    if np.isnan(z_ye).all() or not (np.isfinite(z_ob) and np.isfinite(z_err) and z_err > 0):
        return LMR_DA.enkf_update_array(x_state, obvalue, ye, ob_err, loc=loc)

    x_update = np.copy(x_state)
    originals = {}
    if transform_rows.size:
        x_update, originals = _transform_state_rows_to_z(x_state, transform_rows)

    x_update = LMR_DA.enkf_update_array(x_update, z_ob, z_ye, z_err, loc=loc)
    if originals:
        x_update = _inverse_state_rows_from_z(x_update, originals)
    return x_update


def _select_update(
    x_state,
    proxy_type,
    obvalue,
    ye,
    ob_err,
    covloc,
    yml_dict,
    d13c_rows,
):
    use_rhf = _core_bool(yml_dict, "timeslice_use_rhf_caco3", True)
    use_gauss = _core_bool(yml_dict, "timeslice_use_gaussian_d13c", True)

    if use_rhf and proxy_type in CACO3_RHF_PROXY_TYPES:
        return _rhf_update(x_state, obvalue, ye, ob_err, covloc)

    if use_gauss and proxy_type in D13C_GAUSS_PROXY_TYPES:
        return _gaussianized_enkf_update(x_state, obvalue, ye, ob_err, covloc, d13c_rows)

    return LMR_DA.enkf_update_array(x_state, obvalue, ye, ob_err, loc=covloc)


def _select_update_cross_rscale(
    x_state,
    proxy_type,
    obvalue,
    ye,
    ob_err,
    covloc,
    yml_dict,
    d13c_rows,
    row_scales=None,
    row_ob_errs=None,
):
    if row_ob_errs is None and (row_scales is None or base._all_unity(row_scales)):
        return _select_update(x_state, proxy_type, obvalue, ye, ob_err, covloc, yml_dict, d13c_rows)

    x_state = np.asarray(x_state, dtype=float)
    covloc = np.asarray(covloc, dtype=float)
    d13c_set = set(np.asarray(d13c_rows, dtype=int).tolist())
    xa = np.copy(x_state)
    if row_ob_errs is None:
        row_ob_errs = ob_err * np.asarray(row_scales, dtype=float)
    else:
        row_ob_errs = np.asarray(row_ob_errs, dtype=float)

    if (
        row_ob_errs.shape[0] == x_state.shape[0]
        and np.all(np.isfinite(row_ob_errs))
        and np.allclose(row_ob_errs, ob_err)
    ):
        return _select_update(x_state, proxy_type, obvalue, ye, ob_err, covloc, yml_dict, d13c_rows)

    for rows, row_ob_err in base._row_scale_groups(row_ob_errs):
        rel_d13c_rows = np.array([idx for idx, row in enumerate(rows) if int(row) in d13c_set], dtype=int)
        xa[rows, :] = _select_update(
            x_state[rows, :],
            proxy_type,
            obvalue,
            ye,
            row_ob_err,
            covloc[rows],
            yml_dict,
            rel_d13c_rows,
        )
    return xa


def _row_ob_err_vector(ob_err0, ob_err_comb_i, proxy_err_eval, row_scales):
    """Return per-state-row observation variance after cross-Rscale.

    ``ob_err0`` already contains the ordinary proxy-specific Rscale from the
    notebook. When the selected observation error also includes proxy data/time
    variance, only the PSM/Rscale component should receive the cross-variable
    multiplier; the data/time variance must stay unchanged.
    """
    if row_scales is None:
        return None

    row_scales = np.asarray(row_scales, dtype=float)
    ob_err0 = float(ob_err0)
    if not np.isfinite(ob_err0) or ob_err0 < 0:
        ob_err0 = 0.0
    if proxy_err_eval in ["proxy_err_psm_mp"]:
        data_err = float(ob_err_comb_i) - ob_err0
        if not np.isfinite(data_err) or data_err < 0:
            data_err = 0.0
        return data_err + ob_err0 * row_scales
    return ob_err0 * row_scales


def _row_delta_err_vector(
    ob_err0_i,
    ob_err0_j,
    ob_err_comb_i,
    ob_err_comb_j,
    proxy_err_eval,
    process_var,
    row_scales,
):
    """Return per-row variance for pair-delta observations."""
    if row_scales is None:
        return None

    row_scales = np.asarray(row_scales, dtype=float)
    psm_i = float(ob_err0_i)
    psm_j = float(ob_err0_j)
    if not np.isfinite(psm_i) or psm_i < 0:
        psm_i = 0.0
    if not np.isfinite(psm_j) or psm_j < 0:
        psm_j = 0.0
    psm_err = psm_i + psm_j
    base_err = float(process_var)
    if proxy_err_eval in ["proxy_err_psm_mp"]:
        data_i = float(ob_err_comb_i) - psm_i
        data_j = float(ob_err_comb_j) - psm_j
        if not np.isfinite(data_i) or data_i < 0:
            data_i = 0.0
        if not np.isfinite(data_j) or data_j < 0:
            data_j = 0.0
        base_err += data_i + data_j
    return base_err + psm_err * row_scales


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
    d13c_rows = _d13c_state_rows(prior_variable_dict, prior_variable_dict_3d, dum_ijmax, dum_dmax)

    for obi in range(ob_len):
        proxy_type = proxy_psm_type_dict_df[0][obi]
        yo_loc = yo_all[obi, :]
        ob_err0 = ob_err0_full[obi, reconi]
        ob_err_comb_i = ob_err_comb[obi, reconi]
        ob_err = base._select_ob_err(ob_err0_full, ob_err_comb, proxy_err_eval, obi, reconi)
        obvalue = base._transform_obvalue(proxy_type, obvalue_full[obi, reconi], psm_baymag_ln)

        if not base._valid_observation(obvalue, ob_err):
            if log_level > 2:
                print(f">>  ID Recon: {reconi}, obser: {obi}. Skip invalid obs.")
            continue

        ye = base._calculate_ye(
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

        covloc = base._covloc_vector(loc_rad, yo_loc, x_state.shape[0], dum_jmax, dum_imax, cgenie_grid)

        if log_level > 1:
            update_kind = "RHF" if proxy_type in CACO3_RHF_PROXY_TYPES else "GAUSS" if proxy_type in D13C_GAUSS_PROXY_TYPES else "EnKF"
            print(
                ">>  Forward slice {}, obser {}. {} update. Mean Ye {:.6f}, var {:.6f}, obs {:.6f}, obs_err {:.6f}".format(
                    reconi,
                    obi,
                    update_kind,
                    np.nanmean(ye),
                    np.nanvar(ye, ddof=1),
                    obvalue,
                    ob_err,
                )
            )

        row_scales = base.cross_rscale_row_vector(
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
        row_ob_errs = _row_ob_err_vector(ob_err0, ob_err_comb_i, proxy_err_eval, row_scales)
        xa = _select_update_cross_rscale(
            x_state,
            proxy_type,
            obvalue,
            ye,
            ob_err,
            covloc,
            yml_dict,
            d13c_rows,
            row_scales,
            row_ob_errs,
        )
        xa = base._apply_limits(
            xa,
            yml_dict,
            prior_variable_dict,
            prior_variable_dict_3d,
            dum_ijmax,
            dum_dmax,
            log_level,
        )

        if saved_kcov is None:
            saved_kcov = base._raw_kcov(x_state, ye)

        x_state = np.copy(xa)

    return x_state, saved_kcov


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
    d13c_rows = _d13c_state_rows(prior_variable_dict, prior_variable_dict_3d, dum_ijmax, dum_dmax)
    joint_d13c_rows = np.concatenate((d13c_rows, d13c_rows + state_dim)) if d13c_rows.size else d13c_rows

    if recon_period_len < 2:
        return xa_output_all

    pair_past_weight = settings["pair_past_weight"]
    pair_future_weight = settings["pair_future_weight"]

    for iteration in range(settings["pair_iterations"]):
        if log_level > 1:
            print(">>  Pair-delta refinement iteration {} / {}".format(iteration + 1, settings["pair_iterations"]))

        for reconi, reconj, lag in base._pair_schedule(recon_period_len, settings):
            x_i = np.copy(xa_output_all[:, :, reconi])
            x_j = np.copy(xa_output_all[:, :, reconj])
            updated_here = False
            lag_weight = settings["pair_lag_decay"] ** max(lag - 1, 0)

            for obi in range(ob_len):
                proxy_type = proxy_psm_type_dict_df[0][obi]
                yo_loc = yo_all[obi, :]

                ob_err0_i = ob_err0_full[obi, reconi]
                ob_err0_j = ob_err0_full[obi, reconj]
                ob_err_comb_i = ob_err_comb[obi, reconi]
                ob_err_comb_j = ob_err_comb[obi, reconj]
                ob_err_i = base._select_ob_err(ob_err0_full, ob_err_comb, proxy_err_eval, obi, reconi)
                ob_err_j = base._select_ob_err(ob_err0_full, ob_err_comb, proxy_err_eval, obi, reconj)
                ob_i = base._transform_obvalue(proxy_type, obvalue_full[obi, reconi], psm_baymag_ln)
                ob_j = base._transform_obvalue(proxy_type, obvalue_full[obi, reconj], psm_baymag_ln)

                if not (base._valid_observation(ob_i, ob_err_i) and base._valid_observation(ob_j, ob_err_j)):
                    continue

                ye_i = base._calculate_ye(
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
                ye_j = base._calculate_ye(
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

                covloc = base._covloc_vector(loc_rad, yo_loc, state_dim, dum_jmax, dum_imax, cgenie_grid)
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

                row_scales = base.cross_rscale_row_vector(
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
                row_delta_errs = _row_delta_err_vector(
                    ob_err0_i,
                    ob_err0_j,
                    ob_err_comb_i,
                    ob_err_comb_j,
                    proxy_err_eval,
                    lag * settings["delta_process_var"],
                    row_scales_joint,
                )
                x_joint = _select_update_cross_rscale(
                    x_joint,
                    proxy_type,
                    delta_obs,
                    ye_delta,
                    delta_err,
                    covloc_joint,
                    yml_dict,
                    joint_d13c_rows,
                    row_scales_joint,
                    row_delta_errs,
                )

                x_i = base._apply_limits(
                    x_joint[:state_dim, :],
                    yml_dict,
                    prior_variable_dict,
                    prior_variable_dict_3d,
                    dum_ijmax,
                    dum_dmax,
                    log_level,
                )
                x_j = base._apply_limits(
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
    """Run temporal multislice DA with CaCO3 RHF and d13C Gaussianization."""

    log_level = yml_dict["log_level"]
    settings = base.get_temporal_settings(yml_dict)

    prior_variable_dict = prior_variable_dict or []
    prior_variable_dict_3d = prior_variable_dict_3d or []

    Xb0 = np.asarray(Xb0)
    recon_period_len = obvalue_full.shape[1]
    xa_output_all = np.full((Xb0.shape[0], Xb0.shape[1], recon_period_len), np.nan)
    saved_kcov = None

    if log_level > 1:
        print(
            ">>  RHF/Gauss all-pairs multislice DA settings: rhf_caco3 {}, gaussian_d13c {}, forecast_mode {}, prior_blend {:.3f}, anomaly_scale {:.3f}, adjacent_delta {}, all_pairs_delta {}, pair_iterations {}, pair_weights ({:.3f}, {:.3f}), pair_lag_decay {:.3f}, delta_process_var {:.6f}".format(
                _core_bool(yml_dict, "timeslice_use_rhf_caco3", True),
                _core_bool(yml_dict, "timeslice_use_gaussian_d13c", True),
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
            x_prior = base._forecast_from_previous(
                xa_output_all[:, :, reconi - 1],
                Xb0,
                settings["prior_blend"],
                settings["anomaly_scale"],
            )
            x_prior = base._apply_limits(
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
