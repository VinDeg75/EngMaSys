from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from core.models import EMSConfig, ForecastData, ScheduleResult, SystemState


def _trading_active(config: EMSConfig) -> bool:
    return config.trading_enabled and config.trading_profile in {"trading", "confort"}


def _smart_charge_active(config: EMSConfig) -> bool:
    return _trading_active(config) and config.trading_profile == "confort"


def _trade_margin_threshold(config: EMSConfig) -> float:
    if _smart_charge_active(config):
        return 0.0
    profile_multiplier = 1.0
    return config.minimum_trade_profit_eur_kwh * profile_multiplier


def _comfort_target_soc(config: EMSConfig, forecast: ForecastData) -> float:
    if not forecast.timestamps:
        return config.smart_charge_target_soc
    month = datetime.fromisoformat(forecast.timestamps[0]).month
    monthly = config.monthly_soc_targets.get(str(month))
    if monthly is not None:
        return float(monthly)
    return config.smart_charge_target_soc


def _trimmed_mean(values: list[float]) -> float:
    finite = sorted(value for value in values if np.isfinite(value))
    if not finite:
        return 0.0
    trim_count = max(0, len(finite) // 10)
    trimmed = finite[trim_count:len(finite) - trim_count] if trim_count else finite
    return float(np.mean(trimmed))


def _is_feasible_solution(
    solution: np.ndarray | None,
    lower: np.ndarray,
    upper: np.ndarray,
    matrix: Any,
    constraint_lower: np.ndarray,
    constraint_upper: np.ndarray,
    integrality: np.ndarray,
) -> bool:
    if solution is None:
        return False
    values = np.asarray(solution, dtype=float)
    if values.shape != lower.shape or not np.all(np.isfinite(values)):
        return False

    tolerance = 1e-5
    bounded_below = np.isfinite(lower)
    bounded_above = np.isfinite(upper)
    if np.any(values[bounded_below] < lower[bounded_below] - tolerance):
        return False
    if np.any(values[bounded_above] > upper[bounded_above] + tolerance):
        return False

    activities = matrix @ values
    constrained_below = np.isfinite(constraint_lower)
    constrained_above = np.isfinite(constraint_upper)
    if np.any(activities[constrained_below] < constraint_lower[constrained_below] - tolerance):
        return False
    if np.any(activities[constrained_above] > constraint_upper[constrained_above] + tolerance):
        return False

    integer_values = values[integrality.astype(bool)]
    return bool(np.all(np.abs(integer_values - np.rint(integer_values)) <= tolerance))


def _terminal_autonomy_reserve(
    forecast: ForecastData,
    config: EMSConfig,
) -> tuple[float, float]:
    home_floor_kwh = config.battery_capacity_kwh * config.battery_min_soc / 100
    if len(forecast.timestamps) < 96:
        return home_floor_kwh, 0.0

    pv_threshold_kw = 0.05
    dark_runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for index, pv_kw in enumerate(forecast.pv_kw):
        if pv_kw <= pv_threshold_kw and run_start is None:
            run_start = index
        elif pv_kw > pv_threshold_kw and run_start is not None:
            dark_runs.append((run_start, index - 1))
            run_start = None
    if run_start is not None:
        dark_runs.append((run_start, len(forecast.pv_kw) - 1))

    complete_nights = [
        (start, end)
        for start, end in dark_runs
        if start > 0
        and end < len(forecast.pv_kw) - 1
        and end - start + 1 >= 16
        and forecast.pv_kw[start - 1] > pv_threshold_kw
        and forecast.pv_kw[end + 1] > pv_threshold_kw
    ]
    night_load_kwh = 0.0
    if complete_nights:
        night_start, night_end = complete_nights[-1]
        night_profile: dict[int, list[float]] = {}
        for index in range(night_start, night_end + 1):
            stamp = datetime.fromisoformat(forecast.timestamps[index])
            night_profile.setdefault(stamp.hour * 60 + stamp.minute, []).append(
                max(0.0, forecast.load_kw[index])
            )
        endpoint = datetime.fromisoformat(forecast.timestamps[-1]) + timedelta(minutes=15)
        endpoint_minute = endpoint.hour * 60 + endpoint.minute
        sunset = datetime.fromisoformat(forecast.timestamps[night_start])
        sunrise = datetime.fromisoformat(forecast.timestamps[night_end + 1])
        sunset_minute = sunset.hour * 60 + sunset.minute
        sunrise_minute = sunrise.hour * 60 + sunrise.minute
        endpoint_is_dark = (
            endpoint_minute >= sunset_minute or endpoint_minute < sunrise_minute
            if sunset_minute > sunrise_minute
            else sunset_minute <= endpoint_minute < sunrise_minute
        )
        if endpoint_is_dark:
            minutes_remaining = (sunrise_minute - endpoint_minute) % (24 * 60)
            quarters_remaining = minutes_remaining // 15
            average_night_load_kw = sum(
                max(0.0, forecast.load_kw[index])
                for index in range(night_start, night_end + 1)
            ) / (night_end - night_start + 1)
            for offset in range(quarters_remaining):
                stamp = endpoint + timedelta(minutes=15 * offset)
                quarter_load = night_profile.get(stamp.hour * 60 + stamp.minute)
                night_load_kwh += (
                    (sum(quarter_load) / len(quarter_load))
                    if quarter_load else average_night_load_kw
                ) * 0.25
    else:
        endpoint = datetime.fromisoformat(forecast.timestamps[-1]) + timedelta(minutes=15)
        endpoint_hour = endpoint.hour + endpoint.minute / 60
        if endpoint_hour >= 20:
            hours_remaining = 24 - endpoint_hour + 8
        elif endpoint_hour < 8:
            hours_remaining = 8 - endpoint_hour
        else:
            hours_remaining = 0.0
        night_loads = [
            max(0.0, load)
            for stamp, load in zip(forecast.timestamps, forecast.load_kw)
            if (parsed := datetime.fromisoformat(stamp)).hour >= 20 or parsed.hour < 8
        ]
        if hours_remaining and night_loads:
            night_load_kwh = (
                sum(night_loads) / len(night_loads) * hours_remaining
            )

    trade_floor_kwh = (
        config.battery_capacity_kwh
        * max(config.battery_min_soc, config.battery_reserve_soc)
        / 100
        if _trading_active(config) else home_floor_kwh
    )
    target_kwh = max(
        trade_floor_kwh,
        home_floor_kwh + night_load_kwh / config.discharge_efficiency,
    )
    maximum_kwh = config.battery_capacity_kwh * config.battery_max_soc / 100
    return min(target_kwh, maximum_kwh), night_load_kwh


def optimize_schedule(
    forecast: ForecastData,
    state: SystemState,
    config: EMSConfig,
    current_monthly_peak_kw: float = 0.0,
) -> ScheduleResult:
    n = len(forecast.timestamps)
    if n == 0 or any(len(values) != n for values in (
        forecast.load_kw, forecast.pv_kw, forecast.import_price_eur_kwh,
        forecast.export_price_eur_kwh,
    )):
        raise ValueError("Forecast series must be non-empty and have equal lengths")
    dt = 0.25
    imp, exp, charge, discharge, soc = (slice(index * n, (index + 1) * n) for index in range(5))
    grid_charge = slice(5 * n, 6 * n)
    battery_export = slice(6 * n, 7 * n)
    grid_charge_active = slice(7 * n, 8 * n)
    battery_export_active = slice(8 * n, 9 * n)
    pv_curtail = slice(9 * n, 10 * n)
    peak = 10 * n
    variable_count = peak + 1
    constraint_count = 14 * n
    trade_margin_threshold = _trade_margin_threshold(config)
    objective = np.zeros(variable_count)
    purchase_surcharges = (
        config.fluvius_kwh_tariff_eur_kwh
        + config.electricity_network_tariff_eur_kwh
        + config.excise_electricity_eur_kwh
    )
    objective[imp] = (
        np.asarray(forecast.import_price_eur_kwh) + purchase_surcharges
    ) * dt
    objective[exp] = -np.asarray(forecast.export_price_eur_kwh) * dt
    objective[charge] = config.degradation_cost_eur_kwh * dt
    objective[discharge] = config.degradation_cost_eur_kwh * dt
    objective[grid_charge] = trade_margin_threshold * dt
    objective[battery_export] = 1e-6 * dt
    objective[pv_curtail] = 1e-6 * dt
    objective[peak] = config.fluvius_capacity_tariff_eur_kw_month

    lower = np.zeros(variable_count)
    upper = np.full(variable_count, np.inf)
    peak_ceiling = max(config.capacity_peak_kw, current_monthly_peak_kw)
    upper[imp] = upper[exp] = config.grid_limit_kw
    upper[charge] = upper[discharge] = config.battery_max_power_kw
    upper[grid_charge] = upper[battery_export] = config.battery_max_power_kw
    upper[pv_curtail] = 0.0
    upper[grid_charge_active] = upper[battery_export_active] = 1.0
    integrality = np.zeros(variable_count, dtype=np.uint8)
    integrality[grid_charge_active] = integrality[battery_export_active] = 1
    minimum_soc = config.battery_min_soc
    if state.soc_percent < minimum_soc:
        minimum_soc = state.soc_percent
    minimum_trade_soc = (
        max(config.battery_min_soc, config.battery_reserve_soc)
        if _trading_active(config) else minimum_soc
    )
    if not _trading_active(config):
        upper[grid_charge] = 0.0
        upper[battery_export] = 0.0
        upper[grid_charge_active] = 0.0
        upper[battery_export_active] = 0.0
    terminal_autonomy_energy, terminal_night_load = _terminal_autonomy_reserve(
        forecast,
        config,
    )
    lower[soc] = config.battery_capacity_kwh * minimum_soc / 100
    lower[soc.stop - 1] = max(lower[soc.stop - 1], terminal_autonomy_energy)
    upper[soc] = config.battery_capacity_kwh * config.battery_max_soc / 100
    lower[peak] = peak_ceiling
    upper[peak] = config.grid_limit_kw

    round_trip_efficiency = config.charge_efficiency * config.discharge_efficiency
    import_cost = np.asarray(forecast.import_price_eur_kwh) + purchase_surcharges
    export_price = np.asarray(forecast.export_price_eur_kwh)
    degradation_per_grid_kwh = config.degradation_cost_eur_kwh * (1 + round_trip_efficiency)
    smart_charge_target_soc = (
        _comfort_target_soc(config, forecast)
        if config.trading_profile == "confort"
        else config.smart_charge_target_soc
    )
    smart_charge_target_soc = min(smart_charge_target_soc, config.battery_max_soc)
    smart_eligible: list[bool] = [False] * n
    if _smart_charge_active(config):
        reference_import = _trimmed_mean([float(value) for value in import_cost])
        initial_energy = config.battery_capacity_kwh * state.soc_percent / 100
        target_energy = config.battery_capacity_kwh * smart_charge_target_soc / 100
        estimated_energy = initial_energy
        for t in range(n):
            estimated_pv_surplus = max(
                0.0,
                float(forecast.pv_kw[t] - forecast.load_kw[t]),
            )
            estimated_energy = min(
                config.battery_capacity_kwh * config.battery_max_soc / 100,
                estimated_energy + estimated_pv_surplus * dt * config.charge_efficiency,
            )
            net_purchase_price = (
                float(import_cost[t])
                + config.degradation_cost_eur_kwh
            ) / config.charge_efficiency
            negative_price = net_purchase_price < 0
            if config.smart_charge_price_mode == "fixed":
                cheap_price = net_purchase_price <= config.smart_charge_fixed_price_eur_kwh
            else:
                cheap_price = net_purchase_price <= reference_import * (1 - config.smart_charge_discount_pct / 100)
            future_pv_surplus = sum(
                max(0.0, float(forecast.pv_kw[index] - forecast.load_kw[index]))
                for index in range(t + 1, n)
            ) * dt * config.charge_efficiency
            sufficient_pv = estimated_energy + future_pv_surplus >= target_energy
            smart_eligible[t] = (negative_price or cheap_price) and not sufficient_pv
            if negative_price:
                smart_eligible[t] = estimated_energy < target_energy

    if _smart_charge_active(config):
        target_reward_eur_per_kwh = 0.08
        objective[soc.stop - 1] -= target_reward_eur_per_kwh

    best_future_profit: list[float | None] = []
    export_profit: list[float | None] = []
    export_eligible: list[bool] = []
    for t in range(n):
        future_values = [
            max(float(import_cost[s]), float(export_price[s]))
            for s in range(t + 1, n)
        ]
        best_future_profit.append(
            max(
                (
                    value * round_trip_efficiency
                    - float(import_cost[t])
                    - degradation_per_grid_kwh
                    for value in future_values
                ),
                default=None,
            )
        )
        reference_buy_price = min(import_cost[:t]) if t else None
        margin = (
            float(export_price[t]) * round_trip_efficiency
            - float(reference_buy_price)
            - degradation_per_grid_kwh
            if reference_buy_price is not None else None
        )
        export_profit.append(margin)
        eligible = (
            not _smart_charge_active(config)
            and float(export_price[t]) >= 0
            and margin is not None
            and margin > trade_margin_threshold
            and _trading_active(config)
        )
        export_eligible.append(eligible)
        if _smart_charge_active(config) and not smart_eligible[t]:
            upper[grid_charge.start + t] = 0.0
            upper[grid_charge_active.start + t] = 0.0
        if not eligible:
            upper[battery_export.start + t] = 0.0
            upper[battery_export_active.start + t] = 0.0
        if export_price[t] < 0:
            upper[exp.start + t] = 0.0
            upper[pv_curtail.start + t] = max(0.0, forecast.pv_kw[t])

    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    constraint_lower = np.full(constraint_count, -np.inf)
    constraint_upper = np.full(constraint_count, np.inf)
    initial_energy = config.battery_capacity_kwh * state.soc_percent / 100
    minimum_trade_power_kw = (
        0.0 if _smart_charge_active(config)
        else config.minimum_trade_energy_kwh / dt
    )
    minimum_trade_energy = config.battery_capacity_kwh * minimum_trade_soc / 100
    for t in range(n):
        balance_row = t
        rows.extend((balance_row,) * 5)
        cols.extend((
            imp.start + t, exp.start + t, charge.start + t,
            discharge.start + t, pv_curtail.start + t,
        ))
        values.extend((1.0, -1.0, -1.0, 1.0, -1.0))
        balance = forecast.load_kw[t] - forecast.pv_kw[t]
        constraint_lower[balance_row] = constraint_upper[balance_row] = balance

        energy_row = n + t
        rows.extend((energy_row,) * (3 if t else 2))
        cols.extend((soc.start + t, charge.start + t) if t == 0 else
                    (soc.start + t, soc.start + t - 1, charge.start + t))
        values.extend((1.0, -dt * config.charge_efficiency) if t == 0 else
                      (1.0, -1.0, -dt * config.charge_efficiency))
        rows.append(energy_row)
        cols.append(discharge.start + t)
        values.append(dt / config.discharge_efficiency)
        constraint_lower[energy_row] = constraint_upper[energy_row] = initial_energy if t == 0 else 0.0

        peak_row = 2 * n + t
        rows.extend((peak_row, peak_row))
        cols.extend((imp.start + t, peak))
        values.extend((1.0, -1.0))
        constraint_upper[peak_row] = 0.0

        pv_surplus_kw = max(0.0, forecast.pv_kw[t] - forecast.load_kw[t])
        net_load_kw = max(0.0, forecast.load_kw[t] - forecast.pv_kw[t])
        remaining_peak_headroom = max(0.0, peak_ceiling - net_load_kw)
        upper[grid_charge.start + t] = min(
            upper[grid_charge.start + t],
            remaining_peak_headroom,
        )
        if remaining_peak_headroom < 0.01:
            upper[grid_charge.start + t] = 0.0
            upper[grid_charge_active.start + t] = 0.0
        grid_charge_lower_row = 3 * n + t
        rows.extend((grid_charge_lower_row,) * 2)
        cols.extend((grid_charge.start + t, charge.start + t))
        values.extend((1.0, -1.0))
        constraint_lower[grid_charge_lower_row] = -pv_surplus_kw

        grid_charge_upper_row = 4 * n + t
        rows.extend((grid_charge_upper_row,) * 2)
        cols.extend((grid_charge.start + t, charge.start + t))
        values.extend((1.0, -1.0))
        constraint_upper[grid_charge_upper_row] = 0.0

        battery_export_lower_row = 5 * n + t
        rows.extend((battery_export_lower_row,) * 2)
        cols.extend((battery_export.start + t, discharge.start + t))
        values.extend((1.0, -1.0))
        constraint_lower[battery_export_lower_row] = -net_load_kw

        battery_export_discharge_row = 6 * n + t
        rows.extend((battery_export_discharge_row,) * 2)
        cols.extend((battery_export.start + t, discharge.start + t))
        values.extend((1.0, -1.0))
        constraint_upper[battery_export_discharge_row] = 0.0

        battery_export_grid_row = 7 * n + t
        rows.extend((battery_export_grid_row,) * 2)
        cols.extend((battery_export.start + t, exp.start + t))
        values.extend((1.0, -1.0))
        constraint_upper[battery_export_grid_row] = 0.0

        grid_charge_flag_upper_row = 8 * n + t
        rows.extend((grid_charge_flag_upper_row,) * 2)
        cols.extend((grid_charge.start + t, grid_charge_active.start + t))
        values.extend((1.0, -config.battery_max_power_kw))
        constraint_upper[grid_charge_flag_upper_row] = 0.0

        grid_charge_flag_lower_row = 9 * n + t
        rows.extend((grid_charge_flag_lower_row,) * 2)
        cols.extend((grid_charge.start + t, grid_charge_active.start + t))
        values.extend((1.0, -minimum_trade_power_kw))
        constraint_lower[grid_charge_flag_lower_row] = 0.0

        battery_export_flag_upper_row = 10 * n + t
        rows.extend((battery_export_flag_upper_row,) * 2)
        cols.extend((battery_export.start + t, battery_export_active.start + t))
        values.extend((1.0, -config.battery_max_power_kw))
        constraint_upper[battery_export_flag_upper_row] = 0.0

        battery_export_flag_lower_row = 11 * n + t
        rows.extend((battery_export_flag_lower_row,) * 2)
        cols.extend((battery_export.start + t, battery_export_active.start + t))
        values.extend((1.0, -minimum_trade_power_kw))
        constraint_lower[battery_export_flag_lower_row] = 0.0

        mutually_exclusive_row = 12 * n + t
        rows.extend((mutually_exclusive_row,) * 2)
        cols.extend((grid_charge_active.start + t, battery_export_active.start + t))
        values.extend((1.0, 1.0))
        constraint_upper[mutually_exclusive_row] = 1.0

        trade_reserve_row = 13 * n + t
        rows.extend((trade_reserve_row,) * 2)
        cols.extend((soc.start + t, battery_export_active.start + t))
        values.extend((1.0, -minimum_trade_energy))
        constraint_lower[trade_reserve_row] = 0.0

    matrix = coo_matrix((values, (rows, cols)), shape=(constraint_count, variable_count)).tocsr()
    solver_started = time.perf_counter()
    result = milp(
        objective,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix, constraint_lower, constraint_upper),
        integrality=integrality,
        options={"time_limit": config.solver_time_limit_seconds, "presolve": True},
    )
    solver_elapsed_seconds = time.perf_counter() - solver_started
    feasible_solution = _is_feasible_solution(
        result.x,
        lower,
        upper,
        matrix,
        constraint_lower,
        constraint_upper,
        integrality,
    )
    timed_out_with_incumbent = (
        not result.success
        and getattr(result, "status", None) == 1
        and feasible_solution
    )
    if not feasible_solution or (not result.success and not timed_out_with_incumbent):
        raise RuntimeError(f"MILP solver failed: {result.message}")

    battery_kw = (result.x[charge] - result.x[discharge]).tolist()
    schedule = ScheduleResult(
        timestamps=forecast.timestamps,
        battery_kw=battery_kw,
        soc_percent=(result.x[soc] / config.battery_capacity_kwh * 100).tolist(),
        import_kw=result.x[imp].tolist(),
        export_kw=result.x[exp].tolist(),
        objective_eur=float(result.fun),
        solver_status=str(result.message),
        pv_curtail_kw=result.x[pv_curtail].tolist(),
    )
    solved_charge_kw = result.x[charge]
    solved_discharge_kw = result.x[discharge]
    solved_import_kw = result.x[imp]
    solved_export_kw = result.x[exp]
    solved_energy_kwh = result.x[soc]
    peak_kw = float(result.x[peak])
    import_energy_cost = float(np.dot(
        solved_import_kw,
        np.asarray(forecast.import_price_eur_kwh) * dt,
    ))
    export_revenue = float(np.dot(
        solved_export_kw,
        np.asarray(forecast.export_price_eur_kwh) * dt,
    ))
    fluvius_energy_cost = float(solved_import_kw.sum() * purchase_surcharges * dt)
    battery_wear_cost = float(
        (solved_charge_kw.sum() + solved_discharge_kw.sum())
        * config.degradation_cost_eur_kwh
        * dt
    )
    trade_profit_hurdle_cost = float(
        result.x[grid_charge].sum() * trade_margin_threshold * dt
    )
    trade_flow_tiebreak_cost = float(result.x[battery_export].sum() * 1e-6 * dt)
    capacity_cost = peak_kw * config.fluvius_capacity_tariff_eur_kw_month
    trade_opportunities = [
        {
            "grid_charge_best_future_margin_eur_kwh": best_future_profit[index],
            "battery_export_margin_eur_kwh": export_profit[index],
            "battery_export_eligible": export_eligible[index],
        }
        for index in range(n)
    ]
    schedule.optimizer_details = {
        "solver": "SciPy milp / HiGHS",
        "model_type": "Mixed-integer lineair model met binaire handelskeuzes",
        "status": str(result.message),
        "solve_time_seconds": solver_elapsed_seconds,
        "variable_count": variable_count,
        "constraint_count": constraint_count,
        "integer_variable_count": int(integrality.sum()),
        "optimality_proven": bool(result.success),
        "feasible_incumbent_used": timed_out_with_incumbent,
        "parameters": {
            "horizon_quarters": n,
            "estimated_price_quarters": sum(forecast.estimated_price),
            "unavailable_price_quarters": sum(
                not available for available in forecast.price_available
            ),
            "interval_minutes": 15,
            "solver_time_limit_seconds": config.solver_time_limit_seconds,
            "presolve": True,
            "battery_capacity_kwh": config.battery_capacity_kwh,
            "initial_soc_percent": state.soc_percent,
            "initial_energy_kwh": initial_energy,
            "configured_minimum_soc_percent": config.battery_min_soc,
            "configured_reserve_soc_percent": config.battery_reserve_soc,
            "minimum_soc_percent": minimum_soc,
            "minimum_home_soc_percent": config.battery_min_soc,
            "minimum_trade_soc_percent": minimum_trade_soc,
            "terminal_autonomy_soc_percent": (
                terminal_autonomy_energy / config.battery_capacity_kwh * 100
            ),
            "terminal_autonomy_reserve_kwh": terminal_autonomy_energy,
            "terminal_predicted_night_load_kwh": terminal_night_load,
            "maximum_soc_percent": config.battery_max_soc,
            "charge_power_limit_kw": config.battery_max_power_kw,
            "discharge_power_limit_kw": config.battery_max_power_kw,
            "charge_efficiency_percent": config.charge_efficiency * 100,
            "discharge_efficiency_percent": config.discharge_efficiency * 100,
            "grid_import_limit_kw": config.grid_limit_kw,
            "grid_export_limit_kw": config.grid_limit_kw,
            "trading_enabled": _trading_active(config),
            "current_monthly_peak_kw": current_monthly_peak_kw,
            "capacity_peak_floor_kw": config.capacity_peak_kw,
            "peak_variable_lower_bound_kw": float(lower[peak]),
            "optimized_peak_kw": peak_kw,
            "peak_ceiling_kw": peak_ceiling,
            "fluvius_energy_tariff_eur_kwh": config.fluvius_kwh_tariff_eur_kwh,
            "fluvius_capacity_tariff_eur_kw_month": config.fluvius_capacity_tariff_eur_kw_month,
            "battery_degradation_cost_eur_kwh": config.degradation_cost_eur_kwh,
            "minimum_trade_profit_eur_kwh": config.minimum_trade_profit_eur_kwh,
            "profile_trade_margin_threshold_eur_kwh": trade_margin_threshold,
            "trading_profile": config.trading_profile,
            "smart_charge_price_mode": config.smart_charge_price_mode,
            "smart_charge_discount_pct": config.smart_charge_discount_pct,
            "smart_charge_fixed_price_eur_kwh": config.smart_charge_fixed_price_eur_kwh,
            "smart_charge_target_soc_percent": smart_charge_target_soc,
            "smart_charge_eligible_quarters": sum(smart_eligible),
            "minimum_trade_energy_kwh_per_quarter": config.minimum_trade_energy_kwh,
            "round_trip_efficiency_percent": round_trip_efficiency * 100,
        },
        "objective_components_eur": {
            "grid_energy_purchase": import_energy_cost,
            "grid_energy_export_revenue": -export_revenue,
            "fluvius_variable_network_cost": fluvius_energy_cost,
            "battery_degradation": battery_wear_cost,
            "minimum_trade_profit_hurdle": trade_profit_hurdle_cost,
            "trade_flow_tiebreak": trade_flow_tiebreak_cost,
            "pv_curtailment_tiebreak": float(result.x[pv_curtail].sum() * 1e-6 * dt),
            "monthly_capacity_tariff": capacity_cost,
            "total": float(result.fun),
        },
        "trade_opportunities": trade_opportunities,
        "equations": {
            "objective": (
                "Σ kwartier(afname × (leveranciersprijs + Fluvius €/kWh) "
                "− injectie × injectieprijs + laad/ontlaadenergie × slijtage) "
                "+ netlaadvolume × winstdrempel + maandpiek × Fluvius €/kW/maand"
            ),
            "power_balance": (
                "netafname − injectie − laden + ontladen − PV-afregeling = huisverbruik − PV"
            ),
            "battery_energy": (
                "energie_t − energie_t−1 − 0,25 × η_laden × laden "
                "+ 0,25 / η_ontladen × ontladen = 0"
            ),
            "peak_limit": "netafname_t ≤ maandpiekvariabele; maandpiek ≥ max(Fluvius-vloer, gemeten piek)",
            "trade_threshold": (
                "marge- en volumefilters gelden alleen voor netarbitrage; huisontladen voor zelfverbruik "
                "wordt niet door handelsdrempels geblokkeerd"
            ),
            "minimum_trade": (
                "netladen en batterij-injectie zijn 0 of minstens de ingestelde kWh per kwartier; "
                "zelfverbruik heeft geen handelsminimum"
            ),
            "soc_floors": (
                "huisverbruik mag ontladen tot de technische minimum-SoC; batterij-injectie is alleen "
                "toegestaan wanneer de SoC na het kwartier boven de handelsreserve blijft"
            ),
            "terminal_autonomy_reserve": (
                "eind-SoC dekt het voorspelde huisverbruik tot de eerstvolgende PV-opwek, "
                "plus de technische minimum-SoC"
            ),
            "variable_bounds": (
                "import/export ≥ 0 en ≤ netlimiet; laden/ontladen ≥ 0 en ≤ batterijlimiet; "
                "opgeslagen energie ligt tussen minimum- en maximum-SoC"
            ),
            "integrality": (
                "Per kwartier binaire activatievariabelen voor netladen en batterij-injectie; "
                "deze twee handelsacties sluiten elkaar uit"
            ),
            "negative_injection_price": (
                "Bij een negatieve injectieprijs is netinjectie nul; overtollige PV wordt "
                "als afregeling gemodelleerd zodra laden en eigen verbruik tekortschieten"
            ),
        },
        "quarters": [
            {
                "timestamp": forecast.timestamps[index],
                "load_kw": float(forecast.load_kw[index]),
                "pv_kw": float(forecast.pv_kw[index]),
                "temperature_c": (
                    float(forecast.temperature_c[index])
                    if len(forecast.temperature_c) == n else None
                ),
                "ev_load_kw": (
                    float(forecast.ev_load_kw[index])
                    if len(forecast.ev_load_kw) == n else 0.0
                ),
                "heating_load_kw": (
                    float(forecast.heating_load_kw[index])
                    if len(forecast.heating_load_kw) == n else 0.0
                ),
                "price_available": (
                    forecast.price_available[index]
                    if len(forecast.price_available) == n else True
                ),
                "import_price_eur_kwh": float(forecast.import_price_eur_kwh[index]),
                "export_price_eur_kwh": float(forecast.export_price_eur_kwh[index]),
                "charge_kw": float(solved_charge_kw[index]),
                "discharge_kw": float(solved_discharge_kw[index]),
                "grid_charge_kw": float(result.x[grid_charge.start + index]),
                "battery_export_kw": float(result.x[battery_export.start + index]),
                "pv_curtail_kw": float(result.x[pv_curtail.start + index]),
                **trade_opportunities[index],
                "battery_kw": float(solved_charge_kw[index] - solved_discharge_kw[index]),
                "import_kw": float(solved_import_kw[index]),
                "export_kw": float(solved_export_kw[index]),
                "stored_energy_kwh": float(solved_energy_kwh[index]),
                "soc_percent": float(solved_energy_kwh[index] / config.battery_capacity_kwh * 100),
            }
            for index in range(n)
        ],
    }
    schedule.plan_explanations = explain_schedule(forecast, schedule, config, state.soc_percent)
    return schedule


def self_use_schedule(forecast: ForecastData, state: SystemState, config: EMSConfig) -> ScheduleResult:
    energy = config.battery_capacity_kwh * state.soc_percent / 100
    minimum = config.battery_capacity_kwh * config.battery_min_soc / 100
    maximum = config.battery_capacity_kwh * config.battery_max_soc / 100
    battery: list[float] = []
    soc_values: list[float] = []
    imports: list[float] = []
    exports: list[float] = []
    pv_curtail: list[float] = []
    for index, (load, pv) in enumerate(zip(forecast.load_kw, forecast.pv_kw)):
        net = load - pv
        if net < 0:
            power = min(-net, config.battery_max_power_kw, (maximum - energy) / (0.25 * config.charge_efficiency))
        else:
            power = -min(net, config.battery_max_power_kw, max(0.0, energy - minimum) * config.discharge_efficiency / 0.25)
        energy = min(maximum, max(minimum, energy + power * 0.25 * config.charge_efficiency)) if power >= 0 else max(minimum, energy + power * 0.25 / config.discharge_efficiency)
        battery.append(power)
        soc_values.append(energy / config.battery_capacity_kwh * 100)
        imports.append(max(0.0, net + power))
        remaining_surplus = max(0.0, -(net + power))
        negative_injection = forecast.export_price_eur_kwh[index] < 0
        curtailed = remaining_surplus if negative_injection else 0.0
        pv_curtail.append(curtailed)
        exports.append(0.0 if negative_injection else remaining_surplus)
    schedule = ScheduleResult(
        timestamps=forecast.timestamps,
        battery_kw=battery,
        soc_percent=soc_values,
        import_kw=imports,
        export_kw=exports,
        objective_eur=0.0,
        solver_status="self-use fallback",
        source="self-use",
        pv_curtail_kw=pv_curtail,
    )
    schedule.plan_explanations = explain_schedule(forecast, schedule, config, state.soc_percent)
    return schedule


def explain_schedule(
    forecast: ForecastData,
    schedule: ScheduleResult,
    config: EMSConfig,
    initial_soc_percent: float,
) -> list[dict[str, str | float]]:
    if not schedule.timestamps:
        return []

    trading_plan = _trading_active(config) and schedule.source != "self-use"
    home_minimum = config.battery_min_soc
    trade_reserve = max(home_minimum, config.battery_reserve_soc)
    trade_margin_threshold = _trade_margin_threshold(config)
    parameters = schedule.optimizer_details.get("parameters", {})
    terminal_soc = parameters.get("terminal_autonomy_soc_percent")
    terminal_night_load = parameters.get("terminal_predicted_night_load_kwh")
    autonomy_text = (
        f" De eindreserve is {terminal_soc:.1f}% SoC voor circa "
        f"{terminal_night_load:.1f} kWh voorspeld nachtverbruik."
        if isinstance(terminal_soc, (int, float))
        and isinstance(terminal_night_load, (int, float))
        else ""
    )
    actions: list[str] = []
    for index, power_kw in enumerate(schedule.battery_kw):
        net_load_kw = forecast.load_kw[index] - forecast.pv_kw[index]
        if (
            index < len(schedule.pv_curtail_kw)
            and schedule.pv_curtail_kw[index] > 0.05
        ):
            actions.append("PV-afregeling bij negatieve injectieprijs")
        elif power_kw > 0.05:
            pv_only_charge = net_load_kw < -0.05 and schedule.import_kw[index] < 0.05
            actions.append("PV-overschot opslaan" if pv_only_charge else "Laden van het net")
        elif power_kw < -0.05:
            actions.append(
                "Ontladen voor injectie"
                if schedule.export_kw[index] > 0.05
                else "Ontladen voor huisverbruik"
            )
        elif trading_plan and schedule.soc_percent[index] <= trade_reserve + 0.5:
            actions.append("Handelsreserve bewaken")
        else:
            actions.append("Batterij in rust")

    explanations: list[dict[str, str | float]] = []
    start = 0
    while start < len(actions):
        end = start + 1
        start_date = datetime.fromisoformat(schedule.timestamps[start]).date()
        while (
            end < len(actions)
            and actions[end] == actions[start]
            and datetime.fromisoformat(schedule.timestamps[end]).date() == start_date
        ):
            end += 1
        last = end - 1
        action = actions[start]
        avg_import = float(np.mean(forecast.import_price_eur_kwh[start:end]))
        avg_export = float(np.mean(forecast.export_price_eur_kwh[start:end]))
        soc_start = initial_soc_percent if start == 0 else schedule.soc_percent[start - 1]
        soc_end = schedule.soc_percent[last]
        battery_energy_kwh = sum(schedule.battery_kw[start:end]) * 0.25
        quarter_details = schedule.optimizer_details.get("quarters", [])
        house_supply_kwh = 0.0
        pv_charge_kwh = 0.0
        battery_export_kwh = 0.0
        for index in range(start, end):
            quarter = (
                quarter_details[index]
                if isinstance(quarter_details, list) and index < len(quarter_details)
                else {}
            )
            charge_kw = float(quarter.get("charge_kw", max(0.0, schedule.battery_kw[index])))
            discharge_kw = float(quarter.get("discharge_kw", max(0.0, -schedule.battery_kw[index])))
            grid_charge_kw = float(quarter.get("grid_charge_kw", 0.0))
            battery_export_kw = float(quarter.get("battery_export_kw", 0.0))
            house_supply_kwh += max(0.0, discharge_kw - battery_export_kw) * 0.25
            pv_charge_kwh += max(0.0, charge_kw - grid_charge_kw) * 0.25
            battery_export_kwh += battery_export_kw * 0.25
        opportunities = schedule.optimizer_details.get("trade_opportunities", [])
        if action == "Laden van het net":
            margins = [
                float(item["grid_charge_best_future_margin_eur_kwh"])
                for item in opportunities[start:end]
                if isinstance(item.get("grid_charge_best_future_margin_eur_kwh"), (int, float))
            ]
            margin_text = (
                f" De beste verwachte marge na rendement en slijtage is €{max(margins):.3f}/kWh."
                if margins else ""
            )
        if action == "PV-overschot opslaan":
            reason = (
                "PV-overschot wordt opgeslagen om later minder netstroom te hoeven inkopen."
                f"{autonomy_text}"
            )
        elif action == "PV-afregeling bij negatieve injectieprijs":
            reason = (
                f"De injectieprijs is negatief (gemiddeld €{avg_export:.3f}/kWh); de planning "
                "blokkeert netinjectie en rekent overtollige PV af als curtailment. "
                "Live-afregeling van de omvormer is niet geconfigureerd."
            )
        elif action == "Laden van het net":
            reason = (
                f"De prijsoptimizer plant netladen om de totale kosten over de horizon te verlagen "
                f"(gemiddelde afnameprijs €{avg_import:.3f}/kWh, inclusief ingestelde netkosten en slijtage). "
                f"Netladen moet de profielmarge van €{trade_margin_threshold:.3f}/kWh "
                f"overschrijden en bedraagt minstens {config.minimum_trade_energy_kwh:.2f} kWh per kwartier; "
                f"deze handelsdrempels gelden niet voor huisverbruik.{margin_text}{autonomy_text}"
            )
        elif action == "Ontladen voor huisverbruik":
            if trading_plan:
                reason = (
                    f"De batterij dekt voorspeld huisverbruik en vermijdt netafname "
                    f"(gemiddelde afnameprijs €{avg_import:.3f}/kWh); zelfverbruik mag ontladen tot "
                    f"de huis-ondergrens van {home_minimum:.1f}% SoC. De handelsreserve van "
                    f"{trade_reserve:.1f}% beperkt alleen injectie uit de batterij."
                )
            else:
                reason = (
                    "De zelfconsumptieplanning gebruikt de batterij om voorspeld huisverbruik te dekken; "
                    f"de technische minimum-SoC van {config.battery_min_soc:.1f}% blijft gelden."
                )
        elif action == "Ontladen voor injectie":
            margins = [
                float(item["battery_export_margin_eur_kwh"])
                for item in opportunities[start:end]
                if isinstance(item.get("battery_export_margin_eur_kwh"), (int, float))
            ]
            margin_text = (
                f" De geraamde marge na round-tripverlies en slijtage is €{min(margins):.3f}/kWh."
                if margins else ""
            )
            reason = (
                f"De optimizer kiest ontladen in uren waarin energie kan worden geïnjecteerd "
                f"(gemiddelde injectieprijs €{avg_export:.3f}/kWh), rekening houdend met slijtage "
                f"en de handelsreserve van {trade_reserve:.1f}% SoC. De marge moet groter zijn dan "
                f"€{trade_margin_threshold:.3f}/kWh; een trade is minimaal "
                f"{config.minimum_trade_energy_kwh:.2f} kWh per kwartier.{margin_text}"
            )
        elif action == "Handelsreserve bewaken":
            reason = (
                f"De SoC ligt op of onder de handelsreserve van {trade_reserve:.1f}%; "
                f"batterij-injectie wordt geblokkeerd. Huisverbruik mag de accu nog gebruiken "
                f"tot {home_minimum:.1f}% SoC."
            )
        elif trading_plan:
            reason = (
                "Geen laad- of ontlaadactie: dit levert binnen de gekozen horizon geen lagere "
                "totale kosten op na tarieven, Fluvius-kosten en batterijslijtage."
            )
        else:
            reason = "Handelsplanning staat uit; de batterij volgt de zelfconsumptieplanning."

        end_time = datetime.fromisoformat(schedule.timestamps[last]) + timedelta(minutes=15)
        explanations.append({
            "start": schedule.timestamps[start],
            "end": end_time.isoformat(),
            "action": action,
            "reason": reason,
            "soc_start_percent": float(soc_start),
            "soc_end_percent": float(soc_end),
            "battery_energy_kwh": float(battery_energy_kwh),
            "house_supply_kwh": float(house_supply_kwh),
            "pv_charge_kwh": float(pv_charge_kwh),
            "battery_export_kwh": float(battery_export_kwh),
            "average_import_price_eur_kwh": avg_import,
            "average_export_price_eur_kwh": avg_export,
        })
        start = end
    return explanations
