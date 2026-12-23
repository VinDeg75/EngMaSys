import json
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import core.optimizer as optimizer_module
from core.models import EMSConfig, ForecastData, ScheduleResult, SystemState
from core.optimizer import explain_schedule, optimize_schedule, self_use_schedule


class OptimizerTests(unittest.TestCase):
    def test_schedule_respects_soc_and_battery_power_limits(self):
        forecast = ForecastData(
            timestamps=["2026-11-26T00:00:00+01:00", "2026-11-26T00:15:00+01:00"],
            load_kw=[2, 2],
            pv_kw=[0, 0],
            import_price_eur_kwh=[0.1, 0.4],
            export_price_eur_kwh=[0.04, 0.04],
        )
        config = EMSConfig(solver_time_limit_seconds=2)
        state = SystemState("2026-11-26T00:00:00+01:00", 60, 0, 2)
        schedule = optimize_schedule(forecast, state, config)
        self.assertLessEqual(max(abs(value) for value in schedule.battery_kw), config.battery_max_power_kw)
        self.assertTrue(all(config.battery_min_soc <= value <= config.battery_max_soc for value in schedule.soc_percent))
        details = schedule.optimizer_details
        self.assertEqual(details["variable_count"], 21)
        self.assertEqual(details["constraint_count"], 28)
        self.assertEqual(len(details["quarters"]), 2)
        self.assertEqual(details["integer_variable_count"], 4)
        json.dumps(details)
        costs = details["objective_components_eur"]
        self.assertAlmostEqual(
            sum(value for key, value in costs.items() if key != "total"),
            costs["total"],
        )

    def test_all_profiles_cannot_raise_monthly_peak_above_ceiling(self):
        start = datetime(2026, 12, 24, tzinfo=timezone(timedelta(hours=1)))
        forecast = ForecastData(
            timestamps=[(start + timedelta(minutes=15 * index)).isoformat() for index in range(4)],
            load_kw=[1.0, 1.0, 1.0, 1.0],
            pv_kw=[0.0, 0.0, 0.0, 0.0],
            import_price_eur_kwh=[-0.10, -0.10, -0.10, -0.10],
            export_price_eur_kwh=[0.0, 0.0, 0.0, 0.0],
        )
        for profile in ("confort", "trading", "self_use"):
            with self.subTest(profile=profile):
                config = EMSConfig(
                    trading_profile=profile,
                    battery_capacity_kwh=60,
                    battery_max_power_kw=10,
                    battery_min_soc=15,
                    battery_reserve_soc=25,
                    fluvius_kwh_tariff_eur_kwh=0,
                    fluvius_capacity_tariff_eur_kw_month=4.5,
                    degradation_cost_eur_kwh=0,
                    solver_time_limit_seconds=2,
                )
                state = SystemState(start.isoformat(), 50, 0, 1)

                schedule = optimize_schedule(
                    forecast,
                    state,
                    config,
                    current_monthly_peak_kw=2.3,
                )

                parameters = schedule.optimizer_details["parameters"]
                maximum_import = max(
                    quarter["import_kw"]
                    for quarter in schedule.optimizer_details["quarters"]
                )
                self.assertLessEqual(maximum_import, 2.500001)
                self.assertEqual(parameters["peak_ceiling_kw"], 2.5)

    def test_fluvius_capacity_rate_is_used_as_peak_cost(self):
        forecast = ForecastData(
            timestamps=["2026-11-26T00:00:00+01:00"],
            load_kw=[1], pv_kw=[0], import_price_eur_kwh=[0.1],
            export_price_eur_kwh=[0.04],
        )
        config = EMSConfig(fluvius_capacity_tariff_eur_kw_month=6.25)
        state = SystemState("2026-11-26T00:00:00+01:00", 60, 0, 1)
        result_vector = np.zeros(11)
        result_vector[0] = 1.0
        result_vector[4] = config.battery_capacity_kwh * state.soc_percent / 100
        result_vector[10] = config.capacity_peak_kw
        with patch("core.optimizer.milp", return_value=SimpleNamespace(
            success=True, status=0, x=result_vector, fun=0.0, message="test",
        )) as solver:
            optimize_schedule(forecast, state, config)
        self.assertEqual(solver.call_args.args[0][-1], 6.25)
        purchase_surcharges = (
            config.fluvius_kwh_tariff_eur_kwh
            + config.electricity_network_tariff_eur_kwh
            + config.excise_electricity_eur_kwh
        )
        self.assertAlmostEqual(
            solver.call_args.args[0][0],
            (0.1 + purchase_surcharges) * 0.25,
        )

    def test_house_use_can_discharge_below_trade_reserve_to_house_floor(self):
        start = datetime(2026, 11, 26, tzinfo=timezone(timedelta(hours=1)))
        forecast = ForecastData(
            timestamps=[(start + timedelta(minutes=15 * index)).isoformat() for index in range(12)],
            load_kw=[2] * 12,
            pv_kw=[0] * 12,
            import_price_eur_kwh=[0.6] * 12,
            export_price_eur_kwh=[0.04] * 12,
        )
        config = EMSConfig(
            battery_capacity_kwh=10,
            battery_max_power_kw=2,
            battery_min_soc=10,
            battery_reserve_soc=40,
            solver_time_limit_seconds=2,
            fluvius_capacity_tariff_eur_kw_month=0,
        )
        state = SystemState("2026-11-26T00:00:00+01:00", 80, 0, 2)

        schedule = optimize_schedule(forecast, state, config)

        self.assertLess(min(schedule.soc_percent), config.battery_reserve_soc)
        self.assertGreaterEqual(min(schedule.soc_percent), config.battery_min_soc - 1e-6)
        self.assertLess(schedule.soc_percent[-1], 80)

    def test_plan_explanations_merge_contiguous_actions(self):
        start = datetime(2026, 11, 26, tzinfo=timezone(timedelta(hours=1)))
        timestamps = [(start + timedelta(minutes=15 * index)).isoformat() for index in range(6)]
        forecast = ForecastData(
            timestamps=timestamps,
            load_kw=[1] * 6,
            pv_kw=[0] * 6,
            import_price_eur_kwh=[0.2] * 6,
            export_price_eur_kwh=[0.05] * 6,
        )
        schedule = ScheduleResult(
            timestamps=timestamps,
            battery_kw=[0, 0, 1, 1, -1, 0],
            soc_percent=[60, 60, 61, 62, 60, 60],
            import_kw=[1] * 6,
            export_kw=[0] * 6,
            objective_eur=0,
            solver_status="test",
        )

        blocks = explain_schedule(forecast, schedule, EMSConfig(battery_reserve_soc=30), 60)

        self.assertEqual([block["action"] for block in blocks], [
            "Batterij in rust",
            "Laden van het net",
            "Ontladen voor huisverbruik",
            "Batterij in rust",
        ])
        self.assertEqual(blocks[1]["start"], timestamps[2])
        self.assertEqual(blocks[1]["end"], "2026-11-26T01:00:00+01:00")
        self.assertIn("totale kosten", blocks[1]["reason"])
        self.assertAlmostEqual(blocks[1]["pv_charge_kwh"], 0.5)
        self.assertAlmostEqual(blocks[2]["house_supply_kwh"], 0.25)

    def test_plan_explanations_split_contiguous_actions_at_midnight(self):
        timestamps = [
            "2026-11-26T23:30:00+01:00",
            "2026-11-26T23:45:00+01:00",
            "2026-11-27T00:00:00+01:00",
        ]
        forecast = ForecastData(
            timestamps=timestamps,
            load_kw=[1.0] * 3,
            pv_kw=[0.0] * 3,
            import_price_eur_kwh=[0.3] * 3,
            export_price_eur_kwh=[0.05] * 3,
        )
        schedule = ScheduleResult(
            timestamps=timestamps,
            battery_kw=[-1.0] * 3,
            soc_percent=[59.0, 58.0, 57.0],
            import_kw=[0.0] * 3,
            export_kw=[0.0] * 3,
            objective_eur=0.0,
            solver_status="test",
        )

        blocks = explain_schedule(forecast, schedule, EMSConfig(), 60.0)

        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0]["end"], timestamps[2])
        self.assertEqual(blocks[1]["start"], timestamps[2])

    def test_explanation_identifies_battery_export_instead_of_house_load(self):
        forecast = ForecastData(
            timestamps=["2026-11-26T07:00:00+01:00"],
            load_kw=[1.0],
            pv_kw=[0.0],
            import_price_eur_kwh=[0.4],
            export_price_eur_kwh=[0.35],
        )
        schedule = ScheduleResult(
            timestamps=forecast.timestamps,
            battery_kw=[-5.0],
            soc_percent=[60.0],
            import_kw=[0.0],
            export_kw=[4.0],
            objective_eur=0.0,
            solver_status="test",
            optimizer_details={"trade_opportunities": [{
                "battery_export_margin_eur_kwh": 0.08,
            }]},
        )

        blocks = explain_schedule(forecast, schedule, EMSConfig(), 80.0)

        self.assertEqual(blocks[0]["action"], "Ontladen voor injectie")
        self.assertIn("marge moet groter zijn", blocks[0]["reason"])

    def test_battery_export_requires_profit_margin_and_minimum_quarter_volume(self):
        forecast = ForecastData(
            timestamps=[
                "2026-11-26T00:00:00+01:00",
                "2026-11-26T00:15:00+01:00",
                "2026-11-26T00:30:00+01:00",
            ],
            load_kw=[0.0, 0.0, 0.0],
            pv_kw=[0.0, 0.0, 0.0],
            import_price_eur_kwh=[0.10, 0.60, 0.12],
            export_price_eur_kwh=[0.04, 0.60, 0.04],
        )
        config = EMSConfig(
            battery_capacity_kwh=10,
            battery_max_power_kw=4,
            battery_reserve_soc=10,
            minimum_trade_profit_eur_kwh=0.04,
            minimum_trade_energy_kwh=0.5,
            fluvius_kwh_tariff_eur_kwh=0,
            fluvius_capacity_tariff_eur_kw_month=0,
            degradation_cost_eur_kwh=0.02,
            solver_time_limit_seconds=2,
        )
        state = SystemState("2026-11-26T00:00:00+01:00", 80, 0, 0)

        schedule = optimize_schedule(forecast, state, config)

        quarters = schedule.optimizer_details["quarters"]
        self.assertFalse(quarters[0]["battery_export_eligible"])
        self.assertTrue(quarters[1]["battery_export_eligible"])
        self.assertGreaterEqual(quarters[1]["battery_export_kw"] * 0.25, 0.5 - 1e-6)
        self.assertGreater(
            quarters[1]["battery_export_margin_eur_kwh"],
            config.minimum_trade_profit_eur_kwh,
        )

    def test_grid_arbitrage_charge_requires_margin_and_minimum_quarter_volume(self):
        forecast = ForecastData(
            timestamps=[
                "2026-11-26T00:00:00+01:00",
                "2026-11-26T00:15:00+01:00",
            ],
            load_kw=[0.0, 4.0],
            pv_kw=[0.0, 0.0],
            import_price_eur_kwh=[0.10, 0.60],
            export_price_eur_kwh=[0.04, 0.04],
        )
        config = EMSConfig(
            battery_capacity_kwh=10,
            battery_max_power_kw=4,
            battery_min_soc=15,
            battery_reserve_soc=25,
            minimum_trade_profit_eur_kwh=0.04,
            minimum_trade_energy_kwh=0.5,
            fluvius_kwh_tariff_eur_kwh=0,
            fluvius_capacity_tariff_eur_kw_month=0,
            degradation_cost_eur_kwh=0.02,
            solver_time_limit_seconds=2,
        )
        state = SystemState("2026-11-26T00:00:00+01:00", 15, 0, 0)

        schedule = optimize_schedule(forecast, state, config)

        first_quarter = schedule.optimizer_details["quarters"][0]
        self.assertGreater(first_quarter["grid_charge_best_future_margin_eur_kwh"], 0.04)
        self.assertGreaterEqual(
            first_quarter["grid_charge_kw"] * 0.25,
            config.minimum_trade_energy_kwh - 1e-6,
        )

    def test_timeout_keeps_feasible_price_arbitrage_incumbent_with_low_pv(self):
        start = datetime(2026, 11, 26, tzinfo=timezone(timedelta(hours=1)))
        timestamps = [
            (start + timedelta(minutes=15 * index)).isoformat()
            for index in range(8)
        ]
        forecast = ForecastData(
            timestamps=timestamps,
            load_kw=[0.0] * 8,
            pv_kw=[0.0] * 8,
            import_price_eur_kwh=[0.10, 0.20, 0.20, 0.20, 0.50, 0.50, 0.50, 0.50],
            export_price_eur_kwh=[0.04, 0.04, 0.04, 0.04, 0.80, 0.80, 0.80, 0.80],
        )
        config = EMSConfig(
            battery_capacity_kwh=10,
            battery_max_power_kw=4,
            battery_min_soc=15,
            battery_reserve_soc=25,
            minimum_trade_profit_eur_kwh=0.04,
            minimum_trade_energy_kwh=0.5,
            fluvius_kwh_tariff_eur_kwh=0,
            fluvius_capacity_tariff_eur_kw_month=0,
            degradation_cost_eur_kwh=0.02,
            solver_time_limit_seconds=2,
        )
        state = SystemState(timestamps[0], 25, 0, 0)
        actual_milp = optimizer_module.milp

        def time_limited_incumbent(*args, **kwargs):
            result = actual_milp(*args, **kwargs)
            return SimpleNamespace(
                success=False,
                status=1,
                x=result.x,
                fun=result.fun,
                message="Time limit reached",
            )

        with patch("core.optimizer.milp", side_effect=time_limited_incumbent):
            schedule = optimize_schedule(forecast, state, config)

        quarters = schedule.optimizer_details["quarters"]
        self.assertTrue(any(quarter["grid_charge_kw"] > 0.01 for quarter in quarters[:4]))
        self.assertTrue(any(quarter["battery_export_kw"] > 0.01 for quarter in quarters[4:]))
        self.assertFalse(schedule.optimizer_details["optimality_proven"])
        self.assertTrue(schedule.optimizer_details["feasible_incumbent_used"])

    def test_negative_injection_price_blocks_export_and_models_pv_curtailment(self):
        forecast = ForecastData(
            timestamps=["2026-11-26T12:00:00+01:00"],
            load_kw=[0.0],
            pv_kw=[4.0],
            import_price_eur_kwh=[0.2],
            export_price_eur_kwh=[-0.02],
        )
        config = EMSConfig(
            battery_capacity_kwh=10,
            battery_max_power_kw=4,
            battery_min_soc=15,
            fluvius_capacity_tariff_eur_kw_month=0,
            solver_time_limit_seconds=2,
        )
        state = SystemState("2026-11-26T12:00:00+01:00", 100, 4, 0)

        schedule = optimize_schedule(forecast, state, config)

        self.assertEqual(schedule.export_kw, [0.0])
        self.assertAlmostEqual(schedule.pv_curtail_kw[0], 4.0)
        self.assertIn("PV-afregeling", schedule.plan_explanations[0]["action"])

    def test_self_use_also_blocks_export_at_negative_injection_price(self):
        forecast = ForecastData(
            timestamps=["2026-11-26T12:00:00+01:00"],
            load_kw=[0.0],
            pv_kw=[4.0],
            import_price_eur_kwh=[0.2],
            export_price_eur_kwh=[-0.02],
        )
        config = EMSConfig(battery_capacity_kwh=10, battery_max_power_kw=4)
        state = SystemState("2026-11-26T12:00:00+01:00", 100, 4, 0)

        schedule = self_use_schedule(forecast, state, config)

        self.assertEqual(schedule.export_kw, [0.0])
        self.assertAlmostEqual(schedule.pv_curtail_kw[0], 4.0)

    def test_confort_profile_uses_monthly_soc_target(self):
        start = datetime(2026, 12, 24, tzinfo=timezone(timedelta(hours=1)))
        forecast = ForecastData(
            timestamps=[(start + timedelta(minutes=15 * index)).isoformat() for index in range(12)],
            load_kw=[1.0] * 12,
            pv_kw=[0.0] * 12,
            import_price_eur_kwh=[-0.05] * 12,
            export_price_eur_kwh=[0.0] * 12,
        )
        config = EMSConfig(
            battery_capacity_kwh=60,
            battery_max_power_kw=10,
            battery_min_soc=15,
            battery_reserve_soc=80,
            trading_profile="confort",
            monthly_soc_targets={"12": 80.0},
            smart_charge_target_soc=80,
            fluvius_kwh_tariff_eur_kwh=0,
            fluvius_capacity_tariff_eur_kw_month=0,
            degradation_cost_eur_kwh=0,
            solver_time_limit_seconds=2,
        )
        state = SystemState(start.isoformat(), 34, 0, 1)

        schedule = optimize_schedule(forecast, state, config)

        self.assertEqual(schedule.optimizer_details["parameters"]["trading_profile"], "confort")

    def test_trading_profile_keeps_negative_export_disabled(self):
        start = datetime(2026, 12, 24, tzinfo=timezone(timedelta(hours=1)))
        forecast = ForecastData(
            timestamps=[(start + timedelta(minutes=15 * index)).isoformat() for index in range(12)],
            load_kw=[0.0] * 12,
            pv_kw=[5.0] * 12,
            import_price_eur_kwh=[0.20] * 12,
            export_price_eur_kwh=[-0.05] * 12,
        )
        config = EMSConfig(
            battery_capacity_kwh=60,
            battery_max_power_kw=10,
            battery_min_soc=15,
            battery_reserve_soc=25,
            trading_profile="trading",
            fluvius_kwh_tariff_eur_kwh=0,
            fluvius_capacity_tariff_eur_kw_month=0,
            degradation_cost_eur_kwh=0.02,
            solver_time_limit_seconds=2,
        )
        state = SystemState(start.isoformat(), 50, 5, 0)

        schedule = optimize_schedule(forecast, state, config)

        self.assertTrue(all(quarter["battery_export_kw"] == 0 for quarter in schedule.optimizer_details["quarters"]))

    def test_grid_charge_increases_optimized_capacity_peak(self):
        start = datetime(2026, 12, 24, tzinfo=timezone(timedelta(hours=1)))
        forecast = ForecastData(
            timestamps=[(start + timedelta(minutes=15 * index)).isoformat() for index in range(4)],
            load_kw=[2.0, 2.0, 2.0, 2.0],
            pv_kw=[0.0, 0.0, 0.0, 0.0],
            import_price_eur_kwh=[-0.10, -0.10, -0.10, -0.10],
            export_price_eur_kwh=[0.0, 0.0, 0.0, 0.0],
        )
        config = EMSConfig(
            battery_capacity_kwh=60,
            battery_max_power_kw=10,
            battery_min_soc=15,
            battery_reserve_soc=25,
            trading_profile="confort",
            fluvius_kwh_tariff_eur_kwh=0,
            fluvius_capacity_tariff_eur_kw_month=4.5,
            degradation_cost_eur_kwh=0,
            solver_time_limit_seconds=2,
        )
        state = SystemState(start.isoformat(), 50, 0, 2)

        schedule = optimize_schedule(forecast, state, config, current_monthly_peak_kw=3.0)

        optimized_peak = schedule.optimizer_details["parameters"]["optimized_peak_kw"]
        maximum_import = max(quarter["import_kw"] for quarter in schedule.optimizer_details["quarters"])
        self.assertGreaterEqual(optimized_peak + 1e-6, maximum_import)
        self.assertGreaterEqual(optimized_peak, 3.0)

    def test_gemoedsrust_profile_charges_on_negative_net_purchase_price(self):
        start = datetime(2026, 11, 26, tzinfo=timezone(timedelta(hours=1)))
        forecast = ForecastData(
            timestamps=[(start + timedelta(minutes=15 * index)).isoformat() for index in range(12)],
            load_kw=[1.0] * 12,
            pv_kw=[0.0] * 12,
            import_price_eur_kwh=[-0.25] * 12,
            export_price_eur_kwh=[0.0] * 12,
        )
        config = EMSConfig(
            battery_capacity_kwh=60,
            battery_max_power_kw=10,
            battery_min_soc=15,
            battery_reserve_soc=80,
            trading_profile="gemoedsrust",
            smart_charge_price_mode="relative",
            smart_charge_discount_pct=20,
            smart_charge_target_soc=80,
            fluvius_kwh_tariff_eur_kwh=0,
            fluvius_capacity_tariff_eur_kw_month=0,
            degradation_cost_eur_kwh=0,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            solver_time_limit_seconds=2,
        )
        state = SystemState(start.isoformat(), 34, 0, 1)

        schedule = optimize_schedule(forecast, state, config)

        quarters = schedule.optimizer_details["quarters"]
        self.assertGreater(sum(quarter["grid_charge_kw"] for quarter in quarters), 0)
        self.assertEqual(schedule.optimizer_details["parameters"]["trading_profile"], "confort")

    def test_gemoedsrust_profile_fixed_price_rule_uses_fixed_threshold(self):
        start = datetime(2026, 11, 26, tzinfo=timezone(timedelta(hours=1)))
        forecast = ForecastData(
            timestamps=[(start + timedelta(minutes=15 * index)).isoformat() for index in range(12)],
            load_kw=[1.0] * 12,
            pv_kw=[0.0] * 12,
            import_price_eur_kwh=[0.05] * 12,
            export_price_eur_kwh=[0.04] * 12,
        )
        config = EMSConfig(
            battery_capacity_kwh=60,
            battery_max_power_kw=10,
            battery_min_soc=15,
            battery_reserve_soc=80,
            trading_profile="gemoedsrust",
            smart_charge_price_mode="fixed",
            smart_charge_fixed_price_eur_kwh=0.08,
            smart_charge_target_soc=80,
            fluvius_kwh_tariff_eur_kwh=0,
            fluvius_capacity_tariff_eur_kw_month=0,
            degradation_cost_eur_kwh=0,
            solver_time_limit_seconds=2,
        )
        state = SystemState(start.isoformat(), 34, 0, 1)

        schedule = optimize_schedule(forecast, state, config)

        self.assertEqual(
            schedule.optimizer_details["parameters"]["smart_charge_eligible_quarters"],
            0,
        )

    def test_max_self_consumption_profile_disables_grid_arbitrage(self):
        forecast = ForecastData(
            timestamps=[
                "2026-11-26T00:00:00+01:00",
                "2026-11-26T00:15:00+01:00",
            ],
            load_kw=[0.0, 4.0],
            pv_kw=[0.0, 0.0],
            import_price_eur_kwh=[0.10, 0.60],
            export_price_eur_kwh=[0.04, 0.04],
        )
        config = EMSConfig(
            battery_capacity_kwh=10,
            battery_max_power_kw=4,
            battery_min_soc=15,
            battery_reserve_soc=25,
            trading_profile="max_self_consumption",
            fluvius_kwh_tariff_eur_kwh=0,
            fluvius_capacity_tariff_eur_kw_month=0,
            solver_time_limit_seconds=2,
        )
        state = SystemState("2026-11-26T00:00:00+01:00", 15, 0, 0)

        schedule = optimize_schedule(forecast, state, config)

        self.assertTrue(all(quarter["grid_charge_kw"] == 0 for quarter in schedule.optimizer_details["quarters"]))
        self.assertEqual(schedule.optimizer_details["parameters"]["trading_enabled"], False)

    def test_small_grid_trade_is_disabled_but_self_use_is_unaffected(self):
        forecast = ForecastData(
            timestamps=[
                (datetime(2026, 11, 26, tzinfo=timezone(timedelta(hours=1)))
                 + timedelta(minutes=15 * index)).isoformat()
                for index in range(12)
            ],
            load_kw=[1.0] * 12,
            pv_kw=[0.0] * 12,
            import_price_eur_kwh=[0.10] * 12,
            export_price_eur_kwh=[0.04] * 12,
        )
        config = EMSConfig(
            battery_capacity_kwh=10,
            battery_max_power_kw=4,
            battery_min_soc=15,
            battery_reserve_soc=25,
            minimum_trade_profit_eur_kwh=0.04,
            minimum_trade_energy_kwh=0.5,
            fluvius_kwh_tariff_eur_kwh=0,
            fluvius_capacity_tariff_eur_kw_month=0,
            solver_time_limit_seconds=2,
        )
        state = SystemState("2026-11-26T00:00:00+01:00", 26, 0, 1)

        schedule = optimize_schedule(forecast, state, config)

        quarters = schedule.optimizer_details["quarters"]
        self.assertTrue(all(quarter["grid_charge_kw"] == 0 for quarter in quarters))
        self.assertLess(min(schedule.soc_percent), config.battery_reserve_soc)
        self.assertGreaterEqual(min(schedule.soc_percent), config.battery_min_soc - 1e-6)
        house_discharge = [value for value in schedule.battery_kw if value < 0]
        self.assertTrue(house_discharge)
        self.assertTrue(all(abs(value) * 0.25 < config.minimum_trade_energy_kwh for value in house_discharge))

    def test_battery_export_keeps_soc_above_trade_reserve(self):
        start = datetime(2026, 11, 26, tzinfo=timezone(timedelta(hours=1)))
        forecast = ForecastData(
            timestamps=[(start + timedelta(minutes=15 * index)).isoformat() for index in range(12)],
            load_kw=[0.0] * 12,
            pv_kw=[0.0] * 12,
            import_price_eur_kwh=[0.10] + [0.60] * 11,
            export_price_eur_kwh=[0.04] + [0.60] * 11,
        )
        config = EMSConfig(
            battery_capacity_kwh=10,
            battery_max_power_kw=4,
            battery_min_soc=15,
            battery_reserve_soc=25,
            minimum_trade_profit_eur_kwh=0.04,
            minimum_trade_energy_kwh=0.5,
            fluvius_kwh_tariff_eur_kwh=0,
            fluvius_capacity_tariff_eur_kw_month=0,
            degradation_cost_eur_kwh=0.02,
            solver_time_limit_seconds=2,
        )
        state = SystemState("2026-11-26T00:00:00+01:00", 80, 0, 0)

        schedule = optimize_schedule(forecast, state, config)

        quarters = schedule.optimizer_details["quarters"]
        export_quarters = [quarter for quarter in quarters if quarter["battery_export_kw"] > 0]
        self.assertTrue(export_quarters)
        self.assertGreaterEqual(min(schedule.soc_percent), 25 - 1e-6)

    def test_terminal_soc_reserves_predicted_load_until_next_pv(self):
        start = datetime(2026, 11, 26, tzinfo=timezone(timedelta(hours=1)))
        timestamps = [(start + timedelta(minutes=15 * index)).isoformat() for index in range(192)]
        pv_kw = [
            4.0 if 8 <= datetime.fromisoformat(stamp).hour < 16 else 0.0
            for stamp in timestamps
        ]
        forecast = ForecastData(
            timestamps=timestamps,
            load_kw=[0.3] * len(timestamps),
            pv_kw=pv_kw,
            import_price_eur_kwh=[0.4] * len(timestamps),
            export_price_eur_kwh=[0.04] * len(timestamps),
        )
        config = EMSConfig(
            battery_capacity_kwh=10,
            battery_max_power_kw=4,
            battery_min_soc=15,
            battery_reserve_soc=25,
            solver_time_limit_seconds=2,
        )
        state = SystemState("2026-11-26T00:00:00+01:00", 30, 0, 0.3)

        schedule = optimize_schedule(forecast, state, config)

        parameters = schedule.optimizer_details["parameters"]
        self.assertAlmostEqual(parameters["terminal_predicted_night_load_kwh"], 2.4)
        self.assertAlmostEqual(
            parameters["terminal_autonomy_soc_percent"],
            (1.5 + 2.4 / config.discharge_efficiency) / 10 * 100,
        )
        self.assertGreaterEqual(
            schedule.soc_percent[-1],
            parameters["terminal_autonomy_soc_percent"] - 1e-6,
        )
        self.assertTrue(any(
            quarter["charge_kw"] > 0.01
            for quarter in schedule.optimizer_details["quarters"]
            if quarter["pv_kw"] > 0.1
        ))


if __name__ == "__main__":
    unittest.main()
