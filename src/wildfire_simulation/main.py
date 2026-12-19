"""Main entry point for Wildfire Simulation & Containment Intelligence Platform."""

import argparse
import sys
from pathlib import Path
from typing import Optional

from .config import get_config
from .evaluation import run_full_evaluation, SimulationRunner
from .visualization import DashboardApp


def run_simulation(args):
    print("=" * 60)
    print("OOTY HACKS 2026 - Wildfire Simulation Platform")
    print("=" * 60)
    
    runner = SimulationRunner(args.config, args.data_dir)
    runner.load_data()
    
    if args.strategy == 'all':
        print("Running all strategies...")
        results = runner.run_all_strategies(args.max_steps)
    else:
        from .optimization import StrategyType
        strategy_map = {
            'baseline': StrategyType.BASELINE,
            'greedy': StrategyType.GREEDY,
            'perimeter': StrategyType.PERIMETER,
            'optimized': StrategyType.OPTIMIZED,
            'predictive': StrategyType.PREDICTIVE,
            'hybrid': StrategyType.HYBRID
        }
        strategy = strategy_map.get(args.strategy, StrategyType.OPTIMIZED)
        print(f"Running {strategy.value} strategy...")
        results = [runner.run_strategy(strategy, args.max_steps)]
    
    from .evaluation import ComparisonReport
    report = runner.compare_results(results)
    print(report.summary)
    
    if args.output:
        runner.save_results(results, args.output)
        print(f"Results saved to {args.output}")
    
    if args.visualize and results:
        print("Launching visualization dashboard...")
        app = DashboardApp(args.config)
        app.load_simulation_data(results[0].visualization_history)
        app.run(host=args.host, port=args.port, debug=args.debug)


def run_dashboard(args):
    print("Launching dashboard with sample data...")
    runner = SimulationRunner(args.config, args.data_dir)
    runner.load_data()
    
    from .optimization import StrategyType
    result = runner.run_strategy(StrategyType.OPTIMIZED, args.max_steps)
    
    app = DashboardApp(args.config)
    app.load_simulation_data(result.visualization_history)
    app.run(host=args.host, port=args.port, debug=args.debug)


def run_evaluation(args):
    print("Running full evaluation suite...")
    report = run_full_evaluation(
        config_path=args.config,
        data_dir=args.data_dir,
        output_dir=args.output,
        max_steps=args.max_steps
    )
    print(report.summary)


def generate_synthetic_data(args):
    from .preprocessing import DataPreprocessor
    preprocessor = DataPreprocessor(args.config)
    
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("Generating synthetic terrain data...")
    terrain = preprocessor.load_terrain_data("")
    
    import numpy as np
    np.save(output_path / "elevation.npy", terrain.elevation)
    np.save(output_path / "slope.npy", terrain.slope)
    np.save(output_path / "aspect.npy", terrain.aspect)
    np.save(output_path / "vegetation.npy", terrain.vegetation_density)
    np.save(output_path / "moisture.npy", terrain.moisture)
    np.save(output_path / "fuel_type.npy", terrain.fuel_type)
    
    print("Generating synthetic weather data...")
    weather = preprocessor.load_weather_data("", 500)
    np.save(output_path / "wind_speed.npy", weather.wind_speed)
    np.save(output_path / "wind_direction.npy", weather.wind_direction)
    np.save(output_path / "temperature.npy", weather.temperature)
    np.save(output_path / "humidity.npy", weather.humidity)
    np.save(output_path / "precipitation.npy", weather.precipitation)
    
    print("Generating synthetic fire data...")
    fire = preprocessor.load_fire_data("")
    np.save(output_path / "ignition_points.npy", fire.ignition_points)
    np.save(output_path / "fire_perimeter.npy", fire.fire_perimeter)
    np.save(output_path / "burn_history.npy", fire.burn_history)
    
    print(f"Synthetic data saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Wildfire Simulation & Containment Intelligence Platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m wildfire_simulation simulate --strategy optimized --visualize
  python -m wildfire_simulation simulate --strategy all --output outputs/run1
  python -m wildfire_simulation dashboard --max-steps 200
  python -m wildfire_simulation evaluate --output outputs/eval
  python -m wildfire_simulation generate-data --output data/synthetic
        """
    )
    parser.add_argument('--config', '-c', type=str, help='Path to config YAML file')
    parser.add_argument('--data-dir', '-d', type=str, help='Path to data directory')
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    sim_parser = subparsers.add_parser('simulate', help='Run simulation')
    sim_parser.add_argument('--strategy', '-s', type=str, default='optimized',
                           choices=['baseline', 'greedy', 'perimeter', 'optimized', 'predictive', 'hybrid', 'all'],
                           help='Containment strategy to use')
    sim_parser.add_argument('--max-steps', '-m', type=int, default=None, help='Maximum simulation steps')
    sim_parser.add_argument('--output', '-o', type=str, help='Output directory for results')
    sim_parser.add_argument('--visualize', '-v', action='store_true', help='Launch visualization dashboard')
    sim_parser.add_argument('--host', type=str, default='127.0.0.1', help='Dashboard host')
    sim_parser.add_argument('--port', type=int, default=8050, help='Dashboard port')
    sim_parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    dash_parser = subparsers.add_parser('dashboard', help='Launch interactive dashboard')
    dash_parser.add_argument('--max-steps', '-m', type=int, default=200, help='Maximum simulation steps')
    dash_parser.add_argument('--host', type=str, default='127.0.0.1', help='Dashboard host')
    dash_parser.add_argument('--port', type=int, default=8050, help='Dashboard port')
    dash_parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    eval_parser = subparsers.add_parser('evaluate', help='Run full evaluation suite')
    eval_parser.add_argument('--output', '-o', type=str, default='outputs/evaluation', help='Output directory')
    eval_parser.add_argument('--max-steps', '-m', type=int, default=None, help='Maximum simulation steps')
    
    gen_parser = subparsers.add_parser('generate-data', help='Generate synthetic test data')
    gen_parser.add_argument('--output', '-o', type=str, default='data/synthetic', help='Output directory')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    if args.command == 'simulate':
        run_simulation(args)
    elif args.command == 'dashboard':
        run_dashboard(args)
    elif args.command == 'evaluate':
        run_evaluation(args)
    elif args.command == 'generate-data':
        generate_synthetic_data(args)


if __name__ == '__main__':
    main()