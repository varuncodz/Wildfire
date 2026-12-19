"""Evaluation and comparison framework for wildfire simulation strategies."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from pathlib import Path
import json
import time
from copy import deepcopy

from .config import get_config
from .preprocessing import DataPreprocessor, TerrainData, WeatherData, FireData
from .simulation import FireSimulation, SimulationState, CellState
from .predictive import PredictiveEngine, PredictionResult
from .agents import MultiAgentCoordinator, FirefighterAgent, AgentState
from .optimization import ResourceOptimizer, StrategyEvaluator, StrategyType, AllocationPlan
from .visualization import VisualizationData, create_comparison_chart


@dataclass
class SimulationResult:
    strategy: str
    final_state: SimulationState
    step_history: List[Dict]
    agent_history: List[List[Dict]]
    visualization_history: List[VisualizationData]
    metrics: Dict
    runtime: float


@dataclass
class ComparisonReport:
    results: List[SimulationResult]
    baseline_metrics: Dict
    improvements: Dict
    ranking: List[Tuple[str, float]]
    summary: str


class SimulationRunner:
    def __init__(self, config_path: Optional[str] = None, data_dir: Optional[str] = None):
        self.config = get_config(config_path)
        self.data_dir = data_dir
        self.preprocessor = DataPreprocessor(config_path)
        self.simulation = FireSimulation(config_path)
        self.predictive_engine = PredictiveEngine(config_path)
        self.coordinator = MultiAgentCoordinator(config_path)
        self.optimizer = ResourceOptimizer(config_path)
        self.evaluator = StrategyEvaluator(config_path)
        
        self.terrain_data: Optional[TerrainData] = None
        self.weather_data: Optional[WeatherData] = None
        self.fire_data: Optional[FireData] = None

    def load_data(self, data_dir: Optional[str] = None):
        dir_path = data_dir or self.data_dir
        if dir_path:
            self.terrain_data = self.preprocessor.load_terrain_data(dir_path)
            self.weather_data = self.preprocessor.load_weather_data(
                dir_path, self.config.simulation.max_steps
            )
            self.fire_data = self.preprocessor.load_fire_data(dir_path)
        else:
            self.terrain_data = self.preprocessor.load_terrain_data("")
            self.weather_data = self.preprocessor.load_weather_data(
                "", self.config.simulation.max_steps
            )
            self.fire_data = self.preprocessor.load_fire_data("")

    def run_baseline(self, max_steps: Optional[int] = None) -> SimulationResult:
        return self._run_strategy(StrategyType.BASELINE, max_steps)

    def run_strategy(self, strategy: StrategyType, max_steps: Optional[int] = None) -> SimulationResult:
        return self._run_strategy(strategy, max_steps)

    def run_all_strategies(self, max_steps: Optional[int] = None) -> List[SimulationResult]:
        strategies = [
            StrategyType.BASELINE,
            StrategyType.GREEDY,
            StrategyType.PERIMETER,
            StrategyType.OPTIMIZED,
            StrategyType.PREDICTIVE,
            StrategyType.HYBRID
        ]
        results = []
        for strategy in strategies:
            print(f"Running {strategy.value} strategy...")
            result = self._run_strategy(strategy, max_steps)
            results.append(result)
        return results

    def _run_strategy(self, strategy: StrategyType, max_steps: Optional[int] = None) -> SimulationResult:
        start_time = time.time()
        max_steps = max_steps or self.config.simulation.max_steps
        
        state = self.simulation.initialize(
            self.terrain_data, self.weather_data, self.fire_data.ignition_points
        )
        
        self.coordinator.initialize_agents(self.terrain_data)
        agents = deepcopy(self.coordinator.agents)
        
        step_history = []
        agent_history = []
        viz_history = []
        
        prediction = None
        if strategy != StrategyType.BASELINE:
            prediction = self.predictive_engine.predict(
                self.terrain_data, self.weather_data, 0, state.fire_state
            )
        
        for step in range(max_steps):
            step_data = self.simulation.get_statistics(state)
            step_data['step'] = step
            step_history.append(step_data)
            
            agent_data = []
            for agent in agents:
                agent_data.append({
                    'id': agent.id,
                    'position': agent.position.copy(),
                    'state': agent.state,
                    'water': agent.water_current,
                    'suppressed': agent.total_suppressed,
                    'distance': agent.total_distance
                })
            agent_history.append(agent_data)
            
            suppression_map = None
            if strategy != StrategyType.BASELINE:
                plan = self.optimizer.create_allocation_plan(
                    agents, state, prediction, self.terrain_data, strategy
                )
                
                for agent in agents:
                    if agent.id in plan.agent_assignments:
                        agent.target = np.array(plan.agent_assignments[agent.id])
                        path = self.coordinator.pathfinder.find_path(
                            tuple(agent.position.astype(int)), 
                            tuple(agent.target), 
                            state.fire_state
                        )
                        if path:
                            agent.path = path[1:]
                            agent.state = AgentState.MOVING
                
                suppression_map = self.coordinator.step(
                    agents, state, self.terrain_data, prediction, strategy.value
                )
                
                if step % 5 == 0:
                    prediction = self.predictive_engine.predict(
                        self.terrain_data, self.weather_data, step, state.fire_state
                    )
            else:
                suppression_map = np.zeros((self.config.simulation.grid_size, self.config.simulation.grid_size))
            
            state = self.simulation.step(state, self.terrain_data, self.weather_data, suppression_map)
            
            viz_data = VisualizationData(
                fire_state=state.fire_state.copy(),
                temperature=state.temperature.copy(),
                fuel_remaining=state.fuel_remaining.copy(),
                agents=deepcopy(agents),
                prediction=prediction,
                suppression_map=suppression_map,
                step=state.step,
                stats=self.simulation.get_statistics(state)
            )
            viz_history.append(viz_data)
            
            if self.simulation.is_complete(state):
                break
        
        runtime = time.time() - start_time
        metrics = self.evaluator.evaluate_strategy(strategy.value, state, agents, step_history)
        
        return SimulationResult(
            strategy=strategy.value,
            final_state=state,
            step_history=step_history,
            agent_history=agent_history,
            visualization_history=viz_history,
            metrics=metrics,
            runtime=runtime
        )

    def compare_results(self, results: List[SimulationResult]) -> ComparisonReport:
        baseline = next((r for r in results if r.strategy == 'baseline'), results[0])
        baseline_metrics = baseline.metrics
        
        improvements = {}
        for r in results:
            if r.strategy != 'baseline':
                burned_reduction = (baseline_metrics['total_burned_cells'] - r.metrics['total_burned_cells']) / max(baseline_metrics['total_burned_cells'], 1) * 100
                time_reduction = 0
                if baseline_metrics['containment_time'] > 0 and r.metrics['containment_time'] > 0:
                    time_reduction = (baseline_metrics['containment_time'] - r.metrics['containment_time']) / baseline_metrics['containment_time'] * 100
                improvements[r.strategy] = {
                    'burned_reduction_pct': burned_reduction,
                    'time_reduction_pct': time_reduction,
                    'distance_ratio': r.metrics['total_distance'] / max(baseline_metrics['total_distance'], 1),
                    'efficiency_gain': r.metrics['efficiency'] / max(baseline_metrics['efficiency'], 0.001)
                }
        
        ranking = sorted(
            [(r.strategy, r.metrics['total_burned_cells']) for r in results],
            key=lambda x: x[1]
        )
        
        summary = self._generate_summary(results, baseline_metrics, improvements)
        
        return ComparisonReport(
            results=results,
            baseline_metrics=baseline_metrics,
            improvements=improvements,
            ranking=ranking,
            summary=summary
        )

    def _generate_summary(self, results: List[SimulationResult], 
                         baseline: Dict, improvements: Dict) -> str:
        lines = [
            "=" * 60,
            "WILDFIRE SIMULATION - STRATEGY COMPARISON REPORT",
            "=" * 60,
            f"\nBaseline (No Intervention):",
            f"  Burned Cells: {baseline['total_burned_cells']}",
            f"  Containment Time: {baseline['containment_time'] if baseline['containment_time'] > 0 else 'Not contained'} steps",
            f"  Total Distance: {baseline['total_distance']:.1f}",
            f"  Suppression Efficiency: {baseline['efficiency']:.3f}",
            "\nStrategy Improvements over Baseline:"
        ]
        
        for strategy, imp in improvements.items():
            lines.append(f"  {strategy}:")
            lines.append(f"    Burned Reduction: {imp['burned_reduction_pct']:.1f}%")
            lines.append(f"    Time Reduction: {imp['time_reduction_pct']:.1f}%")
            lines.append(f"    Distance Ratio: {imp['distance_ratio']:.2f}x")
            lines.append(f"    Efficiency Gain: {imp['efficiency_gain']:.2f}x")
        
        best = min(results, key=lambda r: r.metrics['total_burned_cells'])
        lines.append(f"\nBest Strategy: {best.strategy} (Burned: {best.metrics['total_burned_cells']})")
        lines.append("=" * 60)
        
        return "\n".join(lines)

    def save_results(self, results: List[SimulationResult], output_dir: str):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        for result in results:
            strategy_dir = Path(output_dir) / result.strategy
            strategy_dir.mkdir(exist_ok=True)
            
            pd.DataFrame(result.step_history).to_csv(strategy_dir / 'step_history.csv', index=False)
            
            with open(strategy_dir / 'metrics.json', 'w') as f:
                json.dump(result.metrics, f, indent=2)
            
            with open(strategy_dir / 'config.json', 'w') as f:
                json.dump(self.config.to_dict(), f, indent=2)
        
        report = self.compare_results(results)
        with open(Path(output_dir) / 'comparison_report.txt', 'w') as f:
            f.write(report.summary)
        
        comparison_data = [r.metrics for r in results]
        fig = create_comparison_chart(comparison_data)
        fig.write_html(Path(output_dir) / 'comparison.html')
        
        print(f"Results saved to {output_dir}")


def run_full_evaluation(config_path: Optional[str] = None, 
                       data_dir: Optional[str] = None,
                       output_dir: str = "outputs/evaluation",
                       max_steps: Optional[int] = None) -> ComparisonReport:
    runner = SimulationRunner(config_path, data_dir)
    runner.load_data()
    
    print("Running all strategies...")
    results = runner.run_all_strategies(max_steps)
    
    print("Generating comparison report...")
    report = runner.compare_results(results)
    
    print("Saving results...")
    runner.save_results(results, output_dir)
    
    print(report.summary)
    return report