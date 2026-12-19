"""Resource optimization for wildfire containment strategies."""

import numpy as np
from typing import List, Tuple, Dict, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import itertools
from scipy.optimize import linear_sum_assignment

from .config import get_config, OptimizationConfig
from .simulation import SimulationState, CellState
from .agents import FirefighterAgent, MultiAgentCoordinator
from .predictive import PredictionResult, PredictiveEngine


class StrategyType(Enum):
    BASELINE = "baseline"
    GREEDY = "greedy"
    PERIMETER = "perimeter"
    OPTIMIZED = "optimized"
    PREDICTIVE = "predictive"
    HYBRID = "hybrid"


@dataclass
class AllocationPlan:
    agent_assignments: Dict[int, Tuple[int, int]]
    priority_zones: List[Tuple[int, int]]
    resource_distribution: np.ndarray
    expected_containment_time: float
    expected_burned_area: float


class ResourceOptimizer:
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.opt_config: OptimizationConfig = self.config.optimization

    def create_allocation_plan(self, agents: List[FirefighterAgent], 
                              sim_state: SimulationState, 
                              prediction: PredictionResult,
                              terrain_data,
                              strategy: StrategyType = StrategyType.OPTIMIZED) -> AllocationPlan:
        if strategy == StrategyType.BASELINE:
            return self._baseline_allocation(agents, sim_state)
        elif strategy == StrategyType.GREEDY:
            return self._greedy_allocation(agents, sim_state, prediction)
        elif strategy == StrategyType.PERIMETER:
            return self._perimeter_allocation(agents, sim_state)
        elif strategy == StrategyType.OPTIMIZED:
            return self._optimized_allocation(agents, sim_state, prediction, terrain_data)
        elif strategy == StrategyType.PREDICTIVE:
            return self._predictive_allocation(agents, sim_state, prediction, terrain_data)
        elif strategy == StrategyType.HYBRID:
            return self._hybrid_allocation(agents, sim_state, prediction, terrain_data)
        return self._baseline_allocation(agents, sim_state)

    def _baseline_allocation(self, agents: List[FirefighterAgent], 
                            sim_state: SimulationState) -> AllocationPlan:
        assignments = {}
        for agent in agents:
            assignments[agent.id] = tuple(agent.position.astype(int))
        
        return AllocationPlan(
            agent_assignments=assignments,
            priority_zones=[],
            resource_distribution=np.zeros(sim_state.fire_state.shape),
            expected_containment_time=0.0,
            expected_burned_area=0.0
        )

    def _greedy_allocation(self, agents: List[FirefighterAgent],
                          sim_state: SimulationState,
                          prediction: PredictionResult) -> AllocationPlan:
        burning = np.argwhere(sim_state.fire_state == CellState.BURNING)
        assignments = {}
        
        for agent in agents:
            if len(burning) == 0:
                assignments[agent.id] = tuple(agent.position.astype(int))
                continue
            
            distances = np.linalg.norm(burning - agent.position, axis=1)
            closest_idx = np.argmin(distances)
            assignments[agent.id] = tuple(burning[closest_idx])
        
        return AllocationPlan(
            agent_assignments=assignments,
            priority_zones=burning.tolist()[:10],
            resource_distribution=np.zeros(sim_state.fire_state.shape),
            expected_containment_time=0.0,
            expected_burned_area=0.0
        )

    def _perimeter_allocation(self, agents: List[FirefighterAgent],
                             sim_state: SimulationState) -> AllocationPlan:
        fire_front = sim_state.fire_front
        assignments = {}
        
        if len(fire_front) == 0:
            return self._baseline_allocation(agents, sim_state)
        
        agent_positions = np.array([a.position for a in agents])
        front_positions = fire_front
        
        cost_matrix = np.zeros((len(agents), len(front_positions)))
        for i, agent in enumerate(agents):
            for j, front in enumerate(front_positions):
                cost_matrix[i, j] = np.linalg.norm(agent.position - front)
        
        if len(agents) <= len(front_positions):
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for i, j in zip(row_ind, col_ind):
                assignments[agents[i].id] = tuple(front_positions[j])
        else:
            for i, agent in enumerate(agents):
                if i < len(front_positions):
                    assignments[agent.id] = tuple(front_positions[i])
                else:
                    assignments[agent.id] = tuple(agent.position.astype(int))
        
        return AllocationPlan(
            agent_assignments=assignments,
            priority_zones=fire_front.tolist(),
            resource_distribution=np.zeros(sim_state.fire_state.shape),
            expected_containment_time=0.0,
            expected_burned_area=0.0
        )

    def _optimized_allocation(self, agents: List[FirefighterAgent],
                             sim_state: SimulationState,
                             prediction: PredictionResult,
                             terrain_data) -> AllocationPlan:
        risk_map = prediction.risk_zones
        fire_front = sim_state.fire_front
        grid_size = sim_state.grid_size
        
        candidate_zones = []
        
        if len(fire_front) > 0:
            for fx, fy in fire_front:
                risk = risk_map[fx, fy]
                candidate_zones.append(((fx, fy), risk * 1.5, 'front'))
        
        high_risk = np.argwhere(risk_map > 0.6)
        for rx, ry in high_risk:
            if sim_state.fire_state[rx, ry] == CellState.UNBURNED:
                risk = risk_map[rx, ry]
                candidate_zones.append(((rx, ry), risk * 1.2, 'preemptive'))
        
        candidate_zones.sort(key=lambda x: -x[1])
        top_zones = [z[0] for z in candidate_zones[:len(agents) * 2]]
        
        if not top_zones:
            return self._baseline_allocation(agents, sim_state)
        
        agent_positions = np.array([a.position for a in agents])
        zone_positions = np.array(top_zones)
        
        cost_matrix = np.zeros((len(agents), len(zone_positions)))
        for i, agent in enumerate(agents):
            for j, zone in enumerate(zone_positions):
                dist = np.linalg.norm(agent.position - zone)
                risk_bonus = candidate_zones[j][1] * 10
                cost_matrix[i, j] = dist - risk_bonus
        
        n_agents = len(agents)
        n_zones = len(zone_positions)
        
        if n_agents <= n_zones:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            assignments = {}
            for i, j in zip(row_ind, col_ind):
                assignments[agents[i].id] = tuple(zone_positions[j])
        else:
            assignments = {}
            for i, agent in enumerate(agents):
                if i < n_zones:
                    assignments[agent.id] = tuple(zone_positions[i])
                else:
                    assignments[agent.id] = tuple(agent.position.astype(int))
        
        resource_dist = np.zeros((grid_size, grid_size))
        for zone in top_zones[:len(agents)]:
            x, y = zone
            resource_dist[x, y] = 1.0
        
        return AllocationPlan(
            agent_assignments=assignments,
            priority_zones=top_zones[:len(agents)],
            resource_distribution=resource_dist,
            expected_containment_time=0.0,
            expected_burned_area=0.0
        )

    def _predictive_allocation(self, agents: List[FirefighterAgent],
                              sim_state: SimulationState,
                              prediction: PredictionResult,
                              terrain_data) -> AllocationPlan:
        spread_prob = prediction.spread_direction
        spread_rate = prediction.spread_rate
        ignition_prob = prediction.ignition_probability
        
        future_risk = spread_prob * 0.5 + spread_rate * 0.3 + ignition_prob * 0.2
        
        fire_front = sim_state.fire_front
        candidate_zones = []
        
        if len(fire_front) > 0:
            for fx, fy in fire_front:
                risk = future_risk[fx, fy]
                candidate_zones.append(((fx, fy), risk * 2.0, 'active_front'))
        
        high_future = np.argwhere(future_risk > 0.5)
        for rx, ry in high_future:
            if sim_state.fire_state[rx, ry] == CellState.UNBURNED:
                risk = future_risk[rx, ry]
                candidate_zones.append(((rx, ry), risk * 1.5, 'predicted_spread'))
        
        candidate_zones.sort(key=lambda x: -x[1])
        top_zones = [z[0] for z in candidate_zones[:len(agents) * 3]]
        
        if not top_zones:
            return self._baseline_allocation(agents, sim_state)
        
        agent_positions = np.array([a.position for a in agents])
        zone_positions = np.array(top_zones)
        
        cost_matrix = np.zeros((len(agents), len(zone_positions)))
        for i, agent in enumerate(agents):
            for j, zone in enumerate(zone_positions):
                dist = np.linalg.norm(agent.position - zone)
                risk_bonus = candidate_zones[j][1] * 15
                cost_matrix[i, j] = dist - risk_bonus
        
        n_agents = len(agents)
        n_zones = len(zone_positions)
        
        if n_agents <= n_zones:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            assignments = {}
            for i, j in zip(row_ind, col_ind):
                assignments[agents[i].id] = tuple(zone_positions[j])
        else:
            assignments = {}
            for i, agent in enumerate(agents):
                if i < n_zones:
                    assignments[agent.id] = tuple(zone_positions[i])
                else:
                    assignments[agent.id] = tuple(agent.position.astype(int))
        
        resource_dist = np.zeros((sim_state.grid_size, sim_state.grid_size))
        for zone in top_zones[:len(agents)]:
            x, y = zone
            resource_dist[x, y] = 1.0
        
        return AllocationPlan(
            agent_assignments=assignments,
            priority_zones=top_zones[:len(agents)],
            resource_distribution=resource_dist,
            expected_containment_time=0.0,
            expected_burned_area=0.0
        )

    def _hybrid_allocation(self, agents: List[FirefighterAgent],
                          sim_state: SimulationState,
                          prediction: PredictionResult,
                          terrain_data) -> AllocationPlan:
        opt_plan = self._optimized_allocation(agents, sim_state, prediction, terrain_data)
        pred_plan = self._predictive_allocation(agents, sim_state, prediction, terrain_data)
        
        combined_assignments = {}
        for agent in agents:
            opt_target = opt_plan.agent_assignments.get(agent.id)
            pred_target = pred_plan.agent_assignments.get(agent.id)
            
            if opt_target and pred_target:
                opt_dist = np.linalg.norm(agent.position - opt_target)
                pred_dist = np.linalg.norm(agent.position - pred_target)
                
                opt_risk = prediction.risk_zones[opt_target]
                pred_risk = prediction.risk_zones[pred_target]
                
                opt_score = opt_risk * 10 - opt_dist
                pred_score = pred_risk * 10 - pred_dist
                
                combined_assignments[agent.id] = opt_target if opt_score > pred_score else pred_target
            elif opt_target:
                combined_assignments[agent.id] = opt_target
            elif pred_target:
                combined_assignments[agent.id] = pred_target
            else:
                combined_assignments[agent.id] = tuple(agent.position.astype(int))
        
        combined_zones = list(set(opt_plan.priority_zones + pred_plan.priority_zones))[:len(agents)]
        combined_dist = np.maximum(opt_plan.resource_distribution, pred_plan.resource_distribution)
        
        return AllocationPlan(
            agent_assignments=combined_assignments,
            priority_zones=combined_zones,
            resource_distribution=combined_dist,
            expected_containment_time=0.0,
            expected_burned_area=0.0
        )


class StrategyEvaluator:
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)

    def evaluate_strategy(self, strategy_name: str, sim_state: SimulationState,
                         agents: List[FirefighterAgent], 
                         step_history: List[Dict]) -> Dict:
        stats = sim_state.get_statistics() if hasattr(sim_state, 'get_statistics') else {}
        
        total_distance = sum(a.total_distance for a in agents)
        total_suppressed = sum(a.total_suppressed for a in agents)
        total_actions = sum(a.suppression_actions for a in agents)
        
        burned_cells = np.sum(sim_state.fire_state == CellState.BURNED)
        burning_cells = np.sum(sim_state.fire_state == CellState.BURNING)
        suppressed_cells = np.sum(sim_state.fire_state == CellState.SUPPRESSED)
        
        containment_time = sim_state.step if burning_cells == 0 else -1
        total_burned = burned_cells + burning_cells
        
        return {
            'strategy': strategy_name,
            'steps': sim_state.step,
            'containment_time': containment_time,
            'total_burned_cells': int(total_burned),
            'burned_percentage': total_burned / (sim_state.grid_size ** 2) * 100,
            'suppressed_cells': int(suppressed_cells),
            'total_distance': total_distance,
            'total_suppressed': total_suppressed,
            'total_actions': total_actions,
            'efficiency': total_suppressed / max(total_actions, 1),
            'resource_efficiency': total_suppressed / max(total_distance, 1)
        }

    def compare_strategies(self, results: List[Dict]) -> Dict:
        if not results:
            return {}
        
        baseline = next((r for r in results if r['strategy'] == 'baseline'), results[0])
        best = min(results, key=lambda r: r['total_burned_cells'])
        fastest = min(results, key=lambda r: r['containment_time'] if r['containment_time'] > 0 else float('inf'))
        
        improvements = {}
        for r in results:
            if r['strategy'] != 'baseline':
                burned_improvement = (baseline['total_burned_cells'] - r['total_burned_cells']) / max(baseline['total_burned_cells'], 1) * 100
                time_improvement = 0
                if baseline['containment_time'] > 0 and r['containment_time'] > 0:
                    time_improvement = (baseline['containment_time'] - r['containment_time']) / baseline['containment_time'] * 100
                improvements[r['strategy']] = {
                    'burned_reduction_pct': burned_improvement,
                    'time_reduction_pct': time_improvement,
                    'distance_ratio': r['total_distance'] / max(baseline['total_distance'], 1)
                }
        
        return {
            'baseline': baseline,
            'best_overall': best,
            'fastest_containment': fastest,
            'improvements': improvements,
            'all_results': results
        }