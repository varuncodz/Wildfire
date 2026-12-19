"""Multi-agent coordination for firefighting units."""

import numpy as np
from typing import List, Tuple, Dict, Optional, Set
from dataclasses import dataclass, field
from enum import IntEnum
import heapq
from collections import deque

from .config import get_config, AgentConfig
from .simulation import SimulationState, CellState
from .predictive import PredictionResult


class AgentState(IntEnum):
    IDLE = 0
    MOVING = 1
    SUPPRESSING = 2
    REFILLING = 3
    COOLDOWN = 4


@dataclass
class FirefighterAgent:
    id: int
    position: np.ndarray
    state: AgentState = AgentState.IDLE
    target: Optional[np.ndarray] = None
    path: List[Tuple[int, int]] = field(default_factory=list)
    water_capacity: float = 100.0
    water_current: float = 100.0
    cooldown_timer: int = 0
    refill_timer: int = 0
    total_distance: float = 0.0
    total_suppressed: int = 0
    suppression_actions: int = 0


class PathFinder:
    def __init__(self, grid_size: int, terrain_data):
        self.grid_size = grid_size
        self.terrain = terrain_data
        self.directions = np.array([
            [-1, -1], [-1, 0], [-1, 1],
            [0, -1],          [0, 1],
            [1, -1],  [1, 0],  [1, 1]
        ])

    def find_path(self, start: Tuple[int, int], goal: Tuple[int, int], 
                  fire_state: np.ndarray, avoid_fire: bool = True) -> List[Tuple[int, int]]:
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self._heuristic(start, goal)}

        while open_set:
            _, current = heapq.heappop(open_set)
            
            if current == goal:
                return self._reconstruct_path(came_from, current)

            for dx, dy in self.directions:
                neighbor = (current[0] + dx, current[1] + dy)
                if not (0 <= neighbor[0] < self.grid_size and 0 <= neighbor[1] < self.grid_size):
                    continue
                
                if avoid_fire and fire_state[neighbor] in [CellState.BURNING, CellState.SUPPRESSED]:
                    continue
                
                terrain_cost = self._get_terrain_cost(neighbor)
                fire_penalty = 100 if fire_state[neighbor] == CellState.BURNING else 0
                tentative_g = g_score[current] + terrain_cost + fire_penalty
                
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self._heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        return []

    def _heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

    def _get_terrain_cost(self, pos: Tuple[int, int]) -> float:
        slope = self.terrain.slope[pos]
        veg = self.terrain.vegetation_density[pos]
        return 1.0 + 2.0 * np.sin(slope) + veg

    def _reconstruct_path(self, came_from: Dict, current: Tuple[int, int]) -> List[Tuple[int, int]]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        return path[::-1]


class MultiAgentCoordinator:
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.agent_config: AgentConfig = self.config.agents
        self.agents: List[FirefighterAgent] = []
        self.pathfinder: Optional[PathFinder] = None
        self.step_count = 0

    def initialize_agents(self, terrain_data, num_agents: Optional[int] = None,
                         initial_positions: Optional[List[Tuple[int, int]]] = None):
        self.pathfinder = PathFinder(self.config.simulation.grid_size, terrain_data)
        n = num_agents or self.agent_config.num_firefighters
        self.agents = []
        
        if initial_positions:
            positions = initial_positions[:n]
        else:
            positions = self._generate_initial_positions(n, terrain_data)
        
        for i, pos in enumerate(positions):
            agent = FirefighterAgent(
                id=i,
                position=np.array(pos, dtype=float),
                water_capacity=100.0,
                water_current=100.0
            )
            self.agents.append(agent)

    def _generate_initial_positions(self, n: int, terrain_data) -> List[Tuple[int, int]]:
        grid_size = self.config.simulation.grid_size
        positions = []
        edges = []
        for i in range(grid_size):
            edges.append((0, i))
            edges.append((grid_size-1, i))
            edges.append((i, 0))
            edges.append((i, grid_size-1))
        
        np.random.shuffle(edges)
        for pos in edges:
            if len(positions) >= n:
                break
            if terrain_data.vegetation_density[pos] < 0.3:
                positions.append(pos)
        
        while len(positions) < n:
            pos = (np.random.randint(0, grid_size), np.random.randint(0, grid_size))
            if pos not in positions:
                positions.append(pos)
        
        return positions[:n]

    def step(self, agents: List[FirefighterAgent], sim_state: SimulationState, 
             terrain_data, prediction: PredictionResult, 
             strategy: str = "optimized") -> np.ndarray:
        self.step_count += 1
        grid_size = self.config.simulation.grid_size
        suppression_map = np.zeros((grid_size, grid_size))
        
        for agent in agents:
            self._update_agent_state(agent, sim_state, terrain_data, prediction, strategy)
            self._execute_agent_action(agent, sim_state, suppression_map, terrain_data)
        
        return suppression_map

    def _update_agent_state(self, agent: FirefighterAgent, sim_state: SimulationState,
                           terrain_data, prediction: PredictionResult, strategy: str):
        if agent.state == AgentState.COOLDOWN:
            agent.cooldown_timer -= 1
            if agent.cooldown_timer <= 0:
                agent.state = AgentState.IDLE
            return
        
        if agent.state == AgentState.REFILLING:
            agent.refill_timer -= 1
            agent.water_current = min(agent.water_capacity, agent.water_current + 20)
            if agent.refill_timer <= 0:
                agent.state = AgentState.IDLE
            return
        
        if agent.water_current <= 10:
            self._send_to_refill(agent, terrain_data)
            return
        
        if agent.state == AgentState.IDLE:
            target = self._select_target(agent, sim_state, prediction, strategy)
            if target is not None:
                agent.target = np.array(target)
                path = self.pathfinder.find_path(
                    tuple(agent.position.astype(int)), target, sim_state.fire_state
                )
                if path:
                    agent.path = path[1:]
                    agent.state = AgentState.MOVING
                else:
                    agent.state = AgentState.IDLE
        
        elif agent.state == AgentState.MOVING:
            if agent.path:
                next_pos = agent.path[0]
                dist = np.linalg.norm(agent.position - np.array(next_pos))
                agent.total_distance += dist
                agent.position = np.array(next_pos, dtype=float)
                agent.path.pop(0)
                
                if not agent.path or tuple(agent.position.astype(int)) == tuple(agent.target):
                    agent.state = AgentState.SUPPRESSING
            else:
                agent.state = AgentState.IDLE

    def _select_target(self, agent: FirefighterAgent, sim_state: SimulationState,
                      prediction: PredictionResult, strategy: str) -> Optional[Tuple[int, int]]:
        if strategy == "greedy":
            return self._greedy_target(agent, sim_state, prediction)
        elif strategy == "optimized":
            return self._optimized_target(agent, sim_state, prediction)
        elif strategy == "perimeter":
            return self._perimeter_target(agent, sim_state)
        return None

    def _greedy_target(self, agent: FirefighterAgent, sim_state: SimulationState,
                      prediction: PredictionResult) -> Optional[Tuple[int, int]]:
        burning = np.argwhere(sim_state.fire_state == CellState.BURNING)
        if len(burning) == 0:
            return None
        
        min_dist = float('inf')
        best_target = None
        for bx, by in burning:
            dist = np.linalg.norm(agent.position - [bx, by])
            if dist < min_dist:
                min_dist = dist
                best_target = (bx, by)
        return best_target

    def _optimized_target(self, agent: FirefighterAgent, sim_state: SimulationState,
                         prediction: PredictionResult) -> Optional[Tuple[int, int]]:
        risk_zones = prediction.risk_zones
        fire_front = sim_state.fire_front
        
        candidates = []
        
        if len(fire_front) > 0:
            for fx, fy in fire_front:
                risk = risk_zones[fx, fy]
                dist = np.linalg.norm(agent.position - [fx, fy])
                score = risk * 10 - dist * 0.5
                candidates.append((score, (fx, fy)))
        
        high_risk = np.argwhere(risk_zones > 0.7)
        for rx, ry in high_risk[:20]:
            if sim_state.fire_state[rx, ry] == CellState.UNBURNED:
                dist = np.linalg.norm(agent.position - [rx, ry])
                score = risk_zones[rx, ry] * 8 - dist * 0.3
                candidates.append((score, (rx, ry)))
        
        if candidates:
            candidates.sort(key=lambda x: -x[0])
            return candidates[0][1]
        return None

    def _perimeter_target(self, agent: FirefighterAgent, sim_state: SimulationState) -> Optional[Tuple[int, int]]:
        fire_front = sim_state.fire_front
        if len(fire_front) == 0:
            return None
        
        best_target = None
        min_dist = float('inf')
        for fx, fy in fire_front:
            dist = np.linalg.norm(agent.position - [fx, fy])
            if dist < min_dist:
                min_dist = dist
                best_target = (fx, fy)
        return best_target

    def _send_to_refill(self, agent: FirefighterAgent, terrain_data):
        grid_size = self.config.simulation.grid_size
        refill_points = []
        for i in range(grid_size):
            for j in range(grid_size):
                if terrain_data.vegetation_density[i, j] < 0.1:
                    refill_points.append((i, j))
        
        if refill_points:
            closest = min(refill_points, key=lambda p: np.linalg.norm(agent.position - p))
            agent.target = np.array(closest)
            path = self.pathfinder.find_path(
                tuple(agent.position.astype(int)), closest, np.zeros((grid_size, grid_size))
            )
            if path:
                agent.path = path[1:]
                agent.state = AgentState.MOVING
                agent.refill_timer = self.agent_config.refill_time
                agent.state = AgentState.REFILLING

    def _execute_agent_action(self, agent: FirefighterAgent, sim_state: SimulationState,
                             suppression_map: np.ndarray, terrain_data):
        if agent.state != AgentState.SUPPRESSING:
            return
        
        pos = tuple(agent.position.astype(int))
        radius = self.agent_config.suppression_radius
        grid_size = self.config.simulation.grid_size
        
        suppressed_count = 0
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                nx, ny = pos[0] + dx, pos[1] + dy
                if 0 <= nx < grid_size and 0 <= ny < grid_size:
                    if sim_state.fire_state[nx, ny] in [CellState.BURNING, CellState.SUPPRESSED]:
                        dist = np.sqrt(dx*dx + dy*dy)
                        if dist <= radius:
                            strength = self.agent_config.suppression_strength * (1 - dist / (radius + 1))
                            suppression_map[nx, ny] = max(suppression_map[nx, ny], strength)
                            if sim_state.fire_state[nx, ny] == CellState.BURNING:
                                suppressed_count += 1
        
        agent.water_current -= 5 * (suppressed_count + 1)
        agent.total_suppressed += suppressed_count
        agent.suppression_actions += 1
        
        agent.state = AgentState.COOLDOWN
        agent.cooldown_timer = self.agent_config.cooldown_steps

    def get_agent_stats(self, agents: List[FirefighterAgent]) -> Dict:
        return {
            'total_distance': sum(a.total_distance for a in agents),
            'total_suppressed': sum(a.total_suppressed for a in agents),
            'total_actions': sum(a.suppression_actions for a in agents),
            'active_agents': sum(1 for a in agents if a.state != AgentState.IDLE),
            'avg_water': np.mean([a.water_current for a in agents])
        }