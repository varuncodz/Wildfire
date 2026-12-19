"""Physics-based wildfire propagation simulation engine."""

import numpy as np
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass, field
from enum import IntEnum
import warnings

from .config import get_config, FirePhysicsConfig, SimulationConfig


class CellState(IntEnum):
    UNBURNED = 0
    BURNING = 1
    BURNED = 2
    SUPPRESSED = 3


@dataclass
class SimulationState:
    grid_size: int
    fire_state: np.ndarray
    burn_timer: np.ndarray
    temperature: np.ndarray
    fuel_remaining: np.ndarray
    step: int = 0
    total_burned: int = 0
    containment_perimeter: np.ndarray = field(default_factory=lambda: np.array([]))
    fire_front: np.ndarray = field(default_factory=lambda: np.array([]))


class FireSimulation:
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.sim_config: SimulationConfig = self.config.simulation
        self.physics_config: FirePhysicsConfig = self.config.fire_physics
        self.grid_size = self.sim_config.grid_size
        self.directions = np.array([
            [-1, -1], [-1, 0], [-1, 1],
            [0, -1],          [0, 1],
            [1, -1],  [1, 0],  [1, 1]
        ])
        self.direction_weights = np.array([
            1/np.sqrt(2), 1.0, 1/np.sqrt(2),
            1.0,                     1.0,
            1/np.sqrt(2), 1.0, 1/np.sqrt(2)
        ])

    def initialize(self, terrain_data, weather_data, ignition_points: np.ndarray) -> SimulationState:
        fire_state = np.zeros((self.grid_size, self.grid_size), dtype=int)
        burn_timer = np.zeros((self.grid_size, self.grid_size), dtype=int)
        temperature = np.full((self.grid_size, self.grid_size), 20.0, dtype=float)
        fuel_remaining = terrain_data.vegetation_density.copy()

        for x, y in ignition_points:
            if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
                fire_state[x, y] = CellState.BURNING
                burn_timer[x, y] = self.sim_config.burn_duration_steps
                temperature[x, y] = 800.0
                fuel_remaining[x, y] = 0.0

        return SimulationState(
            grid_size=self.grid_size,
            fire_state=fire_state,
            burn_timer=burn_timer,
            temperature=temperature,
            fuel_remaining=fuel_remaining,
            step=0
        )

    def step(self, state: SimulationState, terrain_data, weather_data, 
             suppression_map: Optional[np.ndarray] = None) -> SimulationState:
        new_fire_state = state.fire_state.copy()
        new_burn_timer = state.burn_timer.copy()
        new_temperature = state.temperature.copy()
        new_fuel = state.fuel_remaining.copy()

        burning_cells = np.argwhere(state.fire_state == CellState.BURNING)
        
        spread_probabilities = self._compute_spread_probabilities(
            state, terrain_data, weather_data, suppression_map
        )

        new_ignitions = []
        for x, y in burning_cells:
            new_burn_timer[x, y] -= 1
            new_temperature[x, y] = max(200, new_temperature[x, y] - 50)
            new_fuel[x, y] = max(0, new_fuel[x, y] - 0.05)

            if new_burn_timer[x, y] <= 0:
                new_fire_state[x, y] = CellState.BURNED
                state.total_burned += 1

            for idx, (dx, dy) in enumerate(self.directions):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    if state.fire_state[nx, ny] == CellState.UNBURNED:
                        prob = spread_probabilities[nx, ny] * self.direction_weights[idx]
                        if np.random.random() < prob:
                            new_ignitions.append((nx, ny, prob))

        for nx, ny, prob in new_ignitions:
            if new_fire_state[nx, ny] == CellState.UNBURNED:
                new_fire_state[nx, ny] = CellState.BURNING
                new_burn_timer[nx, ny] = self.sim_config.burn_duration_steps
                new_temperature[nx, ny] = 600.0 + 200 * prob
                new_fuel[nx, ny] *= 0.5

        if suppression_map is not None:
            suppressed = (suppression_map > 0) & (new_fire_state == CellState.BURNING)
            new_fire_state[suppressed] = CellState.SUPPRESSED
            new_burn_timer[suppressed] = 0
            new_temperature[suppressed] = 100.0

        state.step += 1
        state.fire_state = new_fire_state
        state.burn_timer = new_burn_timer
        state.temperature = new_temperature
        state.fuel_remaining = new_fuel

        self._update_fire_front(state)
        return state

    def _compute_spread_probabilities(self, state: SimulationState, terrain_data, 
                                       weather_data, suppression_map: Optional[np.ndarray]) -> np.ndarray:
        prob = np.zeros((self.grid_size, self.grid_size))
        burning = state.fire_state == CellState.BURNING
        
        if not burning.any():
            return prob

        wind_speed = weather_data.wind_speed[min(state.step, len(weather_data.wind_speed)-1)]
        wind_dir = weather_data.wind_direction[min(state.step, len(weather_data.wind_direction)-1)]
        wind_rad = np.deg2rad(wind_dir)
        wind_vector = np.array([np.cos(wind_rad), np.sin(wind_rad)])

        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if state.fire_state[x, y] == CellState.UNBURNED and state.fuel_remaining[x, y] > 0.05:
                    max_prob = 0.0
                    for idx, (dx, dy) in enumerate(self.directions):
                        bx, by = x - dx, y - dy
                        if 0 <= bx < self.grid_size and 0 <= by < self.grid_size:
                            if state.fire_state[bx, by] == CellState.BURNING:
                                direction_vector = np.array([dx, dy]) / np.sqrt(dx*dx + dy*dy)
                                wind_alignment = np.dot(direction_vector, wind_vector)
                                wind_effect = 1.0 + self.physics_config.wind_factor * max(0, wind_alignment) * (wind_speed / 20.0)
                                
                                slope = terrain_data.slope[x, y]
                                slope_effect = 1.0 + self.physics_config.slope_factor * np.sin(slope)
                                
                                veg_effect = self.physics_config.vegetation_factor * terrain_data.vegetation_density[x, y]
                                
                                moisture_effect = 1.0 - self.physics_config.moisture_damping * terrain_data.moisture[x, y]
                                
                                fuel_effect = state.fuel_remaining[x, y]
                                
                                cell_prob = (self.physics_config.base_spread_rate * 
                                           wind_effect * slope_effect * veg_effect * 
                                           moisture_effect * fuel_effect * 
                                           self.direction_weights[idx])
                                max_prob = max(max_prob, cell_prob)
                    prob[x, y] = min(max_prob, 0.95)

        if suppression_map is not None:
            prob *= (1.0 - suppression_map * 0.9)

        return prob

    def _update_fire_front(self, state: SimulationState):
        burning = state.fire_state == CellState.BURNING
        front = []
        for x, y in np.argwhere(burning):
            for dx, dy in self.directions:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    if state.fire_state[nx, ny] == CellState.UNBURNED:
                        front.append([x, y])
                        break
        state.fire_front = np.array(front) if front else np.array([])

    def get_statistics(self, state: SimulationState) -> Dict:
        burning = np.sum(state.fire_state == CellState.BURNING)
        burned = np.sum(state.fire_state == CellState.BURNED)
        suppressed = np.sum(state.fire_state == CellState.SUPPRESSED)
        unburned = np.sum(state.fire_state == CellState.UNBURNED)
        return {
            "step": state.step,
            "burning_cells": int(burning),
            "burned_cells": int(burned),
            "suppressed_cells": int(suppressed),
            "unburned_cells": int(unburned),
            "total_burned": state.total_burned,
            "burn_percentage": burned / (self.grid_size * self.grid_size) * 100,
            "containment_percentage": (burned + suppressed) / (burning + burned + suppressed + 1e-8) * 100 if (burning + burned + suppressed) > 0 else 100
        }

    def is_contained(self, state: SimulationState) -> bool:
        return np.sum(state.fire_state == CellState.BURNING) == 0

    def is_complete(self, state: SimulationState) -> bool:
        return state.step >= self.sim_config.max_steps or self.is_contained(state)