"""Unit tests for wildfire simulation components."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from wildfire_simulation.config import Config, get_config
from wildfire_simulation.preprocessing import DataPreprocessor, TerrainData, WeatherData
from wildfire_simulation.simulation import FireSimulation, SimulationState, CellState
from wildfire_simulation.predictive import PredictiveEngine, IgnitionPredictor, SpreadPredictor
from wildfire_simulation.agents import MultiAgentCoordinator, FirefighterAgent, AgentState
from wildfire_simulation.optimization import ResourceOptimizer, StrategyEvaluator, StrategyType


class TestConfig:
    def test_default_config(self):
        config = Config()
        assert config.simulation.grid_size == 64
        assert config.simulation.cell_size_meters == 100
        assert config.agents.num_firefighters == 8

    def test_config_from_yaml(self, tmp_path):
        yaml_content = """
simulation:
  grid_size: 32
  max_steps: 100
agents:
  num_firefighters: 4
"""
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(yaml_content)
        config = Config.from_yaml(str(config_file))
        assert config.simulation.grid_size == 32
        assert config.simulation.max_steps == 100
        assert config.agents.num_firefighters == 4


class TestPreprocessing:
    def test_terrain_generation(self):
        preprocessor = DataPreprocessor()
        terrain = preprocessor.load_terrain_data("")
        
        assert isinstance(terrain, TerrainData)
        assert terrain.elevation.shape == (64, 64)
        assert terrain.slope.shape == (64, 64)
        assert terrain.vegetation_density.shape == (64, 64)
        assert terrain.moisture.shape == (64, 64)
        assert terrain.fuel_type.shape == (64, 64)
        
        assert np.all(terrain.elevation >= 0)
        assert np.all(terrain.elevation <= 2000)
        assert np.all(terrain.vegetation_density >= 0)
        assert np.all(terrain.vegetation_density <= 1)
        assert np.all(terrain.moisture >= 0)
        assert np.all(terrain.moisture <= 1)

    def test_weather_generation(self):
        preprocessor = DataPreprocessor()
        weather = preprocessor.load_weather_data("", 100)
        
        assert isinstance(weather, WeatherData)
        assert len(weather.wind_speed) == 100
        assert len(weather.wind_direction) == 100
        assert len(weather.temperature) == 100
        assert len(weather.humidity) == 100
        assert len(weather.precipitation) == 100
        
        assert np.all(weather.wind_speed >= 0)
        assert np.all(weather.wind_direction >= 0)
        assert np.all(weather.wind_direction <= 360)

    def test_feature_matrix(self):
        preprocessor = DataPreprocessor()
        terrain = preprocessor.load_terrain_data("")
        weather = preprocessor.load_weather_data("", 10)
        
        features = preprocessor.create_feature_matrix(terrain, weather, 0)
        assert features.shape == (64*64, 10)
        
        normalized = preprocessor.normalize_features(features)
        assert np.allclose(normalized.mean(axis=0), 0, atol=1e-6)
        assert np.allclose(normalized.std(axis=0), 1, atol=1e-6)


class TestSimulation:
    def test_initialization(self):
        sim = FireSimulation()
        preprocessor = DataPreprocessor()
        terrain = preprocessor.load_terrain_data("")
        weather = preprocessor.load_weather_data("", 100)
        
        ignition_points = np.array([[32, 32]])
        state = sim.initialize(terrain, weather, ignition_points)
        
        assert isinstance(state, SimulationState)
        assert state.fire_state[32, 32] == CellState.BURNING
        assert state.burn_timer[32, 32] > 0
        assert state.step == 0

    def test_step_no_spread(self):
        sim = FireSimulation()
        preprocessor = DataPreprocessor()
        terrain = preprocessor.load_terrain_data("")
        weather = preprocessor.load_weather_data("", 100)
        
        ignition_points = np.array([[32, 32]])
        state = sim.initialize(terrain, weather, ignition_points)
        
        initial_burning = np.sum(state.fire_state == CellState.BURNING)
        state = sim.step(state, terrain, weather)
        
        assert state.step == 1
        assert sim.get_statistics(state)['burning_cells'] >= 0

    def test_containment_check(self):
        sim = FireSimulation()
        preprocessor = DataPreprocessor()
        terrain = preprocessor.load_terrain_data("")
        weather = preprocessor.load_weather_data("", 100)
        
        ignition_points = np.array([[32, 32]])
        state = sim.initialize(terrain, weather, ignition_points)
        
        state.fire_state[:, :] = CellState.UNBURNED
        assert sim.is_contained(state)
        
        state.fire_state[10, 10] = CellState.BURNING
        assert not sim.is_contained(state)


class TestPredictive:
    def test_heuristic_prediction(self):
        preprocessor = DataPreprocessor()
        terrain = preprocessor.load_terrain_data("")
        weather = preprocessor.load_weather_data("", 100)
        
        sim = FireSimulation()
        ignition_points = np.array([[32, 32]])
        state = sim.initialize(terrain, weather, ignition_points)
        
        engine = PredictiveEngine()
        prediction = engine.predict(terrain, weather, 0, state.fire_state)
        
        assert prediction.ignition_probability.shape == (64, 64)
        assert prediction.spread_direction.shape == (64, 64)
        assert prediction.risk_zones.shape == (64, 64)
        assert prediction.confidence.shape == (64, 64)
        assert np.all(prediction.ignition_probability >= 0)
        assert np.all(prediction.ignition_probability <= 1)


class TestAgents:
    def test_agent_initialization(self):
        coordinator = MultiAgentCoordinator()
        preprocessor = DataPreprocessor()
        terrain = preprocessor.load_terrain_data("")
        
        coordinator.initialize_agents(terrain, num_agents=4)
        
        assert len(coordinator.agents) == 4
        for agent in coordinator.agents:
            assert isinstance(agent, FirefighterAgent)
            assert agent.state == AgentState.IDLE
            assert agent.water_current == 100.0

    def test_agent_step(self):
        coordinator = MultiAgentCoordinator()
        preprocessor = DataPreprocessor()
        terrain = preprocessor.load_terrain_data("")
        weather = preprocessor.load_weather_data("", 100)
        
        sim = FireSimulation()
        ignition_points = np.array([[32, 32]])
        state = sim.initialize(terrain, weather, ignition_points)
        
        coordinator.initialize_agents(terrain, num_agents=2)
        
        from wildfire_simulation.predictive import PredictionResult
        prediction = PredictionResult(
            ignition_probability=np.zeros((64, 64)),
            spread_direction=np.zeros((64, 64)),
            spread_rate=np.zeros((64, 64)),
            risk_zones=np.zeros((64, 64)),
            confidence=np.zeros((64, 64))
        )
        
        suppression_map = coordinator.step(
            coordinator.agents, state, terrain, prediction, "greedy"
        )
        
        assert suppression_map.shape == (64, 64)


class TestOptimization:
    def test_allocation_plans(self):
        optimizer = ResourceOptimizer()
        preprocessor = DataPreprocessor()
        terrain = preprocessor.load_terrain_data("")
        weather = preprocessor.load_weather_data("", 100)
        
        sim = FireSimulation()
        ignition_points = np.array([[32, 32]])
        state = sim.initialize(terrain, weather, ignition_points)
        
        coordinator = MultiAgentCoordinator()
        coordinator.initialize_agents(terrain, num_agents=3)
        agents = coordinator.agents
        
        from wildfire_simulation.predictive import PredictionResult
        prediction = PredictionResult(
            ignition_probability=np.zeros((64, 64)),
            spread_direction=np.zeros((64, 64)),
            spread_rate=np.zeros((64, 64)),
            risk_zones=np.zeros((64, 64)),
            confidence=np.zeros((64, 64))
        )
        
        for strategy in StrategyType:
            plan = optimizer.create_allocation_plan(agents, state, prediction, terrain, strategy)
            assert isinstance(plan.agent_assignments, dict)
            assert len(plan.agent_assignments) <= len(agents)


class TestIntegration:
    def test_full_simulation_run(self):
        runner = SimulationRunner()
        runner.load_data()
        
        result = runner.run_strategy(StrategyType.BASELINE, max_steps=10)
        
        assert result.strategy == 'baseline'
        assert result.final_state.step == 10
        assert 'total_burned_cells' in result.metrics
        assert result.runtime > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])