"""Configuration management for wildfire simulation."""

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Any, Optional


@dataclass
class SimulationConfig:
    grid_size: int = 64
    cell_size_meters: int = 100
    time_step_minutes: int = 10
    max_steps: int = 500
    ignition_threshold: float = 0.3
    burn_duration_steps: int = 30


@dataclass
class TerrainConfig:
    elevation_range: tuple = (0, 2000)
    slope_weight: float = 0.3
    vegetation_density_range: tuple = (0.0, 1.0)
    moisture_range: tuple = (0.0, 1.0)


@dataclass
class WeatherConfig:
    wind_speed_range: tuple = (0, 30)
    wind_direction_range: tuple = (0, 360)
    temperature_range: tuple = (-10, 45)
    humidity_range: tuple = (0, 100)


@dataclass
class FirePhysicsConfig:
    base_spread_rate: float = 0.05
    slope_factor: float = 1.5
    wind_factor: float = 2.0
    vegetation_factor: float = 1.8
    moisture_damping: float = 0.7


@dataclass
class AgentConfig:
    num_firefighters: int = 8
    max_speed: float = 3.0
    suppression_radius: int = 2
    suppression_strength: float = 0.8
    cooldown_steps: int = 5
    refill_time: int = 10


@dataclass
class OptimizationConfig:
    risk_weight: float = 0.4
    distance_weight: float = 0.3
    resource_weight: float = 0.3
    planning_horizon: int = 20


@dataclass
class VisualizationConfig:
    update_interval: int = 100
    color_scheme: str = "fire"
    show_predictions: bool = True
    show_agents: bool = True


@dataclass
class Config:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    fire_physics: FirePhysicsConfig = field(default_factory=FirePhysicsConfig)
    agents: AgentConfig = field(default_factory=AgentConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(
            simulation=SimulationConfig(**data.get("simulation", {})),
            terrain=TerrainConfig(**data.get("terrain", {})),
            weather=WeatherConfig(**data.get("weather", {})),
            fire_physics=FirePhysicsConfig(**data.get("fire_physics", {})),
            agents=AgentConfig(**data.get("agents", {})),
            optimization=OptimizationConfig(**data.get("optimization", {})),
            visualization=VisualizationConfig(**data.get("visualization", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "simulation": self.simulation.__dict__,
            "terrain": self.terrain.__dict__,
            "weather": self.weather.__dict__,
            "fire_physics": self.fire_physics.__dict__,
            "agents": self.agents.__dict__,
            "optimization": self.optimization.__dict__,
            "visualization": self.visualization.__dict__,
        }


_default_config: Optional[Config] = None


def get_config(config_path: Optional[str] = None) -> Config:
    global _default_config
    if _default_config is None:
        if config_path and Path(config_path).exists():
            _default_config = Config.from_yaml(config_path)
        else:
            _default_config = Config()
    return _default_config