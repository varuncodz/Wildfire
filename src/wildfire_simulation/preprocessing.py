"""Data preprocessing and integration pipeline for wildfire simulation."""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
import warnings

from .config import get_config, TerrainConfig, WeatherConfig


@dataclass
class TerrainData:
    elevation: np.ndarray
    slope: np.ndarray
    aspect: np.ndarray
    vegetation_density: np.ndarray
    moisture: np.ndarray
    fuel_type: np.ndarray


@dataclass
class WeatherData:
    wind_speed: np.ndarray
    wind_direction: np.ndarray
    temperature: np.ndarray
    humidity: np.ndarray
    precipitation: np.ndarray


@dataclass
class FireData:
    ignition_points: np.ndarray
    fire_perimeter: np.ndarray
    burn_history: np.ndarray


class DataPreprocessor:
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.grid_size = self.config.simulation.grid_size

    def load_terrain_data(self, data_dir: str) -> TerrainData:
        path = Path(data_dir)
        elevation = self._load_or_generate(path / "elevation.npy", self._generate_elevation)
        slope, aspect = self._compute_slope_aspect(elevation)
        vegetation = self._load_or_generate(path / "vegetation.npy", self._generate_vegetation)
        moisture = self._load_or_generate(path / "moisture.npy", self._generate_moisture)
        fuel_type = self._load_or_generate(path / "fuel_type.npy", self._generate_fuel_type)
        return TerrainData(elevation, slope, aspect, vegetation, moisture, fuel_type)

    def load_weather_data(self, data_dir: str, num_steps: int) -> WeatherData:
        path = Path(data_dir)
        wind_speed = self._load_or_generate_timeseries(path / "wind_speed.npy", num_steps, self._generate_wind_speed)
        wind_direction = self._load_or_generate_timeseries(path / "wind_direction.npy", num_steps, self._generate_wind_direction)
        temperature = self._load_or_generate_timeseries(path / "temperature.npy", num_steps, self._generate_temperature)
        humidity = self._load_or_generate_timeseries(path / "humidity.npy", num_steps, self._generate_humidity)
        precipitation = self._load_or_generate_timeseries(path / "precipitation.npy", num_steps, self._generate_precipitation)
        return WeatherData(wind_speed, wind_direction, temperature, humidity, precipitation)

    def load_fire_data(self, data_dir: str) -> FireData:
        path = Path(data_dir)
        ignition_points = self._load_or_generate(path / "ignition_points.npy", self._generate_ignition_points)
        fire_perimeter = self._load_or_generate(path / "fire_perimeter.npy", self._generate_fire_perimeter)
        burn_history = self._load_or_generate(path / "burn_history.npy", self._generate_burn_history)
        return FireData(ignition_points, fire_perimeter, burn_history)

    def _load_or_generate(self, filepath: Path, generator_func) -> np.ndarray:
        if filepath.exists():
            try:
                return np.load(filepath)
            except Exception as e:
                warnings.warn(f"Failed to load {filepath}: {e}. Generating synthetic data.")
        return generator_func()

    def _load_or_generate_timeseries(self, filepath: Path, num_steps: int, generator_func) -> np.ndarray:
        if filepath.exists():
            try:
                data = np.load(filepath)
                if data.shape[0] >= num_steps:
                    return data[:num_steps]
            except Exception as e:
                warnings.warn(f"Failed to load {filepath}: {e}. Generating synthetic data.")
        return generator_func(num_steps)

    def _generate_elevation(self) -> np.ndarray:
        np.random.seed(42)
        base = np.random.rand(self.grid_size, self.grid_size) * 500
        hills = np.zeros_like(base)
        for _ in range(5):
            cx, cy = np.random.randint(10, self.grid_size-10, 2)
            h = np.random.rand() * 1000 + 500
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    dist = np.sqrt((i-cx)**2 + (j-cy)**2)
                    hills[i, j] += h * np.exp(-dist / 15)
        elevation = base + hills
        min_elev, max_elev = self.config.terrain.elevation_range
        return np.clip(elevation, min_elev, max_elev)

    def _compute_slope_aspect(self, elevation: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dz_dy, dz_dx = np.gradient(elevation)
        slope = np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))
        aspect = np.arctan2(-dz_dx, dz_dy)
        return slope, aspect

    def _generate_vegetation(self) -> np.ndarray:
        np.random.seed(123)
        veg = np.random.rand(self.grid_size, self.grid_size)
        veg = self._apply_spatial_autocorrelation(veg, correlation_length=8)
        min_veg, max_veg = self.config.terrain.vegetation_density_range
        return np.clip(veg, min_veg, max_veg)

    def _generate_moisture(self) -> np.ndarray:
        np.random.seed(456)
        moisture = np.random.rand(self.grid_size, self.grid_size) * 0.5 + 0.2
        moisture = self._apply_spatial_autocorrelation(moisture, correlation_length=10)
        min_m, max_m = self.config.terrain.moisture_range
        return np.clip(moisture, min_m, max_m)

    def _generate_fuel_type(self) -> np.ndarray:
        np.random.seed(789)
        fuel = np.random.randint(1, 5, size=(self.grid_size, self.grid_size))
        return self._apply_spatial_autocorrelation(fuel.astype(float), correlation_length=6).astype(int)

    def _generate_wind_speed(self, num_steps: int) -> np.ndarray:
        np.random.seed(999)
        base_speed = np.random.uniform(5, 15, num_steps)
        gusts = np.random.exponential(3, num_steps)
        wind = base_speed + gusts
        min_ws, max_ws = self.config.weather.wind_speed_range
        return np.clip(wind, min_ws, max_ws)

    def _generate_wind_direction(self, num_steps: int) -> np.ndarray:
        np.random.seed(111)
        base_dir = np.random.uniform(0, 360, num_steps)
        variation = np.random.normal(0, 15, num_steps)
        wind_dir = (base_dir + variation) % 360
        return wind_dir

    def _generate_temperature(self, num_steps: int) -> np.ndarray:
        np.random.seed(222)
        daily_cycle = 10 * np.sin(2 * np.pi * np.arange(num_steps) / (24 * 6))
        base_temp = 25 + daily_cycle + np.random.normal(0, 3, num_steps)
        min_t, max_t = self.config.weather.temperature_range
        return np.clip(base_temp, min_t, max_t)

    def _generate_humidity(self, num_steps: int) -> np.ndarray:
        np.random.seed(333)
        daily_cycle = -15 * np.sin(2 * np.pi * np.arange(num_steps) / (24 * 6))
        base_hum = 60 + daily_cycle + np.random.normal(0, 10, num_steps)
        min_h, max_h = self.config.weather.humidity_range
        return np.clip(base_hum, min_h, max_h)

    def _generate_precipitation(self, num_steps: int) -> np.ndarray:
        np.random.seed(444)
        precip = np.zeros(num_steps)
        storm_events = np.random.poisson(0.02, num_steps)
        precip[storm_events > 0] = np.random.exponential(5, storm_events.sum())
        return precip

    def _generate_ignition_points(self) -> np.ndarray:
        np.random.seed(555)
        num_ignitions = np.random.randint(1, 4)
        points = np.random.randint(5, self.grid_size-5, size=(num_ignitions, 2))
        return points

    def _generate_fire_perimeter(self) -> np.ndarray:
        return np.zeros((self.grid_size, self.grid_size), dtype=bool)

    def _generate_burn_history(self) -> np.ndarray:
        return np.zeros((self.grid_size, self.grid_size), dtype=int)

    def _apply_spatial_autocorrelation(self, field: np.ndarray, correlation_length: float) -> np.ndarray:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(field, sigma=correlation_length)

    def create_feature_matrix(self, terrain: TerrainData, weather: WeatherData, step: int) -> np.ndarray:
        features = []
        features.append(terrain.elevation.flatten())
        features.append(terrain.slope.flatten())
        features.append(terrain.aspect.flatten())
        features.append(terrain.vegetation_density.flatten())
        features.append(terrain.moisture.flatten())
        features.append(terrain.fuel_type.flatten())
        features.append(np.full(self.grid_size * self.grid_size, weather.wind_speed[step]))
        features.append(np.full(self.grid_size * self.grid_size, weather.wind_direction[step]))
        features.append(np.full(self.grid_size * self.grid_size, weather.temperature[step]))
        features.append(np.full(self.grid_size * self.grid_size, weather.humidity[step]))
        return np.column_stack(features)

    def normalize_features(self, features: np.ndarray) -> np.ndarray:
        mean = features.mean(axis=0)
        std = features.std(axis=0) + 1e-8
        return (features - mean) / std