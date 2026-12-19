"""Predictive AI models for wildfire ignition probability and propagation forecasting."""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from pathlib import Path
import joblib
import warnings

from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, mean_squared_error, accuracy_score

from .config import get_config
from .preprocessing import DataPreprocessor, TerrainData, WeatherData


@dataclass
class PredictionResult:
    ignition_probability: np.ndarray
    spread_direction: np.ndarray
    spread_rate: np.ndarray
    risk_zones: np.ndarray
    confidence: np.ndarray


class IgnitionPredictor:
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = [
            'elevation', 'slope', 'aspect', 'vegetation_density', 'moisture', 'fuel_type',
            'wind_speed', 'wind_direction', 'temperature', 'humidity'
        ]

    def prepare_training_data(self, terrain: TerrainData, weather: WeatherData, 
                              historical_ignitions: np.ndarray, num_samples: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        grid_size = terrain.elevation.shape[0]
        features = []
        labels = []
        
        for _ in range(num_samples):
            step = np.random.randint(0, len(weather.wind_speed))
            x = np.random.randint(0, grid_size)
            y = np.random.randint(0, grid_size)
            
            feat = np.array([
                terrain.elevation[x, y],
                terrain.slope[x, y],
                terrain.aspect[x, y],
                terrain.vegetation_density[x, y],
                terrain.moisture[x, y],
                terrain.fuel_type[x, y],
                weather.wind_speed[step],
                weather.wind_direction[step],
                weather.temperature[step],
                weather.humidity[step]
            ])
            features.append(feat)
            
            is_ignition = any((historical_ignitions[:, 0] == x) & (historical_ignitions[:, 1] == y))
            labels.append(1.0 if is_ignition else 0.0)
        
        return np.array(features), np.array(labels)

    def train(self, terrain: TerrainData, weather: WeatherData, 
              historical_ignitions: np.ndarray, model_type: str = "rf") -> Dict:
        X, y = self.prepare_training_data(terrain, weather, historical_ignitions)
        X_scaled = self.scaler.fit_transform(X)
        
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
        
        if model_type == "rf":
            self.model = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
        elif model_type == "gb":
            self.model = GradientBoostingRegressor(n_estimators=200, max_depth=8, random_state=42)
        elif model_type == "mlp":
            self.model = MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=500, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1] if hasattr(self.model, 'predict_proba') else y_pred
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'auc': roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.5
        }
        return metrics

    def predict(self, terrain: TerrainData, weather: WeatherData, step: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        
        grid_size = terrain.elevation.shape[0]
        features = np.zeros((grid_size * grid_size, len(self.feature_names)))
        
        for i, name in enumerate(self.feature_names):
            if name in ['elevation', 'slope', 'aspect', 'vegetation_density', 'moisture', 'fuel_type']:
                attr = getattr(terrain, name)
                features[:, i] = attr.flatten()
            else:
                weather_attr = getattr(weather, name)
                features[:, i] = weather_attr[min(step, len(weather_attr)-1)]
        
        features_scaled = self.scaler.transform(features)
        probs = self.model.predict_proba(features_scaled)[:, 1]
        return probs.reshape(grid_size, grid_size)

    def save(self, path: str):
        joblib.dump({'model': self.model, 'scaler': self.scaler}, path)

    def load(self, path: str):
        data = joblib.load(path)
        self.model = data['model']
        self.scaler = data['scaler']


class SpreadPredictor:
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.direction_model = None
        self.rate_model = None
        self.scaler = StandardScaler()

    def prepare_spread_data(self, terrain: TerrainData, weather: WeatherData,
                           simulation_history: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        features = []
        directions = []
        rates = []
        
        grid_size = terrain.elevation.shape[0]
        for step, fire_state in enumerate(simulation_history[:-1]):
            next_state = simulation_history[step + 1]
            burning = np.argwhere(fire_state == 1)
            
            for x, y in burning:
                for dx, dy in [[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]]:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < grid_size and 0 <= ny < grid_size:
                        if fire_state[nx, ny] == 0:
                            feat = np.array([
                                terrain.elevation[nx, ny],
                                terrain.slope[nx, ny],
                                terrain.aspect[nx, ny],
                                terrain.vegetation_density[nx, ny],
                                terrain.moisture[nx, ny],
                                terrain.fuel_type[nx, ny],
                                weather.wind_speed[min(step, len(weather.wind_speed)-1)],
                                weather.wind_direction[min(step, len(weather.wind_direction)-1)],
                                weather.temperature[min(step, len(weather.temperature)-1)],
                                weather.humidity[min(step, len(weather.humidity)-1)],
                                dx, dy
                            ])
                            features.append(feat)
                            
                            spread_dir = 1.0 if next_state[nx, ny] == 1 else 0.0
                            directions.append(spread_dir)
                            
                            rate = 1.0 / (1 + np.sqrt(dx*dx + dy*dy)) if spread_dir > 0 else 0.0
                            rates.append(rate)
        
        return np.array(features), np.array(directions), np.array(rates)

    def train(self, terrain: TerrainData, weather: WeatherData, 
              simulation_history: List[np.ndarray]) -> Dict:
        X, y_dir, y_rate = self.prepare_spread_data(terrain, weather, simulation_history)
        if len(X) == 0:
            return {'direction_accuracy': 0.0, 'rate_mse': 0.0}
        
        X_scaled = self.scaler.fit_transform(X)
        X_train, X_test, y_dir_train, y_dir_test, y_rate_train, y_rate_test = train_test_split(
            X_scaled, y_dir, y_rate, test_size=0.2, random_state=42
        )
        
        self.direction_model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
        self.direction_model.fit(X_train, y_dir_train)
        
        self.rate_model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
        self.rate_model.fit(X_train, y_rate_train)
        
        dir_pred = self.direction_model.predict(X_test)
        rate_pred = self.rate_model.predict(X_test)
        
        return {
            'direction_accuracy': accuracy_score(y_dir_test, dir_pred),
            'rate_mse': mean_squared_error(y_rate_test, rate_pred)
        }

    def predict_spread(self, terrain: TerrainData, weather: WeatherData, 
                       step: int, fire_state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.direction_model is None or self.rate_model is None:
            raise RuntimeError("Models not trained. Call train() first.")
        
        grid_size = terrain.elevation.shape[0]
        spread_prob = np.zeros((grid_size, grid_size))
        spread_rate = np.zeros((grid_size, grid_size))
        
        burning = np.argwhere(fire_state == 1)
        for x, y in burning:
            for dx, dy in [[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < grid_size and 0 <= ny < grid_size:
                    if fire_state[nx, ny] == 0:
                        feat = np.array([[
                            terrain.elevation[nx, ny],
                            terrain.slope[nx, ny],
                            terrain.aspect[nx, ny],
                            terrain.vegetation_density[nx, ny],
                            terrain.moisture[nx, ny],
                            terrain.fuel_type[nx, ny],
                            weather.wind_speed[min(step, len(weather.wind_speed)-1)],
                            weather.wind_direction[min(step, len(weather.wind_direction)-1)],
                            weather.temperature[min(step, len(weather.temperature)-1)],
                            weather.humidity[min(step, len(weather.humidity)-1)],
                            dx, dy
                        ]])
                        feat_scaled = self.scaler.transform(feat)
                        prob = self.direction_model.predict_proba(feat_scaled)[0, 1]
                        rate = self.rate_model.predict(feat_scaled)[0]
                        spread_prob[nx, ny] = max(spread_prob[nx, ny], prob)
                        spread_rate[nx, ny] = max(spread_rate[nx, ny], rate)
        
        return spread_prob, spread_rate


class RiskZoneAnalyzer:
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)

    def compute_risk_zones(self, ignition_prob: np.ndarray, spread_prob: np.ndarray,
                          terrain: TerrainData, weather: WeatherData, step: int) -> np.ndarray:
        grid_size = ignition_prob.shape[0]
        risk = np.zeros((grid_size, grid_size))
        
        for x in range(grid_size):
            for y in range(grid_size):
                if terrain.vegetation_density[x, y] > 0.1:
                    base_risk = ignition_prob[x, y] * 0.4 + spread_prob[x, y] * 0.6
                    veg_factor = terrain.vegetation_density[x, y]
                    moisture_factor = 1.0 - terrain.moisture[x, y] * 0.5
                    slope_factor = 1.0 + np.sin(terrain.slope[x, y]) * 0.3
                    risk[x, y] = base_risk * veg_factor * moisture_factor * slope_factor
        
        return np.clip(risk, 0, 1)

    def identify_critical_zones(self, risk_map: np.ndarray, threshold: float = 0.7,
                               min_size: int = 4) -> List[Dict]:
        from scipy.ndimage import label
        binary = risk_map > threshold
        labeled, num_features = label(binary)
        
        zones = []
        for i in range(1, num_features + 1):
            zone_mask = labeled == i
            if np.sum(zone_mask) >= min_size:
                coords = np.argwhere(zone_mask)
                centroid = coords.mean(axis=0)
                max_risk = risk_map[zone_mask].max()
                zones.append({
                    'id': i,
                    'centroid': centroid,
                    'size': int(np.sum(zone_mask)),
                    'max_risk': float(max_risk),
                    'cells': coords
                })
        return sorted(zones, key=lambda z: z['max_risk'], reverse=True)


class PredictiveEngine:
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.ignition_predictor = IgnitionPredictor(config_path)
        self.spread_predictor = SpreadPredictor(config_path)
        self.risk_analyzer = RiskZoneAnalyzer(config_path)
        self.is_trained = False

    def train(self, terrain: TerrainData, weather: WeatherData, 
              historical_ignitions: np.ndarray, simulation_history: List[np.ndarray]) -> Dict:
        ignition_metrics = self.ignition_predictor.train(terrain, weather, historical_ignitions)
        spread_metrics = self.spread_predictor.train(terrain, weather, simulation_history)
        self.is_trained = True
        return {**ignition_metrics, **spread_metrics}

    def predict(self, terrain: TerrainData, weather: WeatherData, 
                step: int, fire_state: np.ndarray) -> PredictionResult:
        if not self.is_trained:
            warnings.warn("Predictive engine not trained. Using heuristic predictions.")
            return self._heuristic_predict(terrain, weather, step, fire_state)
        
        ignition_prob = self.ignition_predictor.predict(terrain, weather, step)
        spread_prob, spread_rate = self.spread_predictor.predict_spread(terrain, weather, step, fire_state)
        risk_zones = self.risk_analyzer.compute_risk_zones(ignition_prob, spread_prob, terrain, weather, step)
        critical_zones = self.risk_analyzer.identify_critical_zones(risk_zones)
        
        confidence = (ignition_prob + spread_prob) / 2
        
        return PredictionResult(
            ignition_probability=ignition_prob,
            spread_direction=spread_prob,
            spread_rate=spread_rate,
            risk_zones=risk_zones,
            confidence=confidence
        )

    def _heuristic_predict(self, terrain: TerrainData, weather: WeatherData,
                          step: int, fire_state: np.ndarray) -> PredictionResult:
        grid_size = terrain.elevation.shape[0]
        
        ignition_prob = (terrain.vegetation_density * (1 - terrain.moisture) * 
                        (1 + np.sin(terrain.slope) * 0.5) * 0.3)
        
        spread_prob = np.zeros((grid_size, grid_size))
        spread_rate = np.zeros((grid_size, grid_size))
        
        burning = np.argwhere(fire_state == 1)
        wind_speed = weather.wind_speed[min(step, len(weather.wind_speed)-1)]
        wind_dir = weather.wind_direction[min(step, len(weather.wind_direction)-1)]
        wind_rad = np.deg2rad(wind_dir)
        
        for x, y in burning:
            for dx, dy in [[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < grid_size and 0 <= ny < grid_size:
                    if fire_state[nx, ny] == 0:
                        dir_vec = np.array([dx, dy]) / np.sqrt(dx*dx + dy*dy)
                        wind_vec = np.array([np.cos(wind_rad), np.sin(wind_rad)])
                        alignment = max(0, np.dot(dir_vec, wind_vec))
                        prob = 0.1 * (1 + alignment * wind_speed / 10) * terrain.vegetation_density[nx, ny] * (1 - terrain.moisture[nx, ny] * 0.5)
                        spread_prob[nx, ny] = max(spread_prob[nx, ny], prob)
                        spread_rate[nx, ny] = max(spread_rate[nx, ny], prob * 0.5)
        
        risk_zones = self.risk_analyzer.compute_risk_zones(ignition_prob, spread_prob, terrain, weather, step)
        confidence = (ignition_prob + spread_prob) / 2
        
        return PredictionResult(
            ignition_probability=ignition_prob,
            spread_direction=spread_prob,
            spread_rate=spread_rate,
            risk_zones=risk_zones,
            confidence=confidence
        )

    def save_models(self, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.ignition_predictor.save(f"{path}/ignition_predictor.joblib")
        joblib.dump({
            'direction_model': self.spread_predictor.direction_model,
            'rate_model': self.spread_predictor.rate_model,
            'scaler': self.spread_predictor.scaler
        }, f"{path}/spread_predictor.joblib")

    def load_models(self, path: str):
        self.ignition_predictor.load(f"{path}/ignition_predictor.joblib")
        data = joblib.load(f"{path}/spread_predictor.joblib")
        self.spread_predictor.direction_model = data['direction_model']
        self.spread_predictor.rate_model = data['rate_model']
        self.spread_predictor.scaler = data['scaler']
        self.is_trained = True