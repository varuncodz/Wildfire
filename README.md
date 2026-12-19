# Wildfire Simulation & Containment Intelligence Platform

**OOTY HACKS 2026 | THE SUMMIT EXPEDITION - MISSION 01: THE FIRELINE**

An intelligent wildfire simulation and decision-support platform capable of modeling, predicting, and visualizing wildfire propagation across complex terrains with autonomous firefighting coordination.

## Features

- **Physics-Based Fire Simulation**: Models dynamic fire propagation considering terrain elevation, slope, vegetation density, moisture, wind direction, and weather conditions
- **Predictive AI**: Estimates wildfire ignition probabilities, propagation patterns, and vulnerable regions under changing environmental conditions
- **Multi-Agent Coordination**: Simulates and coordinates multiple firefighting units with movement constraints, operational capacity, and cooldown periods
- **Resource Optimization**: Intelligent containment strategies that prioritize high-risk regions and optimize allocation of limited firefighting resources
- **Interactive Visualization**: Real-time dashboard showing wildfire progression, predicted risk zones, firefighting unit movements, and containment operations
- **Performance Evaluation**: Quantitative comparison of baseline and optimized intervention scenarios

## Installation

```bash
cd wildfire_simulation
pip install -e .
# For development
pip install -e ".[dev]"
```

## Quick Start

### Generate Synthetic Data
```bash
python -m wildfire_simulation generate-data --output data/synthetic
```

### Run Simulation with Visualization
```bash
python -m wildfire_simulation simulate --strategy optimized --visualize
```

### Run All Strategies Comparison
```bash
python -m wildfire_simulation simulate --strategy all --output outputs/comparison
```

### Launch Interactive Dashboard
```bash
python -m wildfire_simulation dashboard
```

### Run Full Evaluation Suite
```bash
python -m wildfire_simulation evaluate --output outputs/evaluation
```

## Strategies

| Strategy | Description |
|----------|-------------|
| `baseline` | No intervention - fire spreads naturally |
| `greedy` | Agents move to nearest burning cell |
| `perimeter` | Agents position along fire front perimeter |
| `optimized` | Risk-based allocation with Hungarian algorithm |
| `predictive` | AI-driven allocation using spread forecasts |
| `hybrid` | Combines optimized and predictive approaches |

## Configuration

Edit `config.yaml` to customize:
- Grid size (default: 64×64)
- Cell resolution (default: 100m)
- Time step (default: 10 minutes)
- Fire physics parameters
- Agent count and capabilities
- Optimization weights
- Visualization settings

## Project Structure

```
wildfire_simulation/
├── config.yaml              # Configuration file
├── pyproject.toml           # Package configuration
├── README.md                # This file
├── data/                    # Input datasets
├── outputs/                 # Simulation results
├── src/wildfire_simulation/
│   ├── __init__.py
│   ├── config.py            # Configuration management
│   ├── preprocessing.py     # Data preprocessing pipeline
│   ├── simulation.py        # Physics-based fire simulation
│   ├── predictive.py        # Predictive AI models
│   ├── agents.py            # Multi-agent coordination
│   ├── optimization.py      # Resource optimization
│   ├── visualization.py     # Interactive dashboard
│   ├── evaluation.py        # Evaluation framework
│   └── main.py              # CLI entry point
└── tests/                   # Unit tests
```

## Technical Requirements Met

✅ Data Preprocessing and Integration  
✅ Predictive Intelligence (Ignition & Spread)  
✅ Physics-Based Simulation  
✅ Multi-Agent Coordination  
✅ Resource Optimisation  
✅ Interactive Visualisation  
✅ Performance Evaluation  

## Evaluation Parameters

- Data quality and preprocessing effectiveness
- Predictive model performance and validation
- Accuracy and consistency of simulation logic
- Resource allocation and coordination efficiency
- Total burned area and containment time
- Resource consumption and unit travel distance
- Adaptability to changing environmental conditions
- Functional implementation and technical understanding

## License

MIT License - OOTY HACKS 2026