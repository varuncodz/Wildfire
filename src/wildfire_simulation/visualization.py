"""Interactive visualization dashboard for wildfire simulation."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import json

from .config import get_config, VisualizationConfig
from .simulation import SimulationState, CellState
from .agents import FirefighterAgent, AgentState
from .predictive import PredictionResult


@dataclass
class VisualizationData:
    fire_state: np.ndarray
    temperature: np.ndarray
    fuel_remaining: np.ndarray
    agents: List[FirefighterAgent]
    prediction: Optional[PredictionResult] = None
    suppression_map: Optional[np.ndarray] = None
    step: int = 0
    stats: Dict = None


class ColorSchemes:
    FIRE = [
        [0.0, '#1a1a2e'],
        [0.1, '#0f3460'],
        [0.2, '#16213e'],
        [0.3, '#e94560'],
        [0.4, '#ff6b6b'],
        [0.5, '#ffa500'],
        [0.6, '#ffd700'],
        [0.7, '#ffff00'],
        [0.8, '#ffffff'],
        [1.0, '#ffffff']
    ]
    
    TERRAIN = [
        [0.0, '#1b4332'],
        [0.2, '#2d6a4f'],
        [0.4, '#40916c'],
        [0.6, '#52b788'],
        [0.8, '#74c69d'],
        [1.0, '#95d5b2']
    ]
    
    RISK = [
        [0.0, '#00441b'],
        [0.2, '#238b45'],
        [0.4, '#66c2a4'],
        [0.6, '#b2e2e2'],
        [0.8, '#fee0d2'],
        [1.0, '#de2d26']
    ]


class WildfireVisualizer:
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.viz_config: VisualizationConfig = self.config.visualization
        self.grid_size = self.config.simulation.grid_size
        self.fig = None
        self.history: List[VisualizationData] = []

    def create_figure(self, data: VisualizationData) -> go.Figure:
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Fire State', 'Temperature', 'Risk Zones', 'Agent Status'),
            specs=[[{'type': 'heatmap'}, {'type': 'heatmap'}],
                   [{'type': 'heatmap'}, {'type': 'table'}]],
            vertical_spacing=0.1,
            horizontal_spacing=0.05
        )
        
        self._add_fire_heatmap(fig, data, row=1, col=1)
        self._add_temperature_heatmap(fig, data, row=1, col=2)
        self._add_risk_heatmap(fig, data, row=2, col=1)
        self._add_agent_table(fig, data, row=2, col=2)
        
        fig.update_layout(
            title=f'Wildfire Simulation - Step {data.step}',
            height=800,
            showlegend=False,
            template='plotly_dark'
        )
        
        return fig

    def _add_fire_heatmap(self, fig: go.Figure, data: VisualizationData, row: int, col: int):
        fire_display = data.fire_state.copy().astype(float)
        fire_display[data.fire_state == CellState.BURNING] = 0.6
        fire_display[data.fire_state == CellState.BURNED] = 0.8
        fire_display[data.fire_state == CellState.SUPPRESSED] = 0.4
        fire_display[data.fire_state == CellState.UNBURNED] = 0.0
        
        if data.suppression_map is not None:
            suppression = data.suppression_map * 0.3
            fire_display = np.maximum(fire_display, suppression)
        
        for agent in data.agents:
            x, y = int(agent.position[0]), int(agent.position[1])
            if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
                if agent.state == AgentState.SUPPRESSING:
                    fire_display[x, y] = 0.5
                else:
                    fire_display[x, y] = 0.3
        
        fig.add_trace(
            go.Heatmap(
                z=fire_display.T,
                colorscale=ColorSchemes.FIRE,
                zmin=0, zmax=1,
                showscale=True,
                colorbar=dict(title="Fire State", x=0.46),
                hovertemplate='X: %{x}<br>Y: %{y}<br>State: %{z}<extra></extra>'
            ),
            row=row, col=col
        )

    def _add_temperature_heatmap(self, fig: go.Figure, data: VisualizationData, row: int, col: int):
        temp_normalized = np.clip(data.temperature / 1000.0, 0, 1)
        fig.add_trace(
            go.Heatmap(
                z=temp_normalized.T,
                colorscale='Hot',
                zmin=0, zmax=1,
                showscale=True,
                colorbar=dict(title="Temperature", x=1.02),
                hovertemplate='X: %{x}<br>Y: %{y}<br>Temp: %{z:.2f}<extra></extra>'
            ),
            row=row, col=col
        )

    def _add_risk_heatmap(self, fig: go.Figure, data: VisualizationData, row: int, col: int):
        if data.prediction is not None:
            risk = data.prediction.risk_zones
        else:
            risk = np.zeros((self.grid_size, self.grid_size))
        
        fig.add_trace(
            go.Heatmap(
                z=risk.T,
                colorscale=ColorSchemes.RISK,
                zmin=0, zmax=1,
                showscale=True,
                colorbar=dict(title="Risk Level", x=0.46),
                hovertemplate='X: %{x}<br>Y: %{y}<br>Risk: %{z:.2f}<extra></extra>'
            ),
            row=row, col=col
        )
        
        if data.prediction is not None:
            high_risk = np.argwhere(data.prediction.risk_zones > 0.7)
            if len(high_risk) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=high_risk[:, 1], y=high_risk[:, 0],
                        mode='markers',
                        marker=dict(size=4, color='yellow', symbol='x'),
                        name='High Risk',
                        showlegend=True
                    ),
                    row=row, col=col
                )

    def _add_agent_table(self, fig: go.Figure, data: VisualizationData, row: int, col: int):
        agent_data = []
        for agent in data.agents:
            state_names = ['IDLE', 'MOVING', 'SUPPRESSING', 'REFILLING', 'COOLDOWN']
            agent_data.append([
                agent.id,
                f"({agent.position[0]:.1f}, {agent.position[1]:.1f})",
                state_names[agent.state],
                f"{agent.water_current:.0f}%",
                agent.total_suppressed,
                f"{agent.total_distance:.1f}"
            ])
        
        fig.add_trace(
            go.Table(
                header=dict(
                    values=['ID', 'Position', 'State', 'Water', 'Suppressed', 'Distance'],
                    fill_color='darkslategray',
                    font=dict(color='white', size=12),
                    align='center'
                ),
                cells=dict(
                    values=list(zip(*agent_data)) if agent_data else [[], [], [], [], [], []],
                    fill_color='lightgray',
                    font=dict(color='black', size=11),
                    align='center'
                )
            ),
            row=row, col=col
        )

    def create_animation_frames(self, history: List[VisualizationData]) -> List[go.Frame]:
        frames = []
        for i, data in enumerate(history):
            frame_data = []
            
            fire_display = data.fire_state.copy().astype(float)
            fire_display[data.fire_state == CellState.BURNING] = 0.6
            fire_display[data.fire_state == CellState.BURNED] = 0.8
            fire_display[data.fire_state == CellState.SUPPRESSED] = 0.4
            fire_display[data.fire_state == CellState.UNBURNED] = 0.0
            
            frame_data.append(go.Frame(
                data=[go.Heatmap(z=fire_display.T)],
                name=f'frame{i}',
                layout=go.Layout(title_text=f'Step {data.step}')
            ))
        return frames


class DashboardApp:
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.viz_config: VisualizationConfig = self.config.visualization
        self.visualizer = WildfireVisualizer(config_path)
        self.app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])
        self.simulation_data: List[VisualizationData] = []
        self.current_step = 0
        self.playing = False
        self._setup_layout()
        self._setup_callbacks()

    def _setup_layout(self):
        self.app.layout = dbc.Container([
            dbc.Row([
                dbc.Col([
                    html.H1("🔥 Wildfire Simulation & Containment Intelligence", 
                           className="text-center mb-4"),
                    html.Hr()
                ])
            ]),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            dbc.Row([
                                dbc.Col([
                                    html.Label("Strategy:"),
                                    dcc.Dropdown(
                                        id='strategy-dropdown',
                                        options=[
                                            {'label': 'Baseline (No Intervention)', 'value': 'baseline'},
                                            {'label': 'Greedy (Nearest Fire)', 'value': 'greedy'},
                                            {'label': 'Perimeter Containment', 'value': 'perimeter'},
                                            {'label': 'Optimized Allocation', 'value': 'optimized'},
                                            {'label': 'Predictive Allocation', 'value': 'predictive'},
                                            {'label': 'Hybrid Strategy', 'value': 'hybrid'}
                                        ],
                                        value='optimized',
                                        clearable=False
                                    )
                                ], width=3),
                                dbc.Col([
                                    html.Label("Simulation Speed:"),
                                    dcc.Slider(
                                        id='speed-slider',
                                        min=50, max=500, step=50, value=200,
                                        marks={50: 'Fast', 200: 'Normal', 500: 'Slow'}
                                    )
                                ], width=3),
                                dbc.Col([
                                    html.Label("Show Predictions:"),
                                    dcc.Checklist(
                                        id='show-predictions',
                                        options=[{'label': 'Risk Zones', 'value': 'risk'}],
                                        value=['risk'],
                                        inline=True
                                    )
                                ], width=3),
                                dbc.Col([
                                    html.Br(),
                                    dbc.ButtonGroup([
                                        dbc.Button("▶ Play", id='play-btn', color="success"),
                                        dbc.Button("⏸ Pause", id='pause-btn', color="warning"),
                                        dbc.Button("⏹ Reset", id='reset-btn', color="danger"),
                                        dbc.Button("⏭ Step", id='step-btn', color="primary")
                                    ])
                                ], width=3)
                            ])
                        ])
                    ], className="mb-4")
                ])
            ]),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Simulation Visualization"),
                        dbc.CardBody([
                            dcc.Graph(id='simulation-graph', style={'height': '700px'})
                        ])
                    ])
                ], width=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Statistics"),
                        dbc.CardBody([
                            html.Div(id='stats-display')
                        ])
                    ], className="mb-3"),
                    dbc.Card([
                        dbc.CardHeader("Agent Details"),
                        dbc.CardBody([
                            html.Div(id='agent-details')
                        ])
                    ], className="mb-3"),
                    dbc.Card([
                        dbc.CardHeader("Controls"),
                        dbc.CardBody([
                            dbc.Label("Step:"),
                            dcc.Slider(
                                id='step-slider',
                                min=0, max=100, step=1, value=0,
                                marks={0: '0', 50: '50', 100: '100'},
                                id='step-slider'
                            ),
                            html.Br(),
                            dbc.Label("Time Step (min):"),
                            html.Div(id='time-display', children="0 min"),
                            html.Br(),
                            dbc.Label("Burned Area:"),
                            html.Div(id='burned-display', children="0%")
                        ])
                    ])
                ], width=4)
            ]),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Comparison Results"),
                        dbc.CardBody([
                            dcc.Graph(id='comparison-graph')
                        ])
                    ])
                ])
            ], className="mt-4"),
            
            dcc.Interval(id='animation-interval', interval=200, n_intervals=0, disabled=True),
            dcc.Store(id='simulation-store', data=[]),
            dcc.Store(id='current-step-store', data=0)
        ], fluid=True)

    def _setup_callbacks(self):
        @self.app.callback(
            [Output('animation-interval', 'disabled'),
             Output('play-btn', 'disabled'),
             Output('pause-btn', 'disabled')],
            [Input('play-btn', 'n_clicks'),
             Input('pause-btn', 'n_clicks')],
            prevent_initial_call=True
        )
        def toggle_play(play_clicks, pause_clicks):
            ctx = callback_context
            if not ctx.triggered:
                return True, False, True
            
            if ctx.triggered[0]['prop_id'] == 'play-btn.n_clicks':
                return False, True, False
            return True, False, True

        @self.app.callback(
            Output('animation-interval', 'interval'),
            Input('speed-slider', 'value')
        )
        def update_speed(value):
            return value

        @self.app.callback(
            [Output('simulation-graph', 'figure'),
             Output('stats-display', 'children'),
             Output('agent-details', 'children'),
             Output('step-slider', 'max'),
             Output('step-slider', 'value'),
             Output('time-display', 'children'),
             Output('burned-display', 'children')],
            [Input('animation-interval', 'n_intervals'),
             Input('step-slider', 'value'),
             Input('reset-btn', 'n_clicks'),
             Input('step-btn', 'n_clicks'),
             Input('strategy-dropdown', 'value')],
            [State('simulation-store', 'data'),
             State('current-step-store', 'data')],
            prevent_initial_call=True
        )
        def update_display(n_intervals, slider_step, reset_clicks, step_clicks, strategy,
                          stored_data, current_step):
            ctx = callback_context
            trigger = ctx.triggered[0]['prop_id'] if ctx.triggered else 'animation-interval.n_intervals'
            
            if 'reset-btn' in trigger:
                self.current_step = 0
                return self._get_empty_figure(), "", "", 0, 0, "0 min", "0%"
            
            if not self.simulation_data:
                return self._get_empty_figure(), "No simulation data", "No agents", 0, 0, "0 min", "0%"
            
            max_step = len(self.simulation_data) - 1
            
            if 'step-slider' in trigger:
                self.current_step = slider_step
            elif 'step-btn' in trigger:
                self.current_step = min(self.current_step + 1, max_step)
            elif 'animation-interval' in trigger and not self.playing:
                self.playing = True
                self.current_step = min(self.current_step + 1, max_step)
            elif 'animation-interval' in trigger:
                self.current_step = min(self.current_step + 1, max_step)
            
            self.current_step = max(0, min(self.current_step, max_step))
            
            data = self.simulation_data[self.current_step]
            fig = self.visualizer.create_figure(data)
            
            stats = data.stats or {}
            stats_children = [
                html.P(f"Step: {data.step}"),
                html.P(f"Burning: {stats.get('burning_cells', 0)}"),
                html.P(f"Burned: {stats.get('burned_cells', 0)}"),
                html.P(f"Suppressed: {stats.get('suppressed_cells', 0)}"),
                html.P(f"Containment: {stats.get('containment_percentage', 0):.1f}%"),
            ]
            
            agent_details = []
            for agent in data.agents:
                state_names = ['IDLE', 'MOVING', 'SUPPRESSING', 'REFILLING', 'COOLDOWN']
                agent_details.append(html.P(
                    f"Agent {agent.id}: {state_names[agent.state]} | "
                    f"Pos: ({agent.position[0]:.1f}, {agent.position[1]:.1f}) | "
                    f"Water: {agent.water_current:.0f}% | "
                    f"Suppressed: {agent.total_suppressed}"
                ))
            
            time_min = data.step * self.config.simulation.time_step_minutes
            burned_pct = stats.get('burn_percentage', 0)
            
            return (fig, stats_children, agent_details, max_step, self.current_step,
                   f"{time_min} min", f"{burned_pct:.1f}%")

        @self.app.callback(
            Output('comparison-graph', 'figure'),
            Input('strategy-dropdown', 'value')
        )
        def update_comparison(strategy):
            return self._create_comparison_figure()

    def _get_empty_figure(self) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(
            text="No simulation data loaded. Run a simulation first.",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=16)
        )
        fig.update_layout(template='plotly_dark', height=700)
        return fig

    def _create_comparison_figure(self) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(
            text="Run multiple strategies to see comparison",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=14)
        )
        fig.update_layout(template='plotly_dark', height=400)
        return fig

    def load_simulation_data(self, data: List[VisualizationData]):
        self.simulation_data = data
        self.current_step = 0

    def run(self, host: str = '127.0.0.1', port: int = 8050, debug: bool = False):
        self.app.run_server(host=host, port=port, debug=debug)


def create_static_visualization(data: VisualizationData, config_path: Optional[str] = None,
                               save_path: Optional[str] = None) -> go.Figure:
    visualizer = WildfireVisualizer(config_path)
    fig = visualizer.create_figure(data)
    if save_path:
        fig.write_html(save_path)
    return fig


def create_comparison_chart(results: List[Dict], save_path: Optional[str] = None) -> go.Figure:
    strategies = [r['strategy'] for r in results]
    burned = [r['total_burned_cells'] for r in results]
    time = [r['containment_time'] if r['containment_time'] > 0 else None for r in results]
    distance = [r['total_distance'] for r in results]
    
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=('Total Burned Cells', 'Containment Time (steps)', 'Total Distance Traveled')
    )
    
    fig.add_trace(
        go.Bar(x=strategies, y=burned, name='Burned Cells', marker_color='firebrick'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(x=strategies, y=[t if t else 0 for t in time], name='Containment Time', marker_color='orange'),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Bar(x=strategies, y=distance, name='Distance', marker_color='steelblue'),
        row=1, col=3
    )
    
    fig.update_layout(
        title='Strategy Comparison',
        template='plotly_dark',
        height=400,
        showlegend=False
    )
    
    if save_path:
        fig.write_html(save_path)
    return fig