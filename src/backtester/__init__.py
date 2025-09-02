"""
Event-driven backtesting framework for execution strategies.

This package provides a comprehensive backtesting framework to test
execution strategies on historical data with support for slippage models,
commissions, and varying liquidity conditions.
"""

from .backtest_engine import BacktestEngine
from .data_simulator import MarketDataSimulator
from .performance_analyzer import PerformanceAnalyzer
from .scenario_generator import ScenarioGenerator

__all__ = [
    "BacktestEngine",
    "MarketDataSimulator", 
    "PerformanceAnalyzer",
    "ScenarioGenerator"
]
