"""
Main execution engine for coordinating strategies and optimization.

This module provides the unified interface for the Execution Intelligence API,
coordinating between different execution strategies, the adaptive optimizer,
and external market data sources.
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging

from .strategies import (
    ExecutionStrategy,
    MarketOrderStrategy,
    TWAPStrategy,
    VWAPStrategy,
    POVStrategy,
    MarketData,
    ExecutionResult,
    OrderSide,
    UrgencyLevel
)
from .optimizer import AdaptiveOptimizer


class ExecutionEngine:
    """
    Main execution engine that coordinates strategies and optimization.
    
    This class provides the primary interface for executing trades using
    the Execution Intelligence API. It manages strategy selection, optimization,
    and provides comprehensive execution analytics.
    """
    
    def __init__(
        self,
        enable_optimization: bool = True,
        auto_retrain: bool = True,
        log_level: str = "INFO"
    ):
        """
        Initialize execution engine.
        
        Args:
            enable_optimization: Whether to use adaptive optimization
            auto_retrain: Whether to automatically retrain the optimizer
            log_level: Logging level for the engine
        """
        # Configure logging
        logging.basicConfig(level=getattr(logging, log_level.upper()))
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.optimizer = AdaptiveOptimizer() if enable_optimization else None
        self.auto_retrain = auto_retrain
        
        # Strategy registry
        self.strategies = {
            'market': MarketOrderStrategy(),
            'twap': TWAPStrategy(),
            'vwap': VWAPStrategy(),
            'pov': POVStrategy()
        }
        
        # Execution history
        self.execution_history = []
        self.performance_metrics = {}
        
        self.logger.info("Execution Engine initialized successfully")
    
    def execute_order(
        self,
        symbol: str,
        order_size: float,
        side: OrderSide,
        urgency: UrgencyLevel,
        market_data: List[MarketData],
        strategy: Optional[str] = None,
        **kwargs
    ) -> ExecutionResult:
        """
        Execute an order using the specified or optimal strategy.
        
        Args:
            symbol: Trading symbol
            order_size: Total order size
            side: Buy or sell side
            urgency: Execution urgency level
            market_data: Historical market data
            strategy: Specific strategy to use (if None, uses optimization)
            **kwargs: Additional strategy-specific parameters
            
        Returns:
            ExecutionResult with execution schedule and metrics
        """
        self.logger.info(f"Executing order: {symbol} {side.value} {order_size} shares, urgency: {urgency.value}")
        
        try:
            # Validate inputs
            self._validate_execution_inputs(symbol, order_size, side, urgency, market_data)
            
            # Check if we should retrain the optimizer
            if self.auto_retrain and self.optimizer:
                self._check_and_retrain_optimizer(market_data)
            
            # Execute order
            if strategy and strategy in self.strategies:
                # Use specified strategy
                execution_result = self._execute_with_strategy(
                    strategy, symbol, order_size, side, urgency, market_data, **kwargs
                )
            elif self.optimizer and self.optimizer.is_trained:
                # Use adaptive optimization
                execution_result = self.optimizer.optimize_execution(
                    symbol, order_size, side, urgency, market_data, **kwargs
                )
            else:
                # Fallback to default strategy based on urgency
                execution_result = self._execute_with_default_strategy(
                    symbol, order_size, side, urgency, market_data, **kwargs
                )
            
            # Record execution
            self._record_execution(execution_result, symbol, order_size, side, urgency)
            
            # Update performance metrics
            self._update_performance_metrics(execution_result)
            
            self.logger.info(f"Order executed successfully. Implementation shortfall: {execution_result.implementation_shortfall:.4f}%")
            
            return execution_result
            
        except Exception as e:
            self.logger.error(f"Order execution failed: {e}")
            raise
    
    def get_execution_analytics(
        self,
        symbol: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """
        Get comprehensive execution analytics.
        
        Args:
            symbol: Filter by specific symbol
            start_date: Start date for analysis
            end_date: End date for analysis
            
        Returns:
            Dictionary with execution analytics
        """
        # Filter execution history
        filtered_history = self._filter_execution_history(symbol, start_date, end_date)
        
        if not filtered_history:
            return {"message": "No execution data found for specified criteria"}
        
        # Calculate analytics
        analytics = {
            "total_executions": len(filtered_history),
            "total_volume": sum(exec['order_size'] for exec in filtered_history),
            "avg_implementation_shortfall": np.mean([
                exec['implementation_shortfall'] for exec in filtered_history
            ]),
            "strategy_performance": self._calculate_strategy_performance(filtered_history),
            "urgency_analysis": self._calculate_urgency_analysis(filtered_history),
            "cost_savings": self._calculate_cost_savings(filtered_history),
            "execution_alpha": self._calculate_execution_alpha(filtered_history)
        }
        
        return analytics
    
    def compare_strategies(
        self,
        symbol: str,
        order_size: float,
        side: OrderSide,
        urgency: UrgencyLevel,
        market_data: List[MarketData],
        **kwargs
    ) -> Dict[str, ExecutionResult]:
        """
        Compare all available execution strategies.
        
        Args:
            symbol: Trading symbol
            order_size: Total order size
            side: Buy or sell side
            urgency: Execution urgency level
            market_data: Historical market data
            **kwargs: Additional parameters
            
        Returns:
            Dictionary mapping strategy names to execution results
        """
        self.logger.info(f"Comparing strategies for {symbol} {side.value} {order_size} shares")
        
        results = {}
        
        for strategy_name, strategy in self.strategies.items():
            try:
                result = strategy.execute(
                    symbol, order_size, side, urgency, market_data, **kwargs
                )
                results[strategy_name] = result
            except Exception as e:
                self.logger.warning(f"Strategy {strategy_name} failed: {e}")
                continue
        
        # Add optimized result if available
        if self.optimizer and self.optimizer.is_trained:
            try:
                optimized_result = self.optimizer.optimize_execution(
                    symbol, order_size, side, urgency, market_data, **kwargs
                )
                results['optimized'] = optimized_result
            except Exception as e:
                self.logger.warning(f"Optimized execution failed: {e}")
        
        return results
    
    def get_optimizer_status(self) -> Dict[str, Any]:
        """
        Get status and performance of the adaptive optimizer.
        
        Returns:
            Dictionary with optimizer status and metrics
        """
        if not self.optimizer:
            return {"status": "Optimizer not enabled"}
        
        return self.optimizer.get_performance_metrics()
    
    def train_optimizer(self, market_data: List[MarketData]) -> Dict[str, Any]:
        """
        Manually train the optimizer with historical data.
        
        Args:
            market_data: Historical market data for training
            
        Returns:
            Training results and metrics
        """
        if not self.optimizer:
            raise ValueError("Optimizer not enabled")
        
        self.logger.info("Training optimizer with historical data")
        return self.optimizer.train(market_data)
    
    def _validate_execution_inputs(
        self,
        symbol: str,
        order_size: float,
        side: OrderSide,
        urgency: UrgencyLevel,
        market_data: List[MarketData]
    ) -> None:
        """Validate execution input parameters."""
        if not symbol or not symbol.strip():
            raise ValueError("Symbol must be provided")
        
        if order_size <= 0:
            raise ValueError("Order size must be positive")
        
        if not isinstance(side, OrderSide):
            raise ValueError("Invalid order side")
        
        if not isinstance(urgency, UrgencyLevel):
            raise ValueError("Invalid urgency level")
        
        if not market_data or len(market_data) < 10:
            raise ValueError("Insufficient market data provided")
    
    def _execute_with_strategy(
        self,
        strategy_name: str,
        symbol: str,
        order_size: float,
        side: OrderSide,
        urgency: UrgencyLevel,
        market_data: List[MarketData],
        **kwargs
    ) -> ExecutionResult:
        """Execute order using a specific strategy."""
        strategy = self.strategies[strategy_name]
        return strategy.execute(symbol, order_size, side, urgency, market_data, **kwargs)
    
    def _execute_with_default_strategy(
        self,
        symbol: str,
        order_size: float,
        side: OrderSide,
        urgency: UrgencyLevel,
        market_data: List[MarketData],
        **kwargs
    ) -> ExecutionResult:
        """Execute order using default strategy based on urgency."""
        if urgency == UrgencyLevel.URGENT:
            strategy = self.strategies['market']
        elif urgency == UrgencyLevel.HIGH:
            strategy = self.strategies['pov']
        elif urgency == UrgencyLevel.MEDIUM:
            strategy = self.strategies['vwap']
        else:
            strategy = self.strategies['twap']
        
        return strategy.execute(symbol, order_size, side, urgency, market_data, **kwargs)
    
    def _check_and_retrain_optimizer(self, market_data: List[MarketData]) -> None:
        """Check if optimizer should be retrained and retrain if necessary."""
        if not self.optimizer:
            return
        
        if self.optimizer.should_retrain(len(market_data)):
            self.logger.info("Retraining optimizer due to data growth or performance degradation")
            try:
                self.optimizer.train(market_data)
                self.logger.info("Optimizer retraining completed successfully")
            except Exception as e:
                self.logger.warning(f"Optimizer retraining failed: {e}")
    
    def _record_execution(
        self,
        execution_result: ExecutionResult,
        symbol: str,
        order_size: float,
        side: OrderSide,
        urgency: UrgencyLevel
    ) -> None:
        """Record execution details in history."""
        execution_record = {
            'timestamp': pd.Timestamp.now(),
            'symbol': symbol,
            'order_size': order_size,
            'side': side.value,
            'urgency': urgency.value,
            'strategy': execution_result.metrics.get('selected_strategy', 'unknown'),
            'total_cost': execution_result.total_cost,
            'implementation_shortfall': execution_result.implementation_shortfall,
            'num_slices': len(execution_result.slices),
            'metrics': execution_result.metrics
        }
        
        self.execution_history.append(execution_record)
    
    def _update_performance_metrics(self, execution_result: ExecutionResult) -> None:
        """Update overall performance metrics."""
        # Update rolling metrics
        if len(self.execution_history) >= 10:
            recent_executions = self.execution_history[-10:]
            
            self.performance_metrics.update({
                'recent_avg_shortfall': np.mean([
                    exec['implementation_shortfall'] for exec in recent_executions
                ]),
                'recent_avg_cost': np.mean([
                    exec['total_cost'] for exec in recent_executions
                ]),
                'recent_strategy_distribution': self._calculate_strategy_distribution(recent_executions)
            })
    
    def _filter_execution_history(
        self,
        symbol: Optional[str],
        start_date: Optional[datetime],
        end_date: Optional[datetime]
    ) -> List[Dict[str, Any]]:
        """Filter execution history based on criteria."""
        filtered = self.execution_history
        
        if symbol:
            filtered = [exec for exec in filtered if exec['symbol'] == symbol]
        
        if start_date:
            filtered = [exec for exec in filtered if exec['timestamp'] >= start_date]
        
        if end_date:
            filtered = [exec for exec in filtered if exec['timestamp'] <= end_date]
        
        return filtered
    
    def _calculate_strategy_performance(self, executions: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
        """Calculate performance metrics for each strategy."""
        strategy_stats = {}
        
        for execution in executions:
            strategy = execution['strategy']
            if strategy not in strategy_stats:
                strategy_stats[strategy] = {
                    'count': 0,
                    'total_shortfall': 0.0,
                    'total_cost': 0.0,
                    'order_sizes': []
                }
            
            strategy_stats[strategy]['count'] += 1
            strategy_stats[strategy]['total_shortfall'] += execution['implementation_shortfall']
            strategy_stats[strategy]['total_cost'] += execution['total_cost']
            strategy_stats[strategy]['order_sizes'].append(execution['order_size'])
        
        # Calculate averages
        for strategy, stats in strategy_stats.items():
            stats['avg_shortfall'] = stats['total_shortfall'] / stats['count']
            stats['avg_cost'] = stats['total_cost'] / stats['count']
            stats['avg_order_size'] = np.mean(stats['order_sizes'])
            stats['total_volume'] = sum(stats['order_sizes'])
        
        return strategy_stats
    
    def _calculate_urgency_analysis(self, executions: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
        """Calculate performance metrics by urgency level."""
        urgency_stats = {}
        
        for execution in executions:
            urgency = execution['urgency']
            if urgency not in urgency_stats:
                urgency_stats[urgency] = {
                    'count': 0,
                    'total_shortfall': 0.0,
                    'total_cost': 0.0
                }
            
            urgency_stats[urgency]['count'] += 1
            urgency_stats[urgency]['total_shortfall'] += execution['implementation_shortfall']
            urgency_stats[urgency]['total_cost'] += execution['total_cost']
        
        # Calculate averages
        for urgency, stats in urgency_stats.items():
            stats['avg_shortfall'] = stats['total_shortfall'] / stats['count']
            stats['avg_cost'] = stats['total_cost'] / stats['count']
        
        return urgency_stats
    
    def _calculate_cost_savings(self, executions: List[Dict[str, Any]]) -> Dict[str, float]:
        """Calculate cost savings compared to baseline strategies."""
        if len(executions) < 2:
            return {"message": "Insufficient data for cost savings analysis"}
        
        # Calculate baseline costs (assuming market order execution)
        baseline_costs = []
        actual_costs = []
        
        for execution in executions:
            # Estimate what market order would have cost
            baseline_cost = execution['total_cost'] * (1 + execution['implementation_shortfall'] / 100)
            baseline_costs.append(baseline_cost)
            actual_costs.append(execution['total_cost'])
        
        total_baseline = sum(baseline_costs)
        total_actual = sum(actual_costs)
        
        if total_baseline > 0:
            cost_savings_pct = (total_baseline - total_actual) / total_baseline * 100
        else:
            cost_savings_pct = 0.0
        
        return {
            "total_baseline_cost": total_baseline,
            "total_actual_cost": total_actual,
            "cost_savings_amount": total_baseline - total_actual,
            "cost_savings_percentage": cost_savings_pct
        }
    
    def _calculate_execution_alpha(self, executions: List[Dict[str, Any]]) -> Dict[str, float]:
        """Calculate execution alpha (risk-adjusted performance)."""
        if len(executions) < 10:
            return {"message": "Insufficient data for alpha calculation"}
        
        # Calculate returns (negative implementation shortfall = positive return)
        returns = [-exec['implementation_shortfall'] / 100 for exec in executions]
        
        # Calculate metrics
        avg_return = np.mean(returns)
        volatility = np.std(returns)
        
        if volatility > 0:
            sharpe_ratio = avg_return / volatility * np.sqrt(252)  # Annualized
        else:
            sharpe_ratio = 0.0
        
        # Calculate maximum drawdown
        cumulative_returns = np.cumprod(1 + np.array(returns))
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = np.min(drawdown)
        
        return {
            "avg_return": avg_return,
            "volatility": volatility,
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown": max_drawdown,
            "win_rate": np.mean([1 if r > 0 else 0 for r in returns])
        }
    
    def _calculate_strategy_distribution(self, executions: List[Dict[str, Any]]) -> Dict[str, float]:
        """Calculate distribution of strategies used in recent executions."""
        strategy_counts = {}
        total = len(executions)
        
        for execution in executions:
            strategy = execution['strategy']
            strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
        
        return {strategy: count / total for strategy, count in strategy_counts.items()}
