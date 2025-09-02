"""
Event-driven backtesting engine for execution strategies.

This module provides a comprehensive backtesting framework that simulates
execution strategies on historical market data, incorporating realistic
market conditions, slippage, and commission models.
"""

from typing import List, Dict, Any, Optional, Callable, Union
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass, field
from enum import Enum

from ..core.strategies import (
    ExecutionStrategy, 
    MarketData, 
    ExecutionResult,
    OrderSide, 
    UrgencyLevel
)
from ..core.execution_engine import ExecutionEngine
from ..models.impact_models import MarketConditions
from ..models.slippage_models import ExecutionContext, SlippageEstimator


class EventType(Enum):
    """Types of events in the backtesting system."""
    MARKET_DATA_UPDATE = "market_data_update"
    ORDER_SUBMITTED = "order_submitted"
    ORDER_EXECUTED = "order_executed"
    ORDER_CANCELLED = "order_cancelled"
    STRATEGY_SIGNAL = "strategy_signal"
    MARKET_OPEN = "market_open"
    MARKET_CLOSE = "market_close"


@dataclass
class BacktestEvent:
    """Event in the backtesting system."""
    timestamp: pd.Timestamp
    event_type: EventType
    data: Dict[str, Any]
    source: str = ""


@dataclass
class BacktestOrder:
    """Order in the backtesting system."""
    order_id: str
    symbol: str
    side: OrderSide
    size: float
    urgency: UrgencyLevel
    strategy: str
    timestamp: pd.Timestamp
    status: str = "pending"  # pending, executed, cancelled, partial
    executed_size: float = 0.0
    executed_price: float = 0.0
    execution_cost: float = 0.0
    slippage: float = 0.0
    commission: float = 0.0


@dataclass
class BacktestResult:
    """Result of a backtest run."""
    strategy_name: str
    total_pnl: float
    total_cost: float
    implementation_shortfall: float
    execution_quality: Dict[str, float]
    order_summary: List[Dict[str, Any]]
    performance_metrics: Dict[str, float]
    market_impact_analysis: Dict[str, Any]
    risk_metrics: Dict[str, float]


class BacktestEngine:
    """
    Main backtesting engine for execution strategies.
    
    This class provides a comprehensive backtesting framework that simulates
    execution strategies on historical data with realistic market conditions.
    """
    
    def __init__(
        self,
        initial_capital: float = 1000000.0,
        commission_rate: float = 0.001,
        slippage_model: str = "adaptive",
        enable_market_impact: bool = True,
        log_level: str = "INFO"
    ):
        """
        Initialize backtesting engine.
        
        Args:
            initial_capital: Initial capital for backtesting
            commission_rate: Commission rate as fraction of trade value
            slippage_model: Slippage model to use
            enable_market_impact: Whether to include market impact
            log_level: Logging level
        """
        # Configure logging
        logging.basicConfig(level=getattr(logging, log_level.upper()))
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.execution_engine = ExecutionEngine(enable_optimization=False)
        self.slippage_estimator = SlippageEstimator()
        
        # Backtest configuration
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_model = slippage_model
        self.enable_market_impact = enable_market_impact
        
        # State tracking
        self.current_capital = initial_capital
        self.positions = {}  # symbol -> position size
        self.order_history = []
        self.event_history = []
        self.market_data_cache = {}
        
        # Performance tracking
        self.daily_pnl = []
        self.execution_costs = []
        self.slippage_costs = []
        self.commission_costs = []
        
        self.logger.info("Backtest Engine initialized successfully")
    
    def run_backtest(
        self,
        strategy: ExecutionStrategy,
        market_data: List[MarketData],
        orders: List[Dict[str, Any]],
        **kwargs
    ) -> BacktestResult:
        """
        Run a complete backtest for a strategy.
        
        Args:
            strategy: Execution strategy to test
            market_data: Historical market data
            orders: List of orders to execute
            **kwargs: Additional parameters
            
        Returns:
            BacktestResult with comprehensive results
        """
        self.logger.info(f"Starting backtest for strategy: {strategy.name}")
        
        # Reset state
        self._reset_backtest_state()
        
        # Process market data
        self._process_market_data(market_data)
        
        # Execute orders
        for order_data in orders:
            self._execute_order(order_data, strategy, market_data)
        
        # Calculate results
        result = self._calculate_backtest_result(strategy.name)
        
        self.logger.info(f"Backtest completed. Total PnL: {result.total_pnl:.2f}")
        
        return result
    
    def run_strategy_comparison(
        self,
        strategies: List[ExecutionStrategy],
        market_data: List[MarketData],
        orders: List[Dict[str, Any]],
        **kwargs
    ) -> Dict[str, BacktestResult]:
        """
        Compare multiple strategies in the same backtest.
        
        Args:
            strategies: List of strategies to compare
            market_data: Historical market data
            orders: List of orders to execute
            **kwargs: Additional parameters
            
        Returns:
            Dictionary mapping strategy names to results
        """
        self.logger.info(f"Starting strategy comparison with {len(strategies)} strategies")
        
        results = {}
        
        for strategy in strategies:
            try:
                result = self.run_backtest(strategy, market_data, orders, **kwargs)
                results[strategy.name] = result
            except Exception as e:
                self.logger.error(f"Strategy {strategy.name} failed: {e}")
                continue
        
        return results
    
    def add_event(
        self,
        event_type: EventType,
        data: Dict[str, Any],
        timestamp: pd.Timestamp,
        source: str = ""
    ) -> None:
        """Add an event to the backtest timeline."""
        event = BacktestEvent(
            timestamp=timestamp,
            event_type=event_type,
            data=data,
            source=source
        )
        self.event_history.append(event)
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get summary of backtest performance."""
        if not self.daily_pnl:
            return {"message": "No backtest data available"}
        
        total_pnl = sum(self.daily_pnl)
        total_execution_cost = sum(self.execution_costs)
        total_slippage = sum(self.slippage_costs)
        total_commission = sum(self.commission_costs)
        
        return {
            "total_pnl": total_pnl,
            "total_execution_cost": total_execution_cost,
            "total_slippage": total_slippage,
            "total_commission": total_commission,
            "net_pnl": total_pnl - total_execution_cost - total_slippage - total_commission,
            "num_trading_days": len(self.daily_pnl),
            "avg_daily_pnl": np.mean(self.daily_pnl),
            "pnl_volatility": np.std(self.daily_pnl),
            "max_drawdown": self._calculate_max_drawdown(),
            "sharpe_ratio": self._calculate_sharpe_ratio()
        }
    
    def _reset_backtest_state(self) -> None:
        """Reset backtest state for new run."""
        self.current_capital = self.initial_capital
        self.positions = {}
        self.order_history = []
        self.event_history = []
        self.market_data_cache = {}
        self.daily_pnl = []
        self.execution_costs = []
        self.slippage_costs = []
        self.commission_costs = []
    
    def _process_market_data(self, market_data: List[MarketData]) -> None:
        """Process and cache market data."""
        for data in market_data:
            self.market_data_cache[data.timestamp] = data
            
            # Add market data update event
            self.add_event(
                EventType.MARKET_DATA_UPDATE,
                {
                    "symbol": "UNKNOWN",  # Will be set when order is processed
                    "bid_price": data.bid_price,
                    "ask_price": data.ask_price,
                    "last_price": data.last_price,
                    "volume": data.volume
                },
                data.timestamp,
                "market_data"
            )
    
    def _execute_order(
        self,
        order_data: Dict[str, Any],
        strategy: ExecutionStrategy,
        market_data: List[MarketData]
    ) -> None:
        """Execute a single order using the strategy."""
        # Extract order parameters
        symbol = order_data['symbol']
        side = OrderSide(order_data['side'])
        size = order_data['size']
        urgency = UrgencyLevel(order_data['urgency'])
        timestamp = pd.Timestamp(order_data['timestamp'])
        
        # Create backtest order
        order = BacktestOrder(
            order_id=f"order_{len(self.order_history)}",
            symbol=symbol,
            side=side,
            size=size,
            urgency=urgency,
            strategy=strategy.name,
            timestamp=timestamp
        )
        
        # Add order submitted event
        self.add_event(
            EventType.ORDER_SUBMITTED,
            {
                "order_id": order.order_id,
                "symbol": symbol,
                "side": side.value,
                "size": size,
                "urgency": urgency.value
            },
            timestamp,
            "strategy"
        )
        
        # Execute order using strategy
        try:
            execution_result = strategy.execute(
                symbol, size, side, urgency, market_data
            )
            
            # Process execution result
            self._process_execution_result(order, execution_result, market_data)
            
        except Exception as e:
            self.logger.error(f"Order execution failed: {e}")
            order.status = "failed"
        
        # Add to order history
        self.order_history.append(order)
    
    def _process_execution_result(
        self,
        order: BacktestOrder,
        execution_result: ExecutionResult,
        market_data: List[MarketData]
    ) -> None:
        """Process the result of order execution."""
        # Calculate costs and slippage
        total_cost = execution_result.total_cost
        benchmark_cost = execution_result.total_cost / (1 + execution_result.implementation_shortfall / 100)
        
        # Calculate slippage
        slippage_cost = total_cost - benchmark_cost
        
        # Calculate commission
        commission_cost = total_cost * self.commission_rate
        
        # Update order
        order.status = "executed"
        order.executed_size = execution_result.slices[0].size if execution_result.slices else 0
        order.executed_price = execution_result.slices[0].price if execution_result.slices else 0
        order.execution_cost = total_cost
        order.slippage = slippage_cost
        order.commission = commission_cost
        
        # Update positions
        self._update_positions(order, execution_result)
        
        # Update capital
        self._update_capital(order, execution_result)
        
        # Track costs
        self.execution_costs.append(total_cost)
        self.slippage_costs.append(slippage_cost)
        self.commission_costs.append(commission_cost)
        
        # Add execution event
        self.add_event(
            EventType.ORDER_EXECUTED,
            {
                "order_id": order.order_id,
                "executed_size": order.executed_size,
                "executed_price": order.executed_price,
                "total_cost": total_cost,
                "slippage": slippage_cost,
                "commission": commission_cost
            },
            order.timestamp,
            "execution"
        )
    
    def _update_positions(self, order: BacktestOrder, execution_result: ExecutionResult) -> None:
        """Update position tracking."""
        symbol = order.symbol
        size = order.executed_size
        
        if order.side == OrderSide.BUY:
            self.positions[symbol] = self.positions.get(symbol, 0) + size
        else:
            self.positions[symbol] = self.positions.get(symbol, 0) - size
    
    def _update_capital(self, order: BacktestOrder, execution_result: ExecutionResult) -> None:
        """Update capital based on order execution."""
        if order.side == OrderSide.BUY:
            # Buying reduces capital
            self.current_capital -= order.execution_cost
        else:
            # Selling increases capital
            self.current_capital += order.execution_cost
        
        # Calculate daily PnL (simplified)
        daily_pnl = self.current_capital - self.initial_capital
        self.daily_pnl.append(daily_pnl)
    
    def _calculate_backtest_result(self, strategy_name: str) -> BacktestResult:
        """Calculate comprehensive backtest results."""
        # Calculate performance metrics
        performance_summary = self.get_performance_summary()
        
        # Calculate execution quality metrics
        execution_quality = self._calculate_execution_quality()
        
        # Calculate risk metrics
        risk_metrics = self._calculate_risk_metrics()
        
        # Calculate market impact analysis
        market_impact_analysis = self._calculate_market_impact_analysis()
        
        # Create order summary
        order_summary = []
        for order in self.order_history:
            order_summary.append({
                "order_id": order.order_id,
                "symbol": order.symbol,
                "side": order.side.value,
                "size": order.size,
                "executed_size": order.executed_size,
                "executed_price": order.executed_price,
                "execution_cost": order.execution_cost,
                "slippage": order.slippage,
                "commission": order.commission,
                "status": order.status,
                "timestamp": order.timestamp
            })
        
        return BacktestResult(
            strategy_name=strategy_name,
            total_pnl=performance_summary.get("total_pnl", 0.0),
            total_cost=performance_summary.get("total_execution_cost", 0.0),
            implementation_shortfall=np.mean([
                order.slippage / order.execution_cost * 100 
                for order in self.order_history 
                if order.execution_cost > 0
            ]) if self.order_history else 0.0,
            execution_quality=execution_quality,
            order_summary=order_summary,
            performance_metrics=performance_summary,
            market_impact_analysis=market_impact_analysis,
            risk_metrics=risk_metrics
        )
    
    def _calculate_execution_quality(self) -> Dict[str, float]:
        """Calculate execution quality metrics."""
        if not self.order_history:
            return {}
        
        executed_orders = [order for order in self.order_history if order.status == "executed"]
        
        if not executed_orders:
            return {}
        
        # Calculate various quality metrics
        avg_slippage = np.mean([order.slippage for order in executed_orders])
        avg_commission = np.mean([order.commission for order in executed_orders])
        fill_rate = len(executed_orders) / len(self.order_history)
        
        # Calculate price improvement
        price_improvements = []
        for order in executed_orders:
            if order.side == OrderSide.BUY:
                # For buys, lower execution price is better
                improvement = 0  # Would need market data to calculate
            else:
                # For sells, higher execution price is better
                improvement = 0  # Would need market data to calculate
            price_improvements.append(improvement)
        
        avg_price_improvement = np.mean(price_improvements) if price_improvements else 0.0
        
        return {
            "avg_slippage": avg_slippage,
            "avg_commission": avg_commission,
            "fill_rate": fill_rate,
            "avg_price_improvement": avg_price_improvement,
            "total_orders": len(self.order_history),
            "executed_orders": len(executed_orders)
        }
    
    def _calculate_risk_metrics(self) -> Dict[str, float]:
        """Calculate risk metrics."""
        if not self.daily_pnl:
            return {}
        
        returns = np.diff(self.daily_pnl) / self.initial_capital
        
        if len(returns) == 0:
            return {}
        
        volatility = np.std(returns)
        var_95 = np.percentile(returns, 5)  # 95% VaR
        max_drawdown = self._calculate_max_drawdown()
        
        return {
            "volatility": volatility,
            "var_95": var_95,
            "max_drawdown": max_drawdown,
            "downside_deviation": np.std([r for r in returns if r < 0]) if any(r < 0 for r in returns) else 0.0
        }
    
    def _calculate_market_impact_analysis(self) -> Dict[str, Any]:
        """Calculate market impact analysis."""
        if not self.order_history:
            return {}
        
        # Analyze impact by order size
        size_impact = {}
        for order in self.order_history:
            if order.status == "executed":
                size_bucket = f"{(order.size // 10000) * 10000}-{(order.size // 10000 + 1) * 10000}"
                if size_bucket not in size_impact:
                    size_impact[size_bucket] = []
                size_impact[size_bucket].append(order.slippage / order.execution_cost)
        
        # Calculate average impact by size bucket
        avg_impact_by_size = {}
        for size_bucket, impacts in size_impact.items():
            avg_impact_by_size[size_bucket] = np.mean(impacts)
        
        return {
            "avg_impact_by_size": avg_impact_by_size,
            "total_market_impact": sum(order.slippage for order in self.order_history),
            "avg_market_impact": np.mean([order.slippage for order in self.order_history]) if self.order_history else 0.0
        }
    
    def _calculate_max_drawdown(self) -> float:
        """Calculate maximum drawdown."""
        if not self.daily_pnl:
            return 0.0
        
        peak = self.daily_pnl[0]
        max_dd = 0.0
        
        for pnl in self.daily_pnl:
            if pnl > peak:
                peak = pnl
            dd = (peak - pnl) / peak if peak > 0 else 0.0
            max_dd = max(max_dd, dd)
        
        return max_dd
    
    def _calculate_sharpe_ratio(self) -> float:
        """Calculate Sharpe ratio."""
        if not self.daily_pnl:
            return 0.0
        
        returns = np.diff(self.daily_pnl) / self.initial_capital
        
        if len(returns) == 0:
            return 0.0
        
        avg_return = np.mean(returns)
        volatility = np.std(returns)
        
        if volatility == 0:
            return 0.0
        
        # Annualized Sharpe ratio (assuming daily data)
        return (avg_return / volatility) * np.sqrt(252)
