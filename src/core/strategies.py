"""
Execution strategies for trade implementation.

This module implements baseline execution strategies including Market Order, TWAP, VWAP, and POV.
Each strategy provides a different approach to balancing urgency vs. cost in trade execution.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
from enum import Enum


class OrderSide(Enum):
    """Order side enumeration."""
    BUY = "buy"
    SELL = "sell"


class UrgencyLevel(Enum):
    """Urgency level for execution."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


@dataclass
class MarketData:
    """Market data structure for execution decisions."""
    timestamp: pd.Timestamp
    bid_price: float
    ask_price: float
    bid_size: float
    ask_size: float
    last_price: float
    volume: float
    volatility: float
    spread: float
    order_book_imbalance: float


@dataclass
class ExecutionSlice:
    """Individual execution slice within a strategy."""
    timestamp: pd.Timestamp
    size: float
    price: float
    side: OrderSide
    order_type: str
    expected_cost: float


@dataclass
class ExecutionResult:
    """Result of execution strategy."""
    total_cost: float
    implementation_shortfall: float
    slices: List[ExecutionSlice]
    metrics: Dict[str, float]


class ExecutionStrategy(ABC):
    """
    Abstract base class for execution strategies.
    
    All execution strategies must implement the execute method which takes
    order parameters and market data to produce an execution schedule.
    """
    
    def __init__(self, name: str):
        """
        Initialize execution strategy.
        
        Args:
            name: Strategy name identifier
        """
        self.name = name
    
    @abstractmethod
    def execute(
        self,
        symbol: str,
        order_size: float,
        side: OrderSide,
        urgency: UrgencyLevel,
        market_data: List[MarketData],
        **kwargs
    ) -> ExecutionResult:
        """
        Execute the strategy to produce an execution schedule.
        
        Args:
            symbol: Trading symbol
            order_size: Total order size
            side: Buy or sell side
            urgency: Execution urgency level
            market_data: Historical market data for analysis
            **kwargs: Additional strategy-specific parameters
            
        Returns:
            ExecutionResult containing schedule and metrics
        """
        pass
    
    def calculate_implementation_shortfall(
        self, 
        total_cost: float, 
        benchmark_price: float, 
        order_size: float
    ) -> float:
        """
        Calculate implementation shortfall.
        
        Args:
            total_cost: Total execution cost
            benchmark_price: Reference price (e.g., arrival price)
            order_size: Order size
            
        Returns:
            Implementation shortfall as percentage
        """
        benchmark_cost = benchmark_price * order_size
        return (total_cost - benchmark_cost) / benchmark_cost * 100


class MarketOrderStrategy(ExecutionStrategy):
    """
    Market Order strategy - immediate execution at current market price.
    
    This strategy prioritizes speed over cost, executing the entire order
    immediately at prevailing market prices. Suitable for urgent orders
    where timing is critical.
    """
    
    def __init__(self):
        """Initialize Market Order strategy."""
        super().__init__("Market Order")
    
    def execute(
        self,
        symbol: str,
        order_size: float,
        side: OrderSide,
        urgency: UrgencyLevel,
        market_data: List[MarketData],
        **kwargs
    ) -> ExecutionResult:
        """
        Execute market order strategy.
        
        Args:
            symbol: Trading symbol
            order_size: Total order size
            side: Buy or sell side
            urgency: Execution urgency level
            market_data: Historical market data for analysis
            **kwargs: Additional parameters
            
        Returns:
            ExecutionResult with immediate execution
        """
        if not market_data:
            raise ValueError("Market data required for execution")
        
        current_market = market_data[-1]
        benchmark_price = current_market.last_price
        
        # Calculate execution price based on side and market impact
        if side == OrderSide.BUY:
            execution_price = current_market.ask_price
            # Add market impact for large orders
            market_impact = self._calculate_market_impact(order_size, current_market)
            execution_price += market_impact
        else:
            execution_price = current_market.bid_price
            market_impact = self._calculate_market_impact(order_size, current_market)
            execution_price -= market_impact
        
        total_cost = execution_price * order_size
        
        # Create single execution slice
        slice_exec = ExecutionSlice(
            timestamp=current_market.timestamp,
            size=order_size,
            price=execution_price,
            side=side,
            order_type="market",
            expected_cost=total_cost
        )
        
        implementation_shortfall = self.calculate_implementation_shortfall(
            total_cost, benchmark_price, order_size
        )
        
        metrics = {
            "market_impact": market_impact,
            "spread_cost": current_market.spread / 2,
            "urgency_score": self._urgency_to_score(urgency)
        }
        
        return ExecutionResult(
            total_cost=total_cost,
            implementation_shortfall=implementation_shortfall,
            slices=[slice_exec],
            metrics=metrics
        )
    
    def _calculate_market_impact(self, order_size: float, market_data: MarketData) -> float:
        """
        Calculate market impact based on order size and market conditions.
        
        Args:
            order_size: Size of the order
            market_data: Current market data
            
        Returns:
            Estimated market impact in price units
        """
        # Square root model for market impact
        base_impact = 0.1  # Base impact coefficient
        volatility_factor = market_data.volatility / 0.02  # Normalized volatility
        size_factor = np.sqrt(order_size / 10000)  # Normalized size
        
        return base_impact * volatility_factor * size_factor
    
    def _urgency_to_score(self, urgency: UrgencyLevel) -> float:
        """Convert urgency level to numerical score."""
        urgency_scores = {
            UrgencyLevel.LOW: 0.2,
            UrgencyLevel.MEDIUM: 0.5,
            UrgencyLevel.HIGH: 0.8,
            UrgencyLevel.URGENT: 1.0
        }
        return urgency_scores.get(urgency, 0.5)


class TWAPStrategy(ExecutionStrategy):
    """
    Time-Weighted Average Price strategy.
    
    Executes orders evenly over time to minimize market impact.
    Suitable for orders where cost is more important than timing.
    """
    
    def __init__(self, time_horizon_minutes: int = 60):
        """
        Initialize TWAP strategy.
        
        Args:
            time_horizon_minutes: Total execution time horizon in minutes
        """
        super().__init__("TWAP")
        self.time_horizon_minutes = time_horizon_minutes
    
    def execute(
        self,
        symbol: str,
        order_size: float,
        side: OrderSide,
        urgency: UrgencyLevel,
        market_data: List[MarketData],
        **kwargs
    ) -> ExecutionResult:
        """
        Execute TWAP strategy.
        
        Args:
            symbol: Trading symbol
            order_size: Total order size
            side: Buy or sell side
            urgency: Execution urgency level
            market_data: Historical market data for analysis
            **kwargs: Additional parameters
            
        Returns:
            ExecutionResult with time-weighted execution schedule
        """
        if not market_data:
            raise ValueError("Market data required for execution")
        
        benchmark_price = market_data[-1].last_price
        
        # Adjust time horizon based on urgency
        adjusted_horizon = self._adjust_horizon_for_urgency(urgency)
        
        # Calculate number of slices (more slices for lower urgency)
        num_slices = self._calculate_num_slices(urgency, order_size)
        slice_size = order_size / num_slices
        
        # Generate execution schedule
        slices = []
        total_cost = 0.0
        
        for i in range(num_slices):
            # Calculate timing for this slice
            slice_time = market_data[-1].timestamp + pd.Timedelta(
                minutes=(i + 1) * adjusted_horizon / num_slices
            )
            
            # Estimate price for this slice (with some market impact)
            base_price = benchmark_price
            if side == OrderSide.BUY:
                execution_price = base_price + self._calculate_market_impact(
                    slice_size, market_data[-1]
                )
            else:
                execution_price = base_price - self._calculate_market_impact(
                    slice_size, market_data[-1]
                )
            
            slice_cost = execution_price * slice_size
            total_cost += slice_cost
            
            slice_exec = ExecutionSlice(
                timestamp=slice_time,
                size=slice_size,
                price=execution_price,
                side=side,
                order_type="limit",
                expected_cost=slice_cost
            )
            slices.append(slice_exec)
        
        implementation_shortfall = self.calculate_implementation_shortfall(
            total_cost, benchmark_price, order_size
        )
        
        metrics = {
            "time_horizon_minutes": adjusted_horizon,
            "num_slices": num_slices,
            "avg_slice_size": slice_size,
            "urgency_score": self._urgency_to_score(urgency)
        }
        
        return ExecutionResult(
            total_cost=total_cost,
            implementation_shortfall=implementation_shortfall,
            slices=slices,
            metrics=metrics
        )
    
    def _adjust_horizon_for_urgency(self, urgency: UrgencyLevel) -> int:
        """Adjust time horizon based on urgency level."""
        base_horizon = self.time_horizon_minutes
        urgency_factors = {
            UrgencyLevel.LOW: 1.5,
            UrgencyLevel.MEDIUM: 1.0,
            UrgencyLevel.HIGH: 0.7,
            UrgencyLevel.URGENT: 0.5
        }
        return int(base_horizon * urgency_factors.get(urgency, 1.0))
    
    def _calculate_num_slices(self, urgency: UrgencyLevel, order_size: float) -> int:
        """Calculate number of execution slices."""
        base_slices = max(5, int(order_size / 10000))  # At least 5 slices
        
        urgency_factors = {
            UrgencyLevel.LOW: 2.0,
            UrgencyLevel.MEDIUM: 1.0,
            UrgencyLevel.HIGH: 0.7,
            UrgencyLevel.URGENT: 0.5
        }
        
        return max(2, int(base_slices * urgency_factors.get(urgency, 1.0)))
    
    def _calculate_market_impact(self, slice_size: float, market_data: MarketData) -> float:
        """Calculate market impact for individual slice."""
        base_impact = 0.05  # Lower impact for smaller slices
        volatility_factor = market_data.volatility / 0.02
        size_factor = np.sqrt(slice_size / 10000)
        
        return base_impact * volatility_factor * size_factor
    
    def _urgency_to_score(self, urgency: UrgencyLevel) -> float:
        """Convert urgency level to numerical score."""
        urgency_scores = {
            UrgencyLevel.LOW: 0.2,
            UrgencyLevel.MEDIUM: 0.5,
            UrgencyLevel.HIGH: 0.8,
            UrgencyLevel.URGENT: 1.0
        }
        return urgency_scores.get(urgency, 0.5)


class VWAPStrategy(ExecutionStrategy):
    """
    Volume-Weighted Average Price strategy.
    
    Executes orders proportionally to market volume to minimize market impact.
    Adapts to market liquidity conditions.
    """
    
    def __init__(self, volume_threshold: float = 0.1):
        """
        Initialize VWAP strategy.
        
        Args:
            volume_threshold: Minimum volume threshold for execution
        """
        super().__init__("VWAP")
        self.volume_threshold = volume_threshold
    
    def execute(
        self,
        symbol: str,
        order_size: float,
        side: OrderSide,
        urgency: UrgencyLevel,
        market_data: List[MarketData],
        **kwargs
    ) -> ExecutionResult:
        """
        Execute VWAP strategy.
        
        Args:
            symbol: Trading symbol
            order_size: Total order size
            side: Buy or sell side
            urgency: Execution urgency level
            market_data: Historical market data for analysis
            **kwargs: Additional parameters
            
        Returns:
            ExecutionResult with volume-weighted execution schedule
        """
        if not market_data:
            raise ValueError("Market data required for execution")
        
        benchmark_price = market_data[-1].last_price
        
        # Calculate volume profile and optimal execution times
        volume_profile = self._calculate_volume_profile(market_data)
        execution_times = self._select_execution_times(volume_profile, urgency)
        
        # Distribute order across selected times
        slices = []
        total_cost = 0.0
        
        for exec_time in execution_times:
            # Calculate slice size based on volume at that time
            volume_weight = volume_profile.get(exec_time, 0.1)
            slice_size = order_size * volume_weight / sum(volume_profile.values())
            
            # Estimate execution price
            base_price = benchmark_price
            if side == OrderSide.BUY:
                execution_price = base_price + self._calculate_market_impact(
                    slice_size, market_data[-1]
                )
            else:
                execution_price = base_price - self._calculate_market_impact(
                    slice_size, market_data[-1]
                )
            
            slice_cost = execution_price * slice_size
            total_cost += slice_cost
            
            slice_exec = ExecutionSlice(
                timestamp=exec_time,
                size=slice_size,
                price=execution_price,
                side=side,
                order_type="limit",
                expected_cost=slice_cost
            )
            slices.append(slice_exec)
        
        implementation_shortfall = self.calculate_implementation_shortfall(
            total_cost, benchmark_price, order_size
        )
        
        metrics = {
            "volume_threshold": self.volume_threshold,
            "num_slices": len(slices),
            "volume_weighted": True,
            "urgency_score": self._urgency_to_score(urgency)
        }
        
        return ExecutionResult(
            total_cost=total_cost,
            implementation_shortfall=implementation_shortfall,
            slices=slices,
            metrics=metrics
        )
    
    def _calculate_volume_profile(self, market_data: List[MarketData]) -> Dict[pd.Timestamp, float]:
        """Calculate volume profile from market data."""
        volume_profile = {}
        
        for data in market_data:
            # Group by hour for volume analysis
            hour_key = data.timestamp.replace(minute=0, second=0, microsecond=0)
            if hour_key in volume_profile:
                volume_profile[hour_key] += data.volume
            else:
                volume_profile[hour_key] = data.volume
        
        # Normalize volume profile
        total_volume = sum(volume_profile.values())
        if total_volume > 0:
            volume_profile = {k: v / total_volume for k, v in volume_profile.items()}
        
        return volume_profile
    
    def _select_execution_times(
        self, 
        volume_profile: Dict[pd.Timestamp, float], 
        urgency: UrgencyLevel
    ) -> List[pd.Timestamp]:
        """Select optimal execution times based on volume profile and urgency."""
        # Sort by volume (descending)
        sorted_times = sorted(volume_profile.items(), key=lambda x: x[1], reverse=True)
        
        # Select times based on urgency
        urgency_factors = {
            UrgencyLevel.LOW: 0.8,      # Use top 80% of volume times
            UrgencyLevel.MEDIUM: 0.6,   # Use top 60% of volume times
            UrgencyLevel.HIGH: 0.4,     # Use top 40% of volume times
            UrgencyLevel.URGENT: 0.2    # Use top 20% of volume times
        }
        
        threshold = urgency_factors.get(urgency, 0.6)
        cumulative_volume = 0.0
        selected_times = []
        
        for time, volume in sorted_times:
            if cumulative_volume < threshold:
                selected_times.append(time)
                cumulative_volume += volume
            else:
                break
        
        return selected_times
    
    def _calculate_market_impact(self, slice_size: float, market_data: MarketData) -> float:
        """Calculate market impact for VWAP slice."""
        base_impact = 0.03  # Lower impact for VWAP
        volatility_factor = market_data.volatility / 0.02
        size_factor = np.sqrt(slice_size / 10000)
        
        return base_impact * volatility_factor * size_factor
    
    def _urgency_to_score(self, urgency: UrgencyLevel) -> float:
        """Convert urgency level to numerical score."""
        urgency_scores = {
            UrgencyLevel.LOW: 0.2,
            UrgencyLevel.MEDIUM: 0.5,
            UrgencyLevel.HIGH: 0.8,
            UrgencyLevel.URGENT: 1.0
        }
        return urgency_scores.get(urgency, 0.5)


class POVStrategy(ExecutionStrategy):
    """
    Percentage of Volume strategy.
    
    Executes orders as a fixed percentage of market volume to minimize
    market impact and maintain natural trading patterns.
    """
    
    def __init__(self, volume_percentage: float = 0.1):
        """
        Initialize POV strategy.
        
        Args:
            volume_percentage: Target percentage of market volume (0.0 to 1.0)
        """
        super().__init__("POV")
        self.volume_percentage = min(max(volume_percentage, 0.01), 0.5)  # Clamp to reasonable range
    
    def execute(
        self,
        symbol: str,
        order_size: float,
        side: OrderSide,
        urgency: UrgencyLevel,
        market_data: List[MarketData],
        **kwargs
    ) -> ExecutionResult:
        """
        Execute POV strategy.
        
        Args:
            symbol: Trading symbol
            order_size: Total order size
            side: Buy or sell side
            urgency: Execution urgency level
            market_data: Historical market data for analysis
            **kwargs: Additional parameters
            
        Returns:
            ExecutionResult with POV-based execution schedule
        """
        if not market_data:
            raise ValueError("Market data required for execution")
        
        benchmark_price = market_data[-1].last_price
        
        # Adjust volume percentage based on urgency
        adjusted_pov = self._adjust_pov_for_urgency(urgency)
        
        # Calculate execution schedule based on volume
        slices = []
        total_cost = 0.0
        remaining_size = order_size
        
        for i, data in enumerate(market_data[-24:]):  # Use last 24 data points
            if remaining_size <= 0:
                break
            
            # Calculate slice size based on volume
            slice_size = min(
                remaining_size,
                data.volume * adjusted_pov
            )
            
            if slice_size <= 0:
                continue
            
            # Estimate execution price
            base_price = benchmark_price
            if side == OrderSide.BUY:
                execution_price = base_price + self._calculate_market_impact(
                    slice_size, data
                )
            else:
                execution_price = base_price - self._calculate_market_impact(
                    slice_size, data
                )
            
            slice_cost = execution_price * slice_size
            total_cost += slice_cost
            remaining_size -= slice_size
            
            slice_exec = ExecutionSlice(
                timestamp=data.timestamp,
                size=slice_size,
                price=execution_price,
                side=side,
                order_type="limit",
                expected_cost=slice_cost
            )
            slices.append(slice_exec)
        
        # If order not fully executed, add remaining as market order
        if remaining_size > 0:
            final_slice = ExecutionSlice(
                timestamp=market_data[-1].timestamp,
                size=remaining_size,
                price=benchmark_price,
                side=side,
                order_type="market",
                expected_cost=remaining_size * benchmark_price
            )
            slices.append(final_slice)
            total_cost += final_slice.expected_cost
        
        implementation_shortfall = self.calculate_implementation_shortfall(
            total_cost, benchmark_price, order_size
        )
        
        metrics = {
            "volume_percentage": adjusted_pov,
            "num_slices": len(slices),
            "volume_based": True,
            "urgency_score": self._urgency_to_score(urgency)
        }
        
        return ExecutionResult(
            total_cost=total_cost,
            implementation_shortfall=implementation_shortfall,
            slices=slices,
            metrics=metrics
        )
    
    def _adjust_pov_for_urgency(self, urgency: UrgencyLevel) -> float:
        """Adjust POV percentage based on urgency level."""
        urgency_factors = {
            UrgencyLevel.LOW: 0.5,      # Lower POV for less urgent orders
            UrgencyLevel.MEDIUM: 1.0,   # Standard POV
            UrgencyLevel.HIGH: 1.5,     # Higher POV for urgent orders
            UrgencyLevel.URGENT: 2.0    # Much higher POV for urgent orders
        }
        
        return self.volume_percentage * urgency_factors.get(urgency, 1.0)
    
    def _calculate_market_impact(self, slice_size: float, market_data: MarketData) -> float:
        """Calculate market impact for POV slice."""
        base_impact = 0.02  # Lower impact for POV
        volatility_factor = market_data.volatility / 0.02
        size_factor = np.sqrt(slice_size / 10000)
        
        return base_impact * volatility_factor * size_factor
    
    def _urgency_to_score(self, urgency: UrgencyLevel) -> float:
        """Convert urgency level to numerical score."""
        urgency_scores = {
            UrgencyLevel.LOW: 0.2,
            UrgencyLevel.MEDIUM: 0.5,
            UrgencyLevel.HIGH: 0.8,
            UrgencyLevel.URGENT: 1.0
        }
        return urgency_scores.get(urgency, 0.5)
