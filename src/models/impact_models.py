"""
Market impact models for predicting price changes due to order execution.

This module implements various models for estimating the market impact
of trading orders, including square root, linear, and adaptive models
based on order size, market conditions, and time.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class MarketConditions:
    """Market conditions affecting impact calculation."""
    volatility: float
    spread: float
    volume: float
    order_book_depth: float
    time_of_day: float  # 0-1 representing time within trading day
    market_stress: float  # 0-1 representing market stress level


class MarketImpactModel(ABC):
    """
    Abstract base class for market impact models.
    
    All market impact models must implement the calculate_impact method
    which estimates the price impact of executing an order of given size.
    """
    
    def __init__(self, name: str):
        """
        Initialize market impact model.
        
        Args:
            name: Model name identifier
        """
        self.name = name
    
    @abstractmethod
    def calculate_impact(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        **kwargs
    ) -> float:
        """
        Calculate market impact for given order size and market conditions.
        
        Args:
            order_size: Size of the order
            market_conditions: Current market conditions
            **kwargs: Additional model-specific parameters
            
        Returns:
            Estimated price impact in price units
        """
        pass
    
    def calculate_permanent_impact(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        **kwargs
    ) -> float:
        """
        Calculate permanent market impact (long-term price change).
        
        Args:
            order_size: Size of the order
            market_conditions: Current market conditions
            **kwargs: Additional parameters
            
        Returns:
            Estimated permanent price impact
        """
        # Default implementation: permanent impact is typically 60-80% of temporary impact
        temporary_impact = self.calculate_impact(order_size, market_conditions, **kwargs)
        return temporary_impact * 0.7
    
    def calculate_temporary_impact(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        **kwargs
    ) -> float:
        """
        Calculate temporary market impact (immediate price change).
        
        Args:
            order_size: Size of the order
            market_conditions: Current market conditions
            **kwargs: Additional parameters
            
        Returns:
            Estimated temporary price impact
        """
        # Default implementation: temporary impact is the full calculated impact
        return self.calculate_impact(order_size, market_conditions, **kwargs)


class SquareRootImpactModel(MarketImpactModel):
    """
    Square root market impact model.
    
    This model assumes that market impact scales with the square root of order size,
    which is a common empirical finding in market microstructure research.
    """
    
    def __init__(
        self,
        base_impact: float = 0.1,
        volatility_sensitivity: float = 1.0,
        spread_sensitivity: float = 0.5
    ):
        """
        Initialize square root impact model.
        
        Args:
            base_impact: Base impact coefficient
            volatility_sensitivity: Sensitivity to volatility changes
            spread_sensitivity: Sensitivity to spread changes
        """
        super().__init__("Square Root Impact")
        self.base_impact = base_impact
        self.volatility_sensitivity = volatility_sensitivity
        self.spread_sensitivity = spread_sensitivity
    
    def calculate_impact(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        **kwargs
    ) -> float:
        """
        Calculate market impact using square root model.
        
        Args:
            order_size: Size of the order
            market_conditions: Current market conditions
            **kwargs: Additional parameters
            
        Returns:
            Estimated price impact
        """
        # Base impact calculation
        size_factor = np.sqrt(order_size / 10000)  # Normalize to 10k shares
        
        # Volatility adjustment
        volatility_factor = (market_conditions.volatility / 0.02) ** self.volatility_sensitivity
        
        # Spread adjustment
        spread_factor = 1 + (market_conditions.spread / 0.01) * self.spread_sensitivity
        
        # Time of day adjustment (higher impact during market open/close)
        time_factor = self._calculate_time_factor(market_conditions.time_of_day)
        
        # Market stress adjustment
        stress_factor = 1 + market_conditions.market_stress * 0.5
        
        # Calculate total impact
        impact = (
            self.base_impact *
            size_factor *
            volatility_factor *
            spread_factor *
            time_factor *
            stress_factor
        )
        
        return max(0.0, impact)
    
    def _calculate_time_factor(self, time_of_day: float) -> float:
        """
        Calculate time of day adjustment factor.
        
        Args:
            time_of_day: Time within trading day (0-1)
            
        Returns:
            Time adjustment factor
        """
        # Higher impact at market open (0.0) and close (1.0)
        # Lower impact in the middle of the day
        if time_of_day < 0.1:  # Market open
            return 1.5
        elif time_of_day > 0.9:  # Market close
            return 1.3
        elif 0.4 < time_of_day < 0.6:  # Mid-day
            return 0.8
        else:
            return 1.0


class LinearImpactModel(MarketImpactModel):
    """
    Linear market impact model.
    
    This model assumes that market impact scales linearly with order size,
    which may be more appropriate for very large orders or illiquid markets.
    """
    
    def __init__(
        self,
        base_impact: float = 0.05,
        volume_sensitivity: float = 1.0,
        depth_sensitivity: float = 0.8
    ):
        """
        Initialize linear impact model.
        
        Args:
            base_impact: Base impact coefficient per 10k shares
            volume_sensitivity: Sensitivity to volume changes
            depth_sensitivity: Sensitivity to order book depth
        """
        super().__init__("Linear Impact")
        self.base_impact = base_impact
        self.volume_sensitivity = volume_sensitivity
        self.depth_sensitivity = depth_sensitivity
    
    def calculate_impact(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        **kwargs
    ) -> float:
        """
        Calculate market impact using linear model.
        
        Args:
            order_size: Size of the order
            market_conditions: Current market conditions
            **kwargs: Additional parameters
            
        Returns:
            Estimated price impact
        """
        # Linear size factor
        size_factor = order_size / 10000  # Normalize to 10k shares
        
        # Volume adjustment (higher volume = lower impact)
        volume_factor = (1000000 / max(market_conditions.volume, 100000)) ** self.volume_sensitivity
        
        # Order book depth adjustment
        depth_factor = (1000000 / max(market_conditions.order_book_depth, 100000)) ** self.depth_sensitivity
        
        # Volatility adjustment
        volatility_factor = market_conditions.volatility / 0.02
        
        # Market stress adjustment
        stress_factor = 1 + market_conditions.market_stress * 0.8
        
        # Calculate total impact
        impact = (
            self.base_impact *
            size_factor *
            volume_factor *
            depth_factor *
            volatility_factor *
            stress_factor
        )
        
        return max(0.0, impact)


class AdaptiveImpactModel(MarketImpactModel):
    """
    Adaptive market impact model that combines multiple approaches.
    
    This model dynamically selects between different impact models based on
    market conditions and order characteristics.
    """
    
    def __init__(
        self,
        volatility_threshold: float = 0.03,
        size_threshold: float = 50000
    ):
        """
        Initialize adaptive impact model.
        
        Args:
            volatility_threshold: Volatility threshold for model selection
            size_threshold: Order size threshold for model selection
        """
        super().__init__("Adaptive Impact")
        self.volatility_threshold = volatility_threshold
        self.size_threshold = size_threshold
        
        # Initialize sub-models
        self.square_root_model = SquareRootImpactModel()
        self.linear_model = LinearImpactModel()
    
    def calculate_impact(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        **kwargs
    ) -> float:
        """
        Calculate market impact using adaptive model selection.
        
        Args:
            order_size: Size of the order
            market_conditions: Current market conditions
            **kwargs: Additional parameters
            
        Returns:
            Estimated price impact
        """
        # Determine which model to use based on conditions
        if self._should_use_linear_model(order_size, market_conditions):
            base_impact = self.linear_model.calculate_impact(
                order_size, market_conditions, **kwargs
            )
        else:
            base_impact = self.square_root_model.calculate_impact(
                order_size, market_conditions, **kwargs
            )
        
        # Apply adaptive adjustments
        adaptive_factor = self._calculate_adaptive_factor(order_size, market_conditions)
        
        return base_impact * adaptive_factor
    
    def _should_use_linear_model(
        self,
        order_size: float,
        market_conditions: MarketConditions
    ) -> bool:
        """
        Determine if linear model should be used.
        
        Args:
            order_size: Size of the order
            market_conditions: Current market conditions
            
        Returns:
            True if linear model should be used
        """
        # Use linear model for very large orders
        if order_size > self.size_threshold:
            return True
        
        # Use linear model in high volatility environments
        if market_conditions.volatility > self.volatility_threshold:
            return True
        
        # Use linear model during market stress
        if market_conditions.market_stress > 0.7:
            return True
        
        return False
    
    def _calculate_adaptive_factor(
        self,
        order_size: float,
        market_conditions: MarketConditions
    ) -> float:
        """
        Calculate adaptive adjustment factor.
        
        Args:
            order_size: Size of the order
            market_conditions: Current market conditions
            
        Returns:
            Adaptive adjustment factor
        """
        # Size-based adjustment
        size_factor = min(1.5, 1 + (order_size / 100000) * 0.1)
        
        # Market condition adjustment
        condition_factor = 1.0
        
        # Adjust for extreme market conditions
        if market_conditions.volatility > 0.05:  # High volatility
            condition_factor *= 1.3
        
        if market_conditions.spread > 0.02:  # Wide spreads
            condition_factor *= 1.2
        
        if market_conditions.market_stress > 0.8:  # High stress
            condition_factor *= 1.4
        
        # Combine factors
        return size_factor * condition_factor
    
    def calculate_permanent_impact(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        **kwargs
    ) -> float:
        """
        Calculate permanent impact using adaptive model.
        
        Args:
            order_size: Size of the order
            market_conditions: Current market conditions
            **kwargs: Additional parameters
            
        Returns:
            Estimated permanent price impact
        """
        temporary_impact = self.calculate_impact(order_size, market_conditions, **kwargs)
        
        # Adjust permanent impact based on market conditions
        if market_conditions.market_stress > 0.7:
            # Higher permanent impact during stress
            permanent_ratio = 0.8
        elif market_conditions.volatility > 0.03:
            # Moderate permanent impact during volatility
            permanent_ratio = 0.7
        else:
            # Standard permanent impact
            permanent_ratio = 0.6
        
        return temporary_impact * permanent_ratio


class MarketImpactEstimator:
    """
    High-level interface for estimating market impact.
    
    This class provides a unified interface for market impact estimation,
    automatically selecting the most appropriate model based on the situation.
    """
    
    def __init__(self):
        """Initialize market impact estimator."""
        self.models = {
            'square_root': SquareRootImpactModel(),
            'linear': LinearImpactModel(),
            'adaptive': AdaptiveImpactModel()
        }
        self.default_model = 'adaptive'
    
    def estimate_impact(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        model_type: Optional[str] = None,
        **kwargs
    ) -> Dict[str, float]:
        """
        Estimate market impact using specified or default model.
        
        Args:
            order_size: Size of the order
            market_conditions: Current market conditions
            model_type: Specific model to use (if None, uses default)
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with impact estimates
        """
        model_name = model_type or self.default_model
        if model_name not in self.models:
            raise ValueError(f"Unknown model type: {model_name}")
        
        model = self.models[model_name]
        
        # Calculate impacts
        temporary_impact = model.calculate_temporary_impact(
            order_size, market_conditions, **kwargs
        )
        permanent_impact = model.calculate_permanent_impact(
            order_size, market_conditions, **kwargs
        )
        total_impact = model.calculate_impact(
            order_size, market_conditions, **kwargs
        )
        
        return {
            'temporary_impact': temporary_impact,
            'permanent_impact': permanent_impact,
            'total_impact': total_impact,
            'model_used': model_name,
            'order_size': order_size,
            'market_conditions': {
                'volatility': market_conditions.volatility,
                'spread': market_conditions.spread,
                'volume': market_conditions.volume,
                'market_stress': market_conditions.market_stress
            }
        }
    
    def compare_models(
        self,
        order_size: float,
        market_conditions: MarketConditions,
        **kwargs
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare impact estimates across all available models.
        
        Args:
            order_size: Size of the order
            market_conditions: Current market conditions
            **kwargs: Additional parameters
            
        Returns:
            Dictionary mapping model names to impact estimates
        """
        results = {}
        
        for model_name, model in self.models.items():
            try:
                results[model_name] = {
                    'temporary_impact': model.calculate_temporary_impact(
                        order_size, market_conditions, **kwargs
                    ),
                    'permanent_impact': model.calculate_permanent_impact(
                        order_size, market_conditions, **kwargs
                    ),
                    'total_impact': model.calculate_impact(
                        order_size, market_conditions, **kwargs
                    )
                }
            except Exception as e:
                results[model_name] = {'error': str(e)}
        
        return results
