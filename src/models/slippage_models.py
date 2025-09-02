"""
Slippage models for predicting execution costs.

This module implements various models for estimating slippage costs
during trade execution, including fixed, volume-weighted, and volatility-adjusted models.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class ExecutionContext:
    """Context information for slippage calculation."""
    order_size: float
    market_volume: float
    volatility: float
    spread: float
    time_of_day: float
    market_stress: float
    order_type: str  # 'market', 'limit', 'stop'
    side: str  # 'buy', 'sell'


class SlippageModel(ABC):
    """
    Abstract base class for slippage models.
    
    All slippage models must implement the calculate_slippage method
    which estimates the slippage cost for executing an order.
    """
    
    def __init__(self, name: str):
        """
        Initialize slippage model.
        
        Args:
            name: Model name identifier
        """
        self.name = name
    
    @abstractmethod
    def calculate_slippage(
        self,
        context: ExecutionContext,
        **kwargs
    ) -> float:
        """
        Calculate slippage cost for given execution context.
        
        Args:
            context: Execution context information
            **kwargs: Additional model-specific parameters
            
        Returns:
            Estimated slippage cost in price units
        """
        pass
    
    def calculate_total_cost(
        self,
        context: ExecutionContext,
        base_price: float,
        **kwargs
    ) -> Dict[str, float]:
        """
        Calculate total execution cost including slippage.
        
        Args:
            context: Execution context information
            base_price: Base price before slippage
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with cost breakdown
        """
        slippage = self.calculate_slippage(context, **kwargs)
        
        # Adjust slippage based on order side
        if context.side == 'buy':
            execution_price = base_price + slippage
        else:
            execution_price = base_price - slippage
        
        total_cost = execution_price * context.order_size
        base_cost = base_price * context.order_size
        slippage_cost = slippage * context.order_size
        
        return {
            'base_price': base_price,
            'execution_price': execution_price,
            'slippage': slippage,
            'base_cost': base_cost,
            'total_cost': total_cost,
            'slippage_cost': slippage_cost,
            'slippage_percentage': (slippage / base_price) * 100 if base_price > 0 else 0
        }


class FixedSlippageModel(SlippageModel):
    """
    Fixed slippage model with constant slippage rate.
    
    This model assumes a fixed slippage rate regardless of market conditions.
    Simple but may not capture market dynamics accurately.
    """
    
    def __init__(
        self,
        base_slippage: float = 0.001,
        size_multiplier: float = 1.0
    ):
        """
        Initialize fixed slippage model.
        
        Args:
            base_slippage: Base slippage rate (as fraction of price)
            size_multiplier: Multiplier for order size effects
        """
        super().__init__("Fixed Slippage")
        self.base_slippage = base_slippage
        self.size_multiplier = size_multiplier
    
    def calculate_slippage(
        self,
        context: ExecutionContext,
        **kwargs
    ) -> float:
        """
        Calculate fixed slippage cost.
        
        Args:
            context: Execution context information
            **kwargs: Additional parameters
            
        Returns:
            Estimated slippage cost
        """
        # Base slippage
        slippage = self.base_slippage
        
        # Size adjustment (larger orders have more slippage)
        size_factor = 1 + (context.order_size / 100000) * self.size_multiplier
        
        # Order type adjustment
        order_type_factor = self._get_order_type_factor(context.order_type)
        
        # Calculate total slippage
        total_slippage = slippage * size_factor * order_type_factor
        
        return total_slippage
    
    def _get_order_type_factor(self, order_type: str) -> float:
        """Get slippage adjustment factor for order type."""
        order_type_factors = {
            'market': 1.0,      # Market orders have standard slippage
            'limit': 0.7,       # Limit orders have lower slippage
            'stop': 1.2         # Stop orders have higher slippage
        }
        return order_type_factors.get(order_type, 1.0)


class VolumeWeightedSlippageModel(SlippageModel):
    """
    Volume-weighted slippage model.
    
    This model adjusts slippage based on order size relative to market volume,
    which is a more realistic approach for liquid markets.
    """
    
    def __init__(
        self,
        base_slippage: float = 0.0005,
        volume_sensitivity: float = 1.0,
        min_slippage: float = 0.0001
    ):
        """
        Initialize volume-weighted slippage model.
        
        Args:
            base_slippage: Base slippage rate
            volume_sensitivity: Sensitivity to volume changes
            min_slippage: Minimum slippage rate
        """
        super().__init__("Volume Weighted Slippage")
        self.base_slippage = base_slippage
        self.volume_sensitivity = volume_sensitivity
        self.min_slippage = min_slippage
    
    def calculate_slippage(
        self,
        context: ExecutionContext,
        **kwargs
    ) -> float:
        """
        Calculate volume-weighted slippage cost.
        
        Args:
            context: Execution context information
            **kwargs: Additional parameters
            
        Returns:
            Estimated slippage cost
        """
        # Calculate volume ratio (order size / market volume)
        volume_ratio = context.order_size / max(context.market_volume, 1e-6)
        
        # Base slippage with volume adjustment
        volume_adjusted_slippage = self.base_slippage * (volume_ratio ** self.volume_sensitivity)
        
        # Market stress adjustment
        stress_factor = 1 + context.market_stress * 0.5
        
        # Volatility adjustment
        volatility_factor = 1 + (context.volatility / 0.02) * 0.3
        
        # Time of day adjustment
        time_factor = self._calculate_time_factor(context.time_of_day)
        
        # Calculate total slippage
        total_slippage = (
            volume_adjusted_slippage *
            stress_factor *
            volatility_factor *
            time_factor
        )
        
        # Apply minimum slippage
        return max(self.min_slippage, total_slippage)
    
    def _calculate_time_factor(self, time_of_day: float) -> float:
        """Calculate time of day adjustment factor."""
        # Higher slippage at market open/close
        if time_of_day < 0.1:  # Market open
            return 1.4
        elif time_of_day > 0.9:  # Market close
            return 1.3
        elif 0.4 < time_of_day < 0.6:  # Mid-day
            return 0.9
        else:
            return 1.0


class VolatilityAdjustedSlippageModel(SlippageModel):
    """
    Volatility-adjusted slippage model.
    
    This model incorporates market volatility as a key factor in slippage
    calculation, recognizing that volatile markets have higher execution costs.
    """
    
    def __init__(
        self,
        base_slippage: float = 0.0003,
        volatility_sensitivity: float = 1.5,
        spread_sensitivity: float = 0.8
    ):
        """
        Initialize volatility-adjusted slippage model.
        
        Args:
            base_slippage: Base slippage rate
            volatility_sensitivity: Sensitivity to volatility changes
            spread_sensitivity: Sensitivity to spread changes
        """
        super().__init__("Volatility Adjusted Slippage")
        self.base_slippage = base_slippage
        self.volatility_sensitivity = volatility_sensitivity
        self.spread_sensitivity = spread_sensitivity
    
    def calculate_slippage(
        self,
        context: ExecutionContext,
        **kwargs
    ) -> float:
        """
        Calculate volatility-adjusted slippage cost.
        
        Args:
            context: Execution context information
            **kwargs: Additional parameters
            
        Returns:
            Estimated slippage cost
        """
        # Base slippage
        slippage = self.base_slippage
        
        # Volatility adjustment (higher volatility = higher slippage)
        volatility_factor = (context.volatility / 0.02) ** self.volatility_sensitivity
        
        # Spread adjustment (wider spreads = higher slippage)
        spread_factor = 1 + (context.spread / 0.01) * self.spread_sensitivity
        
        # Size adjustment (larger orders = higher slippage)
        size_factor = 1 + np.sqrt(context.order_size / 100000)
        
        # Market stress adjustment
        stress_factor = 1 + context.market_stress * 0.6
        
        # Order type adjustment
        order_type_factor = self._get_order_type_factor(context.order_type)
        
        # Calculate total slippage
        total_slippage = (
            slippage *
            volatility_factor *
            spread_factor *
            size_factor *
            stress_factor *
            order_type_factor
        )
        
        return max(0.0, total_slippage)
    
    def _get_order_type_factor(self, order_type: str) -> float:
        """Get slippage adjustment factor for order type."""
        order_type_factors = {
            'market': 1.0,
            'limit': 0.6,
            'stop': 1.4
        }
        return order_type_factors.get(order_type, 1.0)


class AdaptiveSlippageModel(SlippageModel):
    """
    Adaptive slippage model that combines multiple approaches.
    
    This model dynamically selects between different slippage models based on
    market conditions and order characteristics.
    """
    
    def __init__(
        self,
        volatility_threshold: float = 0.03,
        volume_threshold: float = 100000
    ):
        """
        Initialize adaptive slippage model.
        
        Args:
            volatility_threshold: Volatility threshold for model selection
            volume_threshold: Volume threshold for model selection
        """
        super().__init__("Adaptive Slippage")
        self.volatility_threshold = volatility_threshold
        self.volume_threshold = volume_threshold
        
        # Initialize sub-models
        self.fixed_model = FixedSlippageModel()
        self.volume_model = VolumeWeightedSlippageModel()
        self.volatility_model = VolatilityAdjustedSlippageModel()
    
    def calculate_slippage(
        self,
        context: ExecutionContext,
        **kwargs
    ) -> float:
        """
        Calculate slippage using adaptive model selection.
        
        Args:
            context: Execution context information
            **kwargs: Additional parameters
            
        Returns:
            Estimated slippage cost
        """
        # Select appropriate model based on conditions
        if self._should_use_volatility_model(context):
            base_slippage = self.volatility_model.calculate_slippage(context, **kwargs)
        elif self._should_use_volume_model(context):
            base_slippage = self.volume_model.calculate_slippage(context, **kwargs)
        else:
            base_slippage = self.fixed_model.calculate_slippage(context, **kwargs)
        
        # Apply adaptive adjustments
        adaptive_factor = self._calculate_adaptive_factor(context)
        
        return base_slippage * adaptive_factor
    
    def _should_use_volatility_model(self, context: ExecutionContext) -> bool:
        """Determine if volatility model should be used."""
        return (
            context.volatility > self.volatility_threshold or
            context.market_stress > 0.7 or
            context.spread > 0.02
        )
    
    def _should_use_volume_model(self, context: ExecutionContext) -> bool:
        """Determine if volume model should be used."""
        return (
            context.order_size > self.volume_threshold or
            context.order_size / context.market_volume > 0.1
        )
    
    def _calculate_adaptive_factor(self, context: ExecutionContext) -> bool:
        """Calculate adaptive adjustment factor."""
        # Market condition adjustments
        condition_factor = 1.0
        
        if context.volatility > 0.05:  # Extreme volatility
            condition_factor *= 1.3
        
        if context.market_stress > 0.8:  # High stress
            condition_factor *= 1.4
        
        if context.spread > 0.03:  # Very wide spreads
            condition_factor *= 1.2
        
        # Order characteristics adjustments
        order_factor = 1.0
        
        if context.order_size > 500000:  # Very large orders
            order_factor *= 1.2
        
        if context.order_type == 'stop':  # Stop orders
            order_factor *= 1.1
        
        return condition_factor * order_factor


class SlippageEstimator:
    """
    High-level interface for slippage estimation.
    
    This class provides a unified interface for slippage estimation,
    automatically selecting the most appropriate model based on the situation.
    """
    
    def __init__(self):
        """Initialize slippage estimator."""
        self.models = {
            'fixed': FixedSlippageModel(),
            'volume_weighted': VolumeWeightedSlippageModel(),
            'volatility_adjusted': VolatilityAdjustedSlippageModel(),
            'adaptive': AdaptiveSlippageModel()
        }
        self.default_model = 'adaptive'
    
    def estimate_slippage(
        self,
        context: ExecutionContext,
        model_type: Optional[str] = None,
        base_price: float = 100.0,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Estimate slippage using specified or default model.
        
        Args:
            context: Execution context information
            model_type: Specific model to use (if None, uses default)
            base_price: Base price for cost calculations
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with slippage estimates and cost breakdown
        """
        model_name = model_type or self.default_model
        if model_name not in self.models:
            raise ValueError(f"Unknown model type: {model_name}")
        
        model = self.models[model_name]
        
        # Calculate slippage and costs
        slippage_result = model.calculate_total_cost(context, base_price, **kwargs)
        slippage_result['model_used'] = model_name
        
        return slippage_result
    
    def compare_models(
        self,
        context: ExecutionContext,
        base_price: float = 100.0,
        **kwargs
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare slippage estimates across all available models.
        
        Args:
            context: Execution context information
            base_price: Base price for cost calculations
            **kwargs: Additional parameters
            
        Returns:
            Dictionary mapping model names to slippage estimates
        """
        results = {}
        
        for model_name, model in self.models.items():
            try:
                results[model_name] = model.calculate_total_cost(
                    context, base_price, **kwargs
                )
            except Exception as e:
                results[model_name] = {'error': str(e)}
        
        return results
    
    def get_model_recommendation(
        self,
        context: ExecutionContext
    ) -> Dict[str, Any]:
        """
        Get recommendation for which model to use.
        
        Args:
            context: Execution context information
            
        Returns:
            Dictionary with model recommendation and reasoning
        """
        # Analyze market conditions
        if context.volatility > 0.05 or context.market_stress > 0.7:
            recommended_model = 'volatility_adjusted'
            reasoning = "High volatility/stress conditions favor volatility-adjusted model"
        elif context.order_size > 100000 or context.order_size / context.market_volume > 0.05:
            recommended_model = 'volume_weighted'
            reasoning = "Large order size relative to volume favors volume-weighted model"
        elif context.volatility < 0.02 and context.market_stress < 0.3:
            recommended_model = 'fixed'
            reasoning = "Stable market conditions allow use of simple fixed model"
        else:
            recommended_model = 'adaptive'
            reasoning = "Mixed conditions favor adaptive model selection"
        
        return {
            'recommended_model': recommended_model,
            'reasoning': reasoning,
            'market_conditions': {
                'volatility': context.volatility,
                'market_stress': context.market_stress,
                'order_size_ratio': context.order_size / context.market_volume,
                'spread': context.spread
            }
        }
