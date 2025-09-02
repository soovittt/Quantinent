"""
Adaptive execution optimizer.

This module implements an adaptive optimizer that predicts short-term price movement
using order book features and adjusts execution strategies dynamically to minimize
implementation shortfall while balancing urgency vs. cost.
"""

from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import warnings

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


class MarketFeatureExtractor:
    """
    Extracts and calculates market features for price prediction.
    
    This class processes raw market data to extract features that are predictive
    of short-term price movements, including order book imbalance, spread dynamics,
    and volatility measures.
    """
    
    def __init__(self, lookback_periods: int = 20):
        """
        Initialize feature extractor.
        
        Args:
            lookback_periods: Number of historical periods to use for feature calculation
        """
        self.lookback_periods = lookback_periods
    
    def extract_features(self, market_data: List[MarketData]) -> pd.DataFrame:
        """
        Extract features from market data.
        
        Args:
            market_data: List of market data points
            
        Returns:
            DataFrame with extracted features
        """
        if len(market_data) < self.lookback_periods:
            raise ValueError(f"Insufficient market data. Need at least {self.lookback_periods} periods.")
        
        features = []
        
        for i in range(self.lookback_periods, len(market_data)):
            feature_vector = self._calculate_feature_vector(market_data, i)
            features.append(feature_vector)
        
        feature_names = [
            'bid_ask_spread',
            'order_book_imbalance',
            'price_momentum',
            'volume_momentum',
            'volatility',
            'spread_change',
            'imbalance_change',
            'price_acceleration',
            'volume_acceleration',
            'liquidity_ratio'
        ]
        
        return pd.DataFrame(features, columns=feature_names)
    
    def _calculate_feature_vector(self, market_data: List[MarketData], current_idx: int) -> List[float]:
        """Calculate feature vector for a specific time point."""
        current = market_data[current_idx]
        lookback_start = current_idx - self.lookback_periods
        
        # Basic features
        bid_ask_spread = current.ask_price - current.bid_price
        order_book_imbalance = current.order_book_imbalance
        
        # Price momentum (change over lookback period)
        price_momentum = (current.last_price - market_data[lookback_start].last_price) / market_data[lookback_start].last_price
        
        # Volume momentum
        volume_momentum = (current.volume - market_data[lookback_start].volume) / max(market_data[lookback_start].volume, 1e-6)
        
        # Volatility (standard deviation of returns)
        returns = []
        for j in range(lookback_start + 1, current_idx + 1):
            if market_data[j-1].last_price > 0:
                ret = (market_data[j].last_price - market_data[j-1].last_price) / market_data[j-1].last_price
                returns.append(ret)
        volatility = np.std(returns) if returns else 0.0
        
        # Spread change
        spread_change = bid_ask_spread - (market_data[current_idx - 1].ask_price - market_data[current_idx - 1].bid_price)
        
        # Imbalance change
        imbalance_change = current.order_book_imbalance - market_data[current_idx - 1].order_book_imbalance
        
        # Price acceleration (second derivative)
        if current_idx >= 2:
            price_acceleration = (current.last_price - 2 * market_data[current_idx - 1].last_price + 
                                market_data[current_idx - 2].last_price) / market_data[current_idx - 2].last_price
        else:
            price_acceleration = 0.0
        
        # Volume acceleration
        if current_idx >= 2:
            volume_acceleration = (current.volume - 2 * market_data[current_idx - 1].volume + 
                                 market_data[current_idx - 2].volume) / max(market_data[current_idx - 2].volume, 1e-6)
        else:
            volume_acceleration = 0.0
        
        # Liquidity ratio (bid size / ask size)
        liquidity_ratio = current.bid_size / max(current.ask_size, 1e-6)
        
        return [
            bid_ask_spread,
            order_book_imbalance,
            price_momentum,
            volume_momentum,
            volatility,
            spread_change,
            imbalance_change,
            price_acceleration,
            volume_acceleration,
            liquidity_ratio
        ]
    
    def create_target_variable(self, market_data: List[MarketData], horizon: int = 5) -> pd.Series:
        """
        Create target variable for price prediction.
        
        Args:
            market_data: List of market data points
            horizon: Prediction horizon in periods
            
        Returns:
            Series with future price changes
        """
        targets = []
        
        for i in range(self.lookback_periods, len(market_data) - horizon):
            future_price = market_data[i + horizon].last_price
            current_price = market_data[i].last_price
            
            if current_price > 0:
                price_change = (future_price - current_price) / current_price
                targets.append(price_change)
            else:
                targets.append(0.0)
        
        return pd.Series(targets)


class AdaptiveOptimizer:
    """
    Adaptive optimizer that predicts price movements and optimizes execution.
    
    This class combines machine learning price prediction with execution strategy
    optimization to minimize implementation shortfall while respecting urgency constraints.
    """
    
    def __init__(
        self,
        lookback_periods: int = 20,
        prediction_horizon: int = 5,
        retrain_frequency: int = 100,
        min_samples: int = 50
    ):
        """
        Initialize adaptive optimizer.
        
        Args:
            lookback_periods: Number of periods to look back for features
            prediction_horizon: Number of periods ahead to predict
            retrain_frequency: How often to retrain the model
            min_samples: Minimum samples required for training
        """
        self.lookback_periods = lookback_periods
        self.prediction_horizon = prediction_horizon
        self.retrain_frequency = retrain_frequency
        self.min_samples = min_samples
        
        # Initialize components
        self.feature_extractor = MarketFeatureExtractor(lookback_periods)
        self.price_predictor = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        self.feature_scaler = StandardScaler()
        
        # Strategy registry
        self.strategies = {
            'market': MarketOrderStrategy(),
            'twap': TWAPStrategy(),
            'vwap': VWAPStrategy(),
            'pov': POVStrategy()
        }
        
        # Training state
        self.is_trained = False
        self.training_samples = 0
        self.last_retrain = 0
        
        # Performance tracking
        self.prediction_accuracy = []
        self.optimization_history = []
    
    def predict_price_movement(self, market_data: List[MarketData]) -> Dict[str, float]:
        """
        Predict short-term price movement.
        
        Args:
            market_data: Recent market data
            
        Returns:
            Dictionary with prediction results and confidence
        """
        if not self.is_trained or len(market_data) < self.lookback_periods:
            return self._default_prediction()
        
        try:
            # Extract features for prediction
            features = self.feature_extractor.extract_features(market_data)
            if features.empty:
                return self._default_prediction()
            
            # Use the most recent feature vector
            latest_features = features.iloc[-1:].values
            
            # Scale features
            scaled_features = self.feature_scaler.transform(latest_features)
            
            # Make prediction
            prediction = self.price_predictor.predict(scaled_features)[0]
            
            # Calculate confidence based on feature variance
            confidence = self._calculate_prediction_confidence(features.iloc[-1])
            
            return {
                'price_change_prediction': prediction,
                'confidence': confidence,
                'direction': 'up' if prediction > 0 else 'down',
                'magnitude': abs(prediction),
                'timestamp': market_data[-1].timestamp
            }
            
        except Exception as e:
            warnings.warn(f"Price prediction failed: {e}")
            return self._default_prediction()
    
    def optimize_execution(
        self,
        symbol: str,
        order_size: float,
        side: OrderSide,
        urgency: UrgencyLevel,
        market_data: List[MarketData],
        **kwargs
    ) -> ExecutionResult:
        """
        Optimize execution strategy based on market conditions.
        
        Args:
            symbol: Trading symbol
            order_size: Total order size
            side: Buy or sell side
            urgency: Execution urgency level
            market_data: Historical market data
            **kwargs: Additional parameters
            
        Returns:
            Optimized execution result
        """
        # Get price prediction
        price_prediction = self.predict_price_movement(market_data)
        
        # Select optimal strategy based on prediction and urgency
        optimal_strategy = self._select_optimal_strategy(
            price_prediction, urgency, order_size, market_data
        )
        
        # Execute with optimal strategy
        execution_result = optimal_strategy.execute(
            symbol, order_size, side, urgency, market_data, **kwargs
        )
        
        # Add optimization metadata
        execution_result.metrics.update({
            'predicted_price_change': price_prediction['price_change_prediction'],
            'prediction_confidence': price_prediction['confidence'],
            'selected_strategy': optimal_strategy.name,
            'optimization_timestamp': pd.Timestamp.now()
        })
        
        # Track optimization
        self.optimization_history.append({
            'timestamp': pd.Timestamp.now(),
            'prediction': price_prediction,
            'selected_strategy': optimal_strategy.name,
            'urgency': urgency.value,
            'order_size': order_size,
            'implementation_shortfall': execution_result.implementation_shortfall
        })
        
        return execution_result
    
    def train(self, market_data: List[MarketData]) -> Dict[str, float]:
        """
        Train the price prediction model.
        
        Args:
            market_data: Historical market data for training
            
        Returns:
            Training metrics
        """
        if len(market_data) < self.lookback_periods + self.prediction_horizon + self.min_samples:
            raise ValueError(f"Insufficient data for training. Need at least "
                           f"{self.lookback_periods + self.prediction_horizon + self.min_samples} periods.")
        
        try:
            # Extract features and targets
            features = self.feature_extractor.extract_features(market_data)
            targets = self.feature_extractor.create_target_variable(market_data, self.prediction_horizon)
            
            # Align features and targets
            min_length = min(len(features), len(targets))
            features = features.iloc[:min_length]
            targets = targets.iloc[:min_length]
            
            if len(features) < self.min_samples:
                raise ValueError(f"Insufficient samples after feature extraction: {len(features)}")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                features, targets, test_size=0.2, random_state=42
            )
            
            # Scale features
            X_train_scaled = self.feature_scaler.fit_transform(X_train)
            X_test_scaled = self.feature_scaler.transform(X_test)
            
            # Train model
            self.price_predictor.fit(X_train_scaled, y_train)
            
            # Evaluate
            y_pred = self.price_predictor.predict(X_test_scaled)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Update state
            self.is_trained = True
            self.training_samples = len(features)
            self.last_retrain = len(market_data)
            
            # Track accuracy
            self.prediction_accuracy.append({
                'timestamp': pd.Timestamp.now(),
                'mse': mse,
                'r2': r2,
                'training_samples': len(features)
            })
            
            return {
                'mse': mse,
                'r2': r2,
                'training_samples': len(features),
                'test_samples': len(X_test)
            }
            
        except Exception as e:
            warnings.warn(f"Training failed: {e}")
            return {'error': str(e)}
    
    def should_retrain(self, current_data_length: int) -> bool:
        """
        Determine if model should be retrained.
        
        Args:
            current_data_length: Current number of data points
            
        Returns:
            True if retraining is recommended
        """
        if not self.is_trained:
            return True
        
        if current_data_length - self.last_retrain >= self.retrain_frequency:
            return True
        
        # Check if prediction accuracy has degraded
        if len(self.prediction_accuracy) >= 5:
            recent_mse = np.mean([acc['mse'] for acc in self.prediction_accuracy[-5:]])
            if recent_mse > 2 * np.mean([acc['mse'] for acc in self.prediction_accuracy[:-5]]):
                return True
        
        return False
    
    def _select_optimal_strategy(
        self,
        price_prediction: Dict[str, float],
        urgency: UrgencyLevel,
        order_size: float,
        market_data: List[MarketData]
    ) -> ExecutionStrategy:
        """
        Select optimal execution strategy based on prediction and constraints.
        
        Args:
            price_prediction: Price movement prediction
            urgency: Execution urgency level
            order_size: Order size
            market_data: Current market data
            
        Returns:
            Selected execution strategy
        """
        confidence = price_prediction['confidence']
        predicted_change = price_prediction['price_change_prediction']
        
        # High urgency overrides prediction
        if urgency == UrgencyLevel.URGENT:
            return self.strategies['market']
        
        # High confidence predictions influence strategy selection
        if confidence > 0.7:
            if predicted_change > 0.01:  # Strong upward prediction
                if urgency == UrgencyLevel.LOW:
                    return self.strategies['twap']  # Take time to benefit from price increase
                else:
                    return self.strategies['vwap']  # Balance urgency and cost
            elif predicted_change < -0.01:  # Strong downward prediction
                if urgency == UrgencyLevel.HIGH:
                    return self.strategies['market']  # Execute quickly to avoid losses
                else:
                    return self.strategies['pov']  # Execute efficiently
        
        # Default strategy selection based on urgency
        if urgency == UrgencyLevel.LOW:
            return self.strategies['twap']
        elif urgency == UrgencyLevel.MEDIUM:
            return self.strategies['vwap']
        elif urgency == UrgencyLevel.HIGH:
            return self.strategies['pov']
        else:
            return self.strategies['market']
    
    def _calculate_prediction_confidence(self, features: pd.Series) -> float:
        """
        Calculate confidence in prediction based on feature characteristics.
        
        Args:
            features: Feature vector for current prediction
            
        Returns:
            Confidence score between 0 and 1
        """
        # Higher confidence for more stable market conditions
        volatility = features['volatility']
        spread_change = abs(features['spread_change'])
        imbalance_change = abs(features['imbalance_change'])
        
        # Normalize and combine factors
        vol_confidence = max(0, 1 - volatility * 10)  # Lower volatility = higher confidence
        spread_confidence = max(0, 1 - spread_change * 100)  # Stable spread = higher confidence
        imbalance_confidence = max(0, 1 - imbalance_change * 10)  # Stable imbalance = higher confidence
        
        # Weighted average
        confidence = (0.4 * vol_confidence + 0.3 * spread_confidence + 0.3 * imbalance_confidence)
        
        return max(0.1, min(1.0, confidence))  # Clamp between 0.1 and 1.0
    
    def _default_prediction(self) -> Dict[str, float]:
        """Return default prediction when model is not trained."""
        return {
            'price_change_prediction': 0.0,
            'confidence': 0.0,
            'direction': 'neutral',
            'magnitude': 0.0,
            'timestamp': pd.Timestamp.now()
        }
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """
        Get performance metrics for the optimizer.
        
        Returns:
            Dictionary with performance metrics
        """
        if not self.prediction_accuracy:
            return {'status': 'No training data available'}
        
        recent_accuracy = self.prediction_accuracy[-10:]  # Last 10 predictions
        
        return {
            'is_trained': self.is_trained,
            'training_samples': self.training_samples,
            'last_retrain': self.last_retrain,
            'recent_mse': np.mean([acc['mse'] for acc in recent_accuracy]),
            'recent_r2': np.mean([acc['r2'] for acc in recent_accuracy]),
            'total_optimizations': len(self.optimization_history),
            'avg_implementation_shortfall': np.mean([
                opt['implementation_shortfall'] for opt in self.optimization_history
            ]) if self.optimization_history else 0.0
        }
