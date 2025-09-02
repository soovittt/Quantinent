"""
Configuration settings for the Execution Intelligence API.

This module contains all configurable parameters for the system,
including model parameters, API settings, and optimization thresholds.
"""

import os
from typing import Dict, Any


class Settings:
    """Application settings and configuration."""
    
    # API Configuration
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    API_DEBUG: bool = os.getenv("API_DEBUG", "False").lower() == "true"
    
    # Logging Configuration
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Execution Engine Configuration
    ENABLE_OPTIMIZATION: bool = os.getenv("ENABLE_OPTIMIZATION", "True").lower() == "true"
    AUTO_RETRAIN: bool = os.getenv("AUTO_RETRAIN", "True").lower() == "true"
    
    # Optimizer Configuration
    LOOKBACK_PERIODS: int = int(os.getenv("LOOKBACK_PERIODS", "20"))
    PREDICTION_HORIZON: int = int(os.getenv("PREDICTION_HORIZON", "5"))
    RETRAIN_FREQUENCY: int = int(os.getenv("RETRAIN_FREQUENCY", "100"))
    MIN_TRAINING_SAMPLES: int = int(os.getenv("MIN_TRAINING_SAMPLES", "50"))
    
    # Market Impact Model Parameters
    SQUARE_ROOT_BASE_IMPACT: float = float(os.getenv("SQUARE_ROOT_BASE_IMPACT", "0.1"))
    LINEAR_BASE_IMPACT: float = float(os.getenv("LINEAR_BASE_IMPACT", "0.05"))
    VOLATILITY_THRESHOLD: float = float(os.getenv("VOLATILITY_THRESHOLD", "0.03"))
    SIZE_THRESHOLD: float = float(os.getenv("SIZE_THRESHOLD", "50000"))
    
    # Slippage Model Parameters
    FIXED_BASE_SLIPPAGE: float = float(os.getenv("FIXED_BASE_SLIPPAGE", "0.001"))
    VOLUME_BASE_SLIPPAGE: float = float(os.getenv("VOLUME_BASE_SLIPPAGE", "0.0005"))
    VOLATILITY_BASE_SLIPPAGE: float = float(os.getenv("VOLATILITY_BASE_SLIPPAGE", "0.0003"))
    
    # Backtesting Configuration
    DEFAULT_INITIAL_CAPITAL: float = float(os.getenv("DEFAULT_INITIAL_CAPITAL", "1000000.0"))
    DEFAULT_COMMISSION_RATE: float = float(os.getenv("DEFAULT_COMMISSION_RATE", "0.001"))
    DEFAULT_SLIPPAGE_MODEL: str = os.getenv("DEFAULT_SLIPPAGE_MODEL", "adaptive")
    
    # Risk Management
    MAX_ORDER_SIZE_RATIO: float = float(os.getenv("MAX_ORDER_SIZE_RATIO", "0.1"))
    MAX_IMPLEMENTATION_SHORTFALL: float = float(os.getenv("MAX_IMPLEMENTATION_SHORTFALL", "50.0"))
    MAX_MARKET_IMPACT: float = float(os.getenv("MAX_MARKET_IMPACT", "0.05"))
    
    # Performance Thresholds
    MIN_CONFIDENCE_THRESHOLD: float = float(os.getenv("MIN_CONFIDENCE_THRESHOLD", "0.7"))
    MIN_COST_SAVINGS_THRESHOLD: float = float(os.getenv("MIN_COST_SAVINGS_THRESHOLD", "0.05"))
    
    # ML Model Configuration
    RANDOM_FOREST_N_ESTIMATORS: int = int(os.getenv("RANDOM_FOREST_N_ESTIMATORS", "100"))
    RANDOM_FOREST_MAX_DEPTH: int = int(os.getenv("RANDOM_FOREST_MAX_DEPTH", "10"))
    RANDOM_FOREST_RANDOM_STATE: int = int(os.getenv("RANDOM_FOREST_RANDOM_STATE", "42"))
    
    @classmethod
    def get_optimizer_config(cls) -> Dict[str, Any]:
        """Get optimizer configuration."""
        return {
            "lookback_periods": cls.LOOKBACK_PERIODS,
            "prediction_horizon": cls.PREDICTION_HORIZON,
            "retrain_frequency": cls.RETRAIN_FREQUENCY,
            "min_samples": cls.MIN_TRAINING_SAMPLES
        }
    
    @classmethod
    def get_ml_model_config(cls) -> Dict[str, Any]:
        """Get machine learning model configuration."""
        return {
            "n_estimators": cls.RANDOM_FOREST_N_ESTIMATORS,
            "max_depth": cls.RANDOM_FOREST_MAX_DEPTH,
            "random_state": cls.RANDOM_FOREST_RANDOM_STATE,
            "n_jobs": -1
        }
    
    @classmethod
    def get_risk_limits(cls) -> Dict[str, Any]:
        """Get risk management limits."""
        return {
            "max_order_size_ratio": cls.MAX_ORDER_SIZE_RATIO,
            "max_implementation_shortfall": cls.MAX_IMPLEMENTATION_SHORTFALL,
            "max_market_impact": cls.MAX_MARKET_IMPACT
        }


# Global settings instance
settings = Settings()



