"""
Pydantic models for API request/response validation.

This module defines the data models used for API communication,
ensuring proper validation and serialization of requests and responses.
"""

from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field, validator
from datetime import datetime
from enum import Enum


class OrderSide(str, Enum):
    """Order side enumeration for API."""
    BUY = "buy"
    SELL = "sell"


class UrgencyLevel(str, Enum):
    """Urgency level enumeration for API."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class StrategyType(str, Enum):
    """Execution strategy type enumeration."""
    MARKET = "market"
    TWAP = "twap"
    VWAP = "vwap"
    POV = "pov"
    OPTIMIZED = "optimized"


class MarketDataPoint(BaseModel):
    """Market data point for API requests."""
    timestamp: datetime
    bid_price: float = Field(..., gt=0)
    ask_price: float = Field(..., gt=0)
    bid_size: float = Field(..., ge=0)
    ask_size: float = Field(..., ge=0)
    last_price: float = Field(..., gt=0)
    volume: float = Field(..., ge=0)
    volatility: float = Field(..., ge=0)
    spread: float = Field(..., ge=0)
    order_book_imbalance: float = Field(..., ge=-1, le=1)
    
    @validator('ask_price')
    def ask_must_be_greater_than_bid(cls, v, values):
        if 'bid_price' in values and v <= values['bid_price']:
            raise ValueError('Ask price must be greater than bid price')
        return v


class ExecutionRequest(BaseModel):
    """Request model for execution optimization."""
    symbol: str = Field(..., min_length=1, max_length=10)
    order_size: float = Field(..., gt=0)
    side: OrderSide
    urgency: UrgencyLevel
    strategy: Optional[StrategyType] = None
    market_data: List[MarketDataPoint] = Field(..., min_items=10)
    additional_params: Optional[Dict[str, Any]] = {}
    
    @validator('market_data')
    def validate_market_data(cls, v):
        if len(v) < 10:
            raise ValueError('At least 10 market data points are required')
        
        # Check that timestamps are in chronological order
        timestamps = [point.timestamp for point in v]
        if timestamps != sorted(timestamps):
            raise ValueError('Market data must be in chronological order')
        
        return v


class ExecutionSlice(BaseModel):
    """Execution slice for API responses."""
    timestamp: datetime
    size: float
    price: float
    side: OrderSide
    order_type: str
    expected_cost: float


class ExecutionResponse(BaseModel):
    """Response model for execution optimization."""
    symbol: str
    order_size: float
    side: OrderSide
    urgency: UrgencyLevel
    strategy_used: str
    total_cost: float
    implementation_shortfall: float
    execution_schedule: List[ExecutionSlice]
    cost_savings: Optional[float] = None
    market_impact_estimate: Optional[float] = None
    execution_metrics: Dict[str, Any]
    timestamp: datetime = Field(default_factory=datetime.now)


class SlippageRequest(BaseModel):
    """Request model for slippage estimation."""
    order_size: float = Field(..., gt=0)
    market_volume: float = Field(..., gt=0)
    volatility: float = Field(..., ge=0)
    spread: float = Field(..., ge=0)
    time_of_day: float = Field(..., ge=0, le=1)
    market_stress: float = Field(..., ge=0, le=1)
    order_type: str = Field(..., regex='^(market|limit|stop)$')
    side: OrderSide
    base_price: float = Field(..., gt=0)
    model_type: Optional[str] = None


class SlippageResponse(BaseModel):
    """Response model for slippage estimation."""
    slippage_estimate: float
    execution_price: float
    total_cost: float
    slippage_cost: float
    slippage_percentage: float
    model_used: str
    confidence_score: Optional[float] = None
    model_recommendation: Optional[Dict[str, Any]] = None


class OptimizationRequest(BaseModel):
    """Request model for strategy optimization."""
    symbol: str = Field(..., min_length=1, max_length=10)
    order_size: float = Field(..., gt=0)
    side: OrderSide
    urgency: UrgencyLevel
    market_data: List[MarketDataPoint] = Field(..., min_items=20)
    optimization_target: str = Field(..., regex='^(cost|speed|balanced)$')
    constraints: Optional[Dict[str, Any]] = {}
    
    @validator('market_data')
    def validate_market_data_for_optimization(cls, v):
        if len(v) < 20:
            raise ValueError('At least 20 market data points are required for optimization')
        return v


class OptimizationResponse(BaseModel):
    """Response model for strategy optimization."""
    symbol: str
    order_size: float
    side: OrderSide
    urgency: UrgencyLevel
    recommended_strategy: str
    expected_cost: float
    expected_shortfall: float
    confidence_score: float
    alternative_strategies: List[Dict[str, Any]]
    optimization_reasoning: str
    market_conditions_analysis: Dict[str, Any]
    timestamp: datetime = Field(default_factory=datetime.now)


class BacktestRequest(BaseModel):
    """Request model for strategy backtesting."""
    strategy: StrategyType
    symbol: str = Field(..., min_length=1, max_length=10)
    start_date: datetime
    end_date: datetime
    initial_capital: float = Field(1000000.0, gt=0)
    commission_rate: float = Field(0.001, ge=0, le=0.01)
    orders: List[Dict[str, Any]] = Field(..., min_items=1)
    
    @validator('end_date')
    def end_date_must_be_after_start(cls, v, values):
        if 'start_date' in values and v <= values['start_date']:
            raise ValueError('End date must be after start date')
        return v


class BacktestResponse(BaseModel):
    """Response model for strategy backtesting."""
    strategy_name: str
    total_pnl: float
    total_cost: float
    implementation_shortfall: float
    execution_quality: Dict[str, float]
    performance_metrics: Dict[str, float]
    risk_metrics: Dict[str, float]
    market_impact_analysis: Dict[str, Any]
    backtest_period: Dict[str, datetime]
    timestamp: datetime = Field(default_factory=datetime.now)


class HealthCheckResponse(BaseModel):
    """Response model for health check endpoint."""
    status: str
    timestamp: datetime
    version: str
    components: Dict[str, str]


class ErrorResponse(BaseModel):
    """Response model for error cases."""
    error: str
    message: str
    timestamp: datetime = Field(default_factory=datetime.now)
    details: Optional[Dict[str, Any]] = None
