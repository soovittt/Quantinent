"""
Main FastAPI application for the Execution Intelligence API.

This module provides the main API endpoints for execution optimization,
slippage prediction, strategy comparison, and backtesting.
"""

from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
from datetime import datetime
import traceback

from .models import (
    ExecutionRequest,
    ExecutionResponse,
    SlippageRequest,
    SlippageResponse,
    OptimizationRequest,
    OptimizationResponse,
    BacktestRequest,
    BacktestResponse,
    HealthCheckResponse,
    ErrorResponse,
    OrderSide,
    UrgencyLevel,
    StrategyType
)
from ..core.execution_engine import ExecutionEngine
from ..core.strategies import (
    MarketOrderStrategy,
    TWAPStrategy,
    VWAPStrategy,
    POVStrategy
)
from ..core.optimizer import AdaptiveOptimizer
from ..models.slippage_models import ExecutionContext, SlippageEstimator
from ..backtester.backtest_engine import BacktestEngine
from ..core.strategies import MarketData


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Execution Intelligence API",
    description="A quant-grade execution system that minimizes slippage and market impact",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
execution_engine = ExecutionEngine(enable_optimization=True)
slippage_estimator = SlippageEstimator()
backtest_engine = BacktestEngine()


def convert_market_data(api_data: List[Dict[str, Any]]) -> List[MarketData]:
    """Convert API market data to internal MarketData objects."""
    market_data = []
    
    for point in api_data:
        market_data.append(MarketData(
            timestamp=point.timestamp,
            bid_price=point.bid_price,
            ask_price=point.ask_price,
            bid_size=point.bid_size,
            ask_size=point.ask_size,
            last_price=point.last_price,
            volume=point.volume,
            volatility=point.volatility,
            spread=point.spread,
            order_book_imbalance=point.order_book_imbalance
        ))
    
    return market_data


def convert_order_side(api_side: str) -> OrderSide:
    """Convert API order side to internal OrderSide enum."""
    return OrderSide(api_side)


def convert_urgency_level(api_urgency: str) -> UrgencyLevel:
    """Convert API urgency level to internal UrgencyLevel enum."""
    return UrgencyLevel(api_urgency)


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Execution Intelligence API",
        "version": "1.0.0",
        "description": "Quant-grade execution system for minimizing slippage and market impact",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint."""
    try:
        # Check component health
        components = {
            "execution_engine": "healthy",
            "slippage_estimator": "healthy",
            "backtest_engine": "healthy"
        }
        
        # Check optimizer status if available
        if execution_engine.optimizer:
            optimizer_status = execution_engine.get_optimizer_status()
            components["optimizer"] = "healthy" if optimizer_status.get("is_trained", False) else "training_required"
        
        return HealthCheckResponse(
            status="healthy",
            timestamp=datetime.now(),
            version="1.0.0",
            components=components
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")


@app.post("/optimize_execution", response_model=ExecutionResponse)
async def optimize_execution(request: ExecutionRequest):
    """
    Optimize execution strategy for a given order.
    
    This endpoint analyzes market conditions and order characteristics
    to determine the optimal execution strategy that minimizes
    implementation shortfall while respecting urgency constraints.
    """
    try:
        logger.info(f"Processing execution optimization request for {request.symbol}")
        
        # Convert API data to internal format
        market_data = convert_market_data(request.market_data)
        side = convert_order_side(request.side)
        urgency = convert_urgency_level(request.urgency)
        
        # Execute order with optimization
        execution_result = execution_engine.execute_order(
            symbol=request.symbol,
            order_size=request.order_size,
            side=side,
            urgency=urgency,
            market_data=market_data,
            **request.additional_params
        )
        
        # Convert execution slices to API format
        execution_slices = []
        for slice_data in execution_result.slices:
            execution_slices.append({
                "timestamp": slice_data.timestamp,
                "size": slice_data.size,
                "price": slice_data.price,
                "side": slice_data.side.value,
                "order_type": slice_data.order_type,
                "expected_cost": slice_data.expected_cost
            })
        
        # Calculate cost savings if we have baseline comparison
        cost_savings = None
        if execution_result.metrics.get('selected_strategy') != 'Market Order':
            # Compare with market order baseline
            baseline_strategy = MarketOrderStrategy()
            baseline_result = baseline_strategy.execute(
                request.symbol, request.order_size, side, urgency, market_data
            )
            cost_savings = ((baseline_result.total_cost - execution_result.total_cost) / 
                           baseline_result.total_cost) * 100
        
        # Prepare response
        response = ExecutionResponse(
            symbol=request.symbol,
            order_size=request.order_size,
            side=request.side,
            urgency=request.urgency,
            strategy_used=execution_result.metrics.get('selected_strategy', 'unknown'),
            total_cost=execution_result.total_cost,
            implementation_shortfall=execution_result.implementation_shortfall,
            execution_schedule=execution_slices,
            cost_savings=cost_savings,
            market_impact_estimate=execution_result.metrics.get('market_impact', 0.0),
            execution_metrics=execution_result.metrics,
            timestamp=datetime.now()
        )
        
        logger.info(f"Execution optimization completed for {request.symbol}")
        return response
        
    except Exception as e:
        logger.error(f"Execution optimization failed: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail=f"Execution optimization failed: {str(e)}"
        )


@app.post("/predict_slippage", response_model=SlippageResponse)
async def predict_slippage(request: SlippageRequest):
    """
    Predict slippage costs for order execution.
    
    This endpoint estimates the slippage costs that would be incurred
    when executing an order under given market conditions.
    """
    try:
        logger.info(f"Processing slippage prediction request for {request.order_size} shares")
        
        # Create execution context
        context = ExecutionContext(
            order_size=request.order_size,
            market_volume=request.market_volume,
            volatility=request.volatility,
            spread=request.spread,
            time_of_day=request.time_of_day,
            market_stress=request.market_stress,
            order_type=request.order_type,
            side=request.side.value
        )
        
        # Estimate slippage
        slippage_result = slippage_estimator.estimate_slippage(
            context=context,
            model_type=request.model_type,
            base_price=request.base_price
        )
        
        # Get model recommendation
        recommendation = slippage_estimator.get_model_recommendation(context)
        
        # Prepare response
        response = SlippageResponse(
            slippage_estimate=slippage_result['slippage'],
            execution_price=slippage_result['execution_price'],
            total_cost=slippage_result['total_cost'],
            slippage_cost=slippage_result['slippage_cost'],
            slippage_percentage=slippage_result['slippage_percentage'],
            model_used=slippage_result['model_used'],
            confidence_score=0.8,  # Placeholder - could be calculated based on model confidence
            model_recommendation=recommendation
        )
        
        logger.info(f"Slippage prediction completed: {slippage_result['slippage_percentage']:.4f}%")
        return response
        
    except Exception as e:
        logger.error(f"Slippage prediction failed: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail=f"Slippage prediction failed: {str(e)}"
        )


@app.post("/optimize_strategy", response_model=OptimizationResponse)
async def optimize_strategy(request: OptimizationRequest):
    """
    Optimize execution strategy based on market conditions and constraints.
    
    This endpoint provides strategic recommendations for order execution
    based on comprehensive market analysis and optimization objectives.
    """
    try:
        logger.info(f"Processing strategy optimization request for {request.symbol}")
        
        # Convert API data to internal format
        market_data = convert_market_data(request.market_data)
        side = convert_order_side(request.side)
        urgency = convert_urgency_level(request.urgency)
        
        # Get price prediction if optimizer is trained
        price_prediction = None
        if execution_engine.optimizer and execution_engine.optimizer.is_trained:
            price_prediction = execution_engine.optimizer.predict_price_movement(market_data)
        
        # Compare all strategies
        strategy_comparison = execution_engine.compare_strategies(
            symbol=request.symbol,
            order_size=request.order_size,
            side=side,
            urgency=urgency,
            market_data=market_data
        )
        
        # Select optimal strategy based on optimization target
        optimal_strategy = _select_optimal_strategy(
            strategy_comparison, request.optimization_target, price_prediction
        )
        
        # Prepare alternative strategies
        alternative_strategies = []
        for strategy_name, result in strategy_comparison.items():
            if strategy_name != optimal_strategy:
                alternative_strategies.append({
                    "strategy": strategy_name,
                    "expected_cost": result.total_cost,
                    "implementation_shortfall": result.implementation_shortfall,
                    "num_slices": len(result.slices)
                })
        
        # Analyze market conditions
        market_conditions = _analyze_market_conditions(market_data)
        
        # Prepare response
        response = OptimizationResponse(
            symbol=request.symbol,
            order_size=request.order_size,
            side=request.side,
            urgency=request.urgency,
            recommended_strategy=optimal_strategy,
            expected_cost=strategy_comparison[optimal_strategy].total_cost,
            expected_shortfall=strategy_comparison[optimal_strategy].implementation_shortfall,
            confidence_score=price_prediction.get('confidence', 0.5) if price_prediction else 0.5,
            alternative_strategies=alternative_strategies,
            optimization_reasoning=_generate_optimization_reasoning(
                optimal_strategy, request.optimization_target, price_prediction
            ),
            market_conditions_analysis=market_conditions,
            timestamp=datetime.now()
        )
        
        logger.info(f"Strategy optimization completed for {request.symbol}")
        return response
        
    except Exception as e:
        logger.error(f"Strategy optimization failed: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail=f"Strategy optimization failed: {str(e)}"
        )


@app.post("/backtest_strategy", response_model=BacktestResponse)
async def backtest_strategy(request: BacktestRequest):
    """
    Backtest execution strategy on historical data.
    
    This endpoint simulates strategy execution on historical market data
    to evaluate performance and risk metrics.
    """
    try:
        logger.info(f"Processing backtest request for {request.strategy} strategy")
        
        # Select strategy
        strategy = _get_strategy_by_type(request.strategy)
        
        # Convert orders to internal format
        orders = []
        for order_data in request.orders:
            orders.append({
                "symbol": order_data.get("symbol", request.symbol),
                "side": order_data.get("side", "buy"),
                "size": order_data.get("size", 1000),
                "urgency": order_data.get("urgency", "medium"),
                "timestamp": order_data.get("timestamp", request.start_date)
            })
        
        # Generate synthetic market data for backtesting
        market_data = _generate_synthetic_market_data(
            request.start_date, request.end_date, request.symbol
        )
        
        # Run backtest
        backtest_result = backtest_engine.run_backtest(
            strategy=strategy,
            market_data=market_data,
            orders=orders
        )
        
        # Prepare response
        response = BacktestResponse(
            strategy_name=backtest_result.strategy_name,
            total_pnl=backtest_result.total_pnl,
            total_cost=backtest_result.total_cost,
            implementation_shortfall=backtest_result.implementation_shortfall,
            execution_quality=backtest_result.execution_quality,
            performance_metrics=backtest_result.performance_metrics,
            risk_metrics=backtest_result.risk_metrics,
            market_impact_analysis=backtest_result.market_impact_analysis,
            backtest_period={
                "start_date": request.start_date,
                "end_date": request.end_date
            },
            timestamp=datetime.now()
        )
        
        logger.info(f"Backtest completed for {request.strategy} strategy")
        return response
        
    except Exception as e:
        logger.error(f"Backtest failed: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail=f"Backtest failed: {str(e)}"
        )


@app.get("/strategies", response_model=List[Dict[str, str]])
async def list_strategies():
    """List available execution strategies."""
    strategies = [
        {"name": "Market Order", "type": "market", "description": "Immediate execution at market price"},
        {"name": "TWAP", "type": "twap", "description": "Time-weighted average price execution"},
        {"name": "VWAP", "type": "vwap", "description": "Volume-weighted average price execution"},
        {"name": "POV", "type": "pov", "description": "Percentage of volume execution"},
        {"name": "Optimized", "type": "optimized", "description": "AI-optimized execution strategy"}
    ]
    return strategies


@app.get("/analytics", response_model=Dict[str, Any])
async def get_analytics(
    symbol: Optional[str] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None
):
    """Get execution analytics and performance metrics."""
    try:
        analytics = execution_engine.get_execution_analytics(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date
        )
        return analytics
    except Exception as e:
        logger.error(f"Analytics retrieval failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Analytics retrieval failed: {str(e)}"
        )


@app.get("/optimizer/status", response_model=Dict[str, Any])
async def get_optimizer_status():
    """Get status and performance of the adaptive optimizer."""
    try:
        status = execution_engine.get_optimizer_status()
        return status
    except Exception as e:
        logger.error(f"Optimizer status retrieval failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Optimizer status retrieval failed: {str(e)}"
        )


# Helper functions
def _select_optimal_strategy(
    strategy_comparison: Dict[str, Any],
    optimization_target: str,
    price_prediction: Optional[Dict[str, Any]]
) -> str:
    """Select optimal strategy based on optimization target."""
    if optimization_target == "cost":
        # Minimize implementation shortfall
        return min(strategy_comparison.keys(), 
                  key=lambda x: strategy_comparison[x].implementation_shortfall)
    elif optimization_target == "speed":
        # Prefer strategies with fewer slices (faster execution)
        return min(strategy_comparison.keys(),
                  key=lambda x: len(strategy_comparison[x].slices))
    else:  # balanced
        # Balance cost and speed
        scores = {}
        for strategy_name, result in strategy_comparison.items():
            cost_score = 1 / (1 + result.implementation_shortfall / 100)
            speed_score = 1 / (1 + len(result.slices) / 10)
            scores[strategy_name] = (cost_score + speed_score) / 2
        
        return max(scores.keys(), key=lambda x: scores[x])


def _analyze_market_conditions(market_data: List[MarketData]) -> Dict[str, Any]:
    """Analyze market conditions from historical data."""
    if not market_data:
        return {}
    
    # Calculate basic statistics
    prices = [data.last_price for data in market_data]
    volumes = [data.volume for data in market_data]
    spreads = [data.spread for data in market_data]
    volatilities = [data.volatility for data in market_data]
    
    # Calculate trends
    price_trend = (prices[-1] - prices[0]) / prices[0] if prices[0] > 0 else 0
    volume_trend = (volumes[-1] - volumes[0]) / volumes[0] if volumes[0] > 0 else 0
    
    return {
        "avg_price": sum(prices) / len(prices),
        "avg_volume": sum(volumes) / len(volumes),
        "avg_spread": sum(spreads) / len(spreads),
        "avg_volatility": sum(volatilities) / len(volatilities),
        "price_trend": price_trend,
        "volume_trend": volume_trend,
        "market_stability": 1 - (sum(volatilities) / len(volatilities)) / 0.02
    }


def _generate_optimization_reasoning(
    optimal_strategy: str,
    optimization_target: str,
    price_prediction: Optional[Dict[str, Any]]
) -> str:
    """Generate reasoning for strategy selection."""
    reasoning = f"Selected {optimal_strategy} strategy to optimize for {optimization_target}."
    
    if price_prediction:
        confidence = price_prediction.get('confidence', 0)
        direction = price_prediction.get('direction', 'neutral')
        
        if confidence > 0.7:
            reasoning += f" High confidence ({confidence:.1%}) price prediction suggests {direction} movement."
        elif confidence > 0.4:
            reasoning += f" Moderate confidence ({confidence:.1%}) price prediction indicates {direction} bias."
        else:
            reasoning += " Low confidence in price prediction, using market-neutral approach."
    
    return reasoning


def _get_strategy_by_type(strategy_type: StrategyType):
    """Get strategy instance by type."""
    strategies = {
        StrategyType.MARKET: MarketOrderStrategy(),
        StrategyType.TWAP: TWAPStrategy(),
        StrategyType.VWAP: VWAPStrategy(),
        StrategyType.POV: POVStrategy()
    }
    
    if strategy_type not in strategies:
        raise ValueError(f"Unknown strategy type: {strategy_type}")
    
    return strategies[strategy_type]


def _generate_synthetic_market_data(
    start_date: datetime,
    end_date: datetime,
    symbol: str
) -> List[MarketData]:
    """Generate synthetic market data for backtesting."""
    # This is a simplified implementation
    # In production, you would load real historical data
    
    market_data = []
    current_date = start_date
    base_price = 100.0
    
    while current_date <= end_date:
        # Generate synthetic market data
        volatility = 0.02
        spread = 0.01
        
        # Random price movement
        import random
        price_change = random.gauss(0, volatility)
        base_price *= (1 + price_change)
        
        market_data.append(MarketData(
            timestamp=current_date,
            bid_price=base_price - spread/2,
            ask_price=base_price + spread/2,
            bid_size=1000000,
            ask_size=1000000,
            last_price=base_price,
            volume=random.uniform(500000, 2000000),
            volatility=volatility,
            spread=spread,
            order_book_imbalance=random.uniform(-0.5, 0.5)
        ))
        
        current_date = current_date.replace(hour=current_date.hour + 1)
    
    return market_data


# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    logger.error(traceback.format_exc())
    
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal Server Error",
            message="An unexpected error occurred",
            details={"exception": str(exc)}
        ).dict()
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
