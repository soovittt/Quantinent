"""
Basic usage example for the Execution Intelligence API.

This script demonstrates how to use the core components of the system
to optimize trade execution and analyze performance.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta
import pandas as pd
import numpy as np

from src.core.strategies import (
    MarketOrderStrategy,
    TWAPStrategy,
    VWAPStrategy,
    POVStrategy,
    MarketData,
    OrderSide,
    UrgencyLevel
)
from src.core.execution_engine import ExecutionEngine
from src.models.impact_models import MarketConditions, MarketImpactEstimator


def create_sample_market_data(symbol: str, num_points: int = 100) -> list:
    """Create sample market data for demonstration."""
    market_data = []
    base_price = 100.0
    base_time = datetime.now()
    
    for i in range(num_points):
        # Simulate realistic market data
        timestamp = base_time + timedelta(minutes=i)
        
        # Random price movement
        price_change = np.random.normal(0, 0.001)
        base_price *= (1 + price_change)
        
        # Simulate bid-ask spread
        spread = max(0.01, abs(np.random.normal(0.02, 0.005)))
        bid_price = base_price - spread / 2
        ask_price = base_price + spread / 2
        
        # Simulate volume and volatility
        volume = max(100000, np.random.normal(500000, 100000))
        volatility = max(0.01, abs(np.random.normal(0.02, 0.005)))
        
        # Simulate order book imbalance
        imbalance = np.random.uniform(-0.5, 0.5)
        
        market_data.append(MarketData(
            timestamp=timestamp,
            bid_price=bid_price,
            ask_price=ask_price,
            bid_size=volume * (1 + imbalance),
            ask_size=volume * (1 - imbalance),
            last_price=base_price,
            volume=volume,
            volatility=volatility,
            spread=spread,
            order_book_imbalance=imbalance
        ))
    
    return market_data


def demonstrate_strategies():
    """Demonstrate different execution strategies."""
    print("=== Execution Strategy Demonstration ===\n")
    
    # Create sample market data
    market_data = create_sample_market_data("AAPL", 50)
    print(f"Created {len(market_data)} market data points")
    
    # Test parameters
    symbol = "AAPL"
    order_size = 50000
    side = OrderSide.BUY
    urgency = UrgencyLevel.MEDIUM
    
    # Test each strategy
    strategies = {
        "Market Order": MarketOrderStrategy(),
        "TWAP": TWAPStrategy(),
        "VWAP": VWAPStrategy(),
        "POV": POVStrategy()
    }
    
    results = {}
    
    for name, strategy in strategies.items():
        print(f"\n--- Testing {name} Strategy ---")
        
        try:
            result = strategy.execute(
                symbol=symbol,
                order_size=order_size,
                side=side,
                urgency=urgency,
                market_data=market_data
            )
            
            results[name] = result
            
            print(f"Total Cost: ${result.total_cost:,.2f}")
            print(f"Implementation Shortfall: {result.implementation_shortfall:.4f}%")
            print(f"Number of Slices: {len(result.slices)}")
            print(f"Strategy Metrics: {result.metrics}")
            
        except Exception as e:
            print(f"Error testing {name}: {e}")
    
    return results


def demonstrate_execution_engine():
    """Demonstrate the execution engine with optimization."""
    print("\n=== Execution Engine Demonstration ===\n")
    
    # Create execution engine
    engine = ExecutionEngine(enable_optimization=True)
    
    # Create sample market data
    market_data = create_sample_market_data("AAPL", 100)
    
    # Execute order with optimization
    try:
        result = engine.execute_order(
            symbol="AAPL",
            order_size=100000,
            side=OrderSide.BUY,
            urgency=UrgencyLevel.MEDIUM,
            market_data=market_data
        )
        
        print(f"Optimized Execution Result:")
        print(f"Strategy Used: {result.metrics.get('selected_strategy', 'unknown')}")
        print(f"Total Cost: ${result.total_cost:,.2f}")
        print(f"Implementation Shortfall: {result.implementation_shortfall:.4f}%")
        print(f"Number of Slices: {len(result.slices)}")
        
        # Show execution schedule
        print(f"\nExecution Schedule:")
        for i, slice_data in enumerate(result.slices):
            print(f"  Slice {i+1}: {slice_data.size:,.0f} shares at ${slice_data.price:.2f}")
        
    except Exception as e:
        print(f"Error in execution engine: {e}")


def demonstrate_market_impact():
    """Demonstrate market impact modeling."""
    print("\n=== Market Impact Modeling Demonstration ===\n")
    
    # Create market impact estimator
    estimator = MarketImpactEstimator()
    
    # Create sample market conditions
    market_conditions = MarketConditions(
        volatility=0.025,
        spread=0.015,
        volume=1000000,
        order_book_depth=5000000,
        time_of_day=0.5,  # Mid-day
        market_stress=0.3
    )
    
    # Test different order sizes
    order_sizes = [10000, 50000, 100000, 500000]
    
    print("Market Impact Analysis:")
    print(f"Market Conditions: Vol={market_conditions.volatility:.3f}, "
          f"Spread={market_conditions.spread:.3f}, "
          f"Volume={market_conditions.volume:,.0f}")
    print()
    
    for order_size in order_sizes:
        print(f"Order Size: {order_size:,.0f} shares")
        
        # Get impact estimates from all models
        impact_results = estimator.compare_models(
            order_size=order_size,
            market_conditions=market_conditions
        )
        
        for model_name, result in impact_results.items():
            if 'error' not in result:
                print(f"  {model_name}: {result['total_impact']:.4f} price impact")
            else:
                print(f"  {model_name}: Error - {result['error']}")
        
        print()


def demonstrate_analytics():
    """Demonstrate analytics and performance metrics."""
    print("\n=== Analytics Demonstration ===\n")
    
    # Create execution engine
    engine = ExecutionEngine(enable_optimization=False)
    
    # Simulate some executions
    market_data = create_sample_market_data("AAPL", 50)
    
    # Execute a few orders to build history
    for i in range(3):
        try:
            result = engine.execute_order(
                symbol="AAPL",
                order_size=10000 + i * 5000,
                side=OrderSide.BUY if i % 2 == 0 else OrderSide.SELL,
                urgency=UrgencyLevel.MEDIUM,
                market_data=market_data,
                strategy="twap"
            )
            print(f"Executed order {i+1}: {result.metrics.get('selected_strategy', 'unknown')}")
        except Exception as e:
            print(f"Error executing order {i+1}: {e}")
    
    # Get analytics
    try:
        analytics = engine.get_execution_analytics()
        print(f"\nExecution Analytics:")
        print(f"Total Executions: {analytics.get('total_executions', 0)}")
        print(f"Total Volume: {analytics.get('total_volume', 0):,.0f}")
        print(f"Average Implementation Shortfall: {analytics.get('avg_implementation_shortfall', 0):.4f}%")
        
        # Strategy performance
        strategy_perf = analytics.get('strategy_performance', {})
        if strategy_perf:
            print(f"\nStrategy Performance:")
            for strategy, metrics in strategy_perf.items():
                print(f"  {strategy}: {metrics.get('count', 0)} orders, "
                      f"avg shortfall: {metrics.get('avg_shortfall', 0):.4f}%")
        
    except Exception as e:
        print(f"Error getting analytics: {e}")


def main():
    """Main demonstration function."""
    print("Execution Intelligence API - Basic Usage Demonstration")
    print("=" * 60)
    
    try:
        # Demonstrate core functionality
        demonstrate_strategies()
        demonstrate_execution_engine()
        demonstrate_market_impact()
        demonstrate_analytics()
        
        print("\n" + "=" * 60)
        print("Demonstration completed successfully!")
        print("\nTo run the full API server:")
        print("  uvicorn src.api.main:app --reload")
        print("\nTo view interactive documentation:")
        print("  http://localhost:8000/docs")
        
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()



