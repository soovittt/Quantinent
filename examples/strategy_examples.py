"""
Execution Strategy Examples - Understanding How Each Strategy Works

This file demonstrates each execution strategy with practical examples
and shows how to interpret the results.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.core.strategies import (
    MarketOrderStrategy, TWAPStrategy, VWAPStrategy, POVStrategy,
    OrderSide, UrgencyLevel, MarketData
)

def create_sample_market_data(symbol: str, days: int = 5) -> list[MarketData]:
    """
    Create realistic market data for demonstration.
    
    This simulates what you'd get from a real market data feed.
    """
    market_data = []
    base_price = 150.0  # Starting price
    base_time = datetime.now() - timedelta(days=days)
    
    for i in range(days * 24 * 60):  # Minute-by-minute data for 5 days
        timestamp = base_time + timedelta(minutes=i)
        
        # Simulate realistic price movements
        noise = np.random.normal(0, 0.001)  # Small random noise
        trend = 0.0001 * i  # Slight upward trend
        price = base_price * (1 + noise + trend)
        
        # Simulate bid-ask spread
        spread = price * 0.001  # 0.1% spread
        bid_price = price - spread / 2
        ask_price = price + spread / 2
        
        # Simulate order book sizes
        bid_size = np.random.uniform(1000, 10000)
        ask_size = np.random.uniform(1000, 10000)
        
        # Simulate volume and volatility
        volume = np.random.uniform(10000, 100000)
        volatility = np.random.uniform(0.01, 0.03)  # 1-3% volatility
        
        # Calculate order book imbalance
        order_book_imbalance = (bid_size - ask_size) / (bid_size + ask_size)
        
        market_data.append(MarketData(
            timestamp=pd.Timestamp(timestamp),
            bid_price=bid_price,
            ask_price=ask_price,
            bid_size=bid_size,
            ask_size=ask_size,
            last_price=price,
            volume=volume,
            volatility=volatility,
            spread=spread,
            order_book_imbalance=order_book_imbalance
        ))
    
    return market_data

def demonstrate_market_order_strategy():
    """
    Example 1: Market Order Strategy
    
    When to use: Urgent orders where speed is critical
    Trade-off: Higher cost but immediate execution
    """
    print("=" * 60)
    print("EXAMPLE 1: MARKET ORDER STRATEGY")
    print("=" * 60)
    
    # Create strategy
    strategy = MarketOrderStrategy()
    
    # Sample order: Buy $1M worth of AAPL urgently
    symbol = "AAPL"
    order_size = 1000000  # $1M
    side = OrderSide.BUY
    urgency = UrgencyLevel.URGENT
    
    # Get market data
    market_data = create_sample_market_data(symbol, days=1)
    
    # Execute strategy
    result = strategy.execute(symbol, order_size, side, urgency, market_data)
    
    # Interpret results
    print(f"Order: Buy ${order_size:,.0f} of {symbol}")
    print(f"Strategy: {strategy.name}")
    print(f"Urgency: {urgency.value}")
    print()
    
    print("EXECUTION RESULTS:")
    print(f"Total Cost: ${result.total_cost:,.2f}")
    print(f"Implementation Shortfall: {result.implementation_shortfall:.4f}%")
    print(f"Number of Slices: {len(result.slices)}")
    print()
    
    print("SLICE DETAILS:")
    for i, slice_exec in enumerate(result.slices):
        print(f"  Slice {i+1}:")
        print(f"    Size: ${slice_exec.size:,.0f}")
        print(f"    Price: ${slice_exec.price:.2f}")
        print(f"    Order Type: {slice_exec.order_type}")
        print(f"    Expected Cost: ${slice_exec.expected_cost:,.2f}")
        print()
    
    print("METRICS:")
    for key, value in result.metrics.items():
        print(f"  {key}: {value:.6f}")
    print()
    
    # What this means:
    print("INTERPRETATION:")
    print("• Market Order executed immediately at current market price")
    print("• Single slice means all $1M was bought at once")
    print("• Implementation shortfall shows cost vs. benchmark price")
    print("• Higher cost due to market impact of large order")
    print("• Suitable for urgent situations where timing > cost")

def demonstrate_twap_strategy():
    """
    Example 2: TWAP Strategy (Time-Weighted Average Price)
    
    When to use: Large orders where you want to minimize market impact
    Trade-off: Slower execution but better average price
    """
    print("=" * 60)
    print("EXAMPLE 2: TWAP STRATEGY")
    print("=" * 60)
    
    strategy = TWAPStrategy()
    
    # Sample order: Buy $5M worth of AAPL over time
    symbol = "AAPL"
    order_size = 5000000  # $5M
    side = OrderSide.BUY
    urgency = UrgencyLevel.MEDIUM
    
    market_data = create_sample_market_data(symbol, days=2)
    
    result = strategy.execute(symbol, order_size, side, urgency, market_data)
    
    print(f"Order: Buy ${order_size:,.0f} of {symbol}")
    print(f"Strategy: {strategy.name}")
    print(f"Urgency: {urgency.value}")
    print()
    
    print("EXECUTION RESULTS:")
    print(f"Total Cost: ${result.total_cost:,.2f}")
    print(f"Implementation Shortfall: {result.implementation_shortfall:.4f}%")
    print(f"Number of Slices: {len(result.slices)}")
    print()
    
    print("SLICE DETAILS:")
    total_executed = 0
    for i, slice_exec in enumerate(result.slices):
        total_executed += slice_exec.size
        print(f"  Slice {i+1}:")
        print(f"    Size: ${slice_exec.size:,.0f} ({slice_exec.size/order_size*100:.1f}%)")
        print(f"    Price: ${slice_exec.price:.2f}")
        print(f"    Order Type: {slice_exec.order_type}")
        print(f"    Expected Cost: ${slice_exec.expected_cost:,.2f}")
        print()
    
    print("METRICS:")
    for key, value in result.metrics.items():
        print(f"  {key}: {value:.6f}")
    print()
    
    print("INTERPRETATION:")
    print("• TWAP breaks order into equal-sized pieces over time")
    print("• Multiple slices spread execution across time periods")
    print("• Each slice is smaller, reducing market impact")
    print("• Better average price but slower execution")
    print("• Good for large orders where you can afford to wait")

def demonstrate_vwap_strategy():
    """
    Example 3: VWAP Strategy (Volume-Weighted Average Price)
    
    When to use: Orders where you want to match market volume patterns
    Trade-off: More complex but often better execution
    """
    print("=" * 60)
    print("EXAMPLE 3: VWAP STRATEGY")
    print("=" * 60)
    
    strategy = VWAPStrategy()
    
    # Sample order: Sell $3M worth of AAPL
    symbol = "AAPL"
    order_size = 3000000  # $3M
    side = OrderSide.SELL
    urgency = UrgencyLevel.LOW
    
    market_data = create_sample_market_data(symbol, days=3)
    
    result = strategy.execute(symbol, order_size, side, urgency, market_data)
    
    print(f"Order: Sell ${order_size:,.0f} of {symbol}")
    print(f"Strategy: {strategy.name}")
    print(f"Urgency: {urgency.value}")
    print()
    
    print("EXECUTION RESULTS:")
    print(f"Total Cost: ${result.total_cost:,.2f}")
    print(f"Implementation Shortfall: {result.implementation_shortfall:.4f}%")
    print(f"Number of Slices: {len(result.slices)}")
    print()
    
    print("SLICE DETAILS:")
    for i, slice_exec in enumerate(result.slices):
        print(f"  Slice {i+1}:")
        print(f"    Size: ${slice_exec.size:,.0f} ({slice_exec.size/order_size*100:.1f}%)")
        print(f"    Price: ${slice_exec.price:.2f}")
        print(f"    Order Type: {slice_exec.order_type}")
        print(f"    Expected Cost: ${slice_exec.expected_cost:,.2f}")
        print()
    
    print("METRICS:")
    for key, value in result.metrics.items():
        print(f"  {key}: {value:.6f}")
    print()
    
    print("INTERPRETATION:")
    print("• VWAP adjusts slice sizes based on market volume")
    print("• Higher volume periods get larger slices")
    print("• Lower volume periods get smaller slices")
    print("• Better execution during normal market hours")
    print("• Avoids thin liquidity periods")

def demonstrate_pov_strategy():
    """
    Example 4: POV Strategy (Percentage of Volume)
    
    When to use: When you want to be a consistent percentage of market volume
    Trade-off: Predictable market impact but variable execution time
    """
    print("=" * 60)
    print("EXAMPLE 4: POV STRATEGY")
    print("=" * 60)
    
    strategy = POVStrategy()
    
    # Sample order: Buy $2M worth of AAPL at 10% of market volume
    symbol = "AAPL"
    order_size = 2000000  # $2M
    side = OrderSide.BUY
    urgency = UrgencyLevel.MEDIUM
    
    market_data = create_sample_market_data(symbol, days=1)
    
    # POV-specific parameter
    pov_percentage = 0.10  # 10% of market volume
    
    result = strategy.execute(
        symbol, order_size, side, urgency, market_data, 
        pov_percentage=pov_percentage
    )
    
    print(f"Order: Buy ${order_size:,.0f} of {symbol}")
    print(f"Strategy: {strategy.name}")
    print(f"POV Percentage: {pov_percentage*100}%")
    print(f"Urgency: {urgency.value}")
    print()
    
    print("EXECUTION RESULTS:")
    print(f"Total Cost: ${result.total_cost:,.2f}")
    print(f"Implementation Shortfall: {result.implementation_shortfall:.4f}%")
    print(f"Number of Slices: {len(result.slices)}")
    print()
    
    print("SLICE DETAILS:")
    for i, slice_exec in enumerate(result.slices):
        print(f"  Slice {i+1}:")
        print(f"    Size: ${slice_exec.size:,.0f} ({slice_exec.size/order_size*100:.1f}%)")
        print(f"    Price: ${slice_exec.price:.2f}")
        print(f"    Order Type: {slice_exec.order_type}")
        print(f"    Expected Cost: ${slice_exec.expected_cost:,.2f}")
        print()
    
    print("METRICS:")
    for key, value in result.metrics.items():
        print(f"  {key}: {value:.6f}")
    print()
    
    print("INTERPRETATION:")
    print("• POV maintains consistent market presence")
    print("• Slice sizes vary with market volume")
    print("• Predictable market impact (always 10% of volume)")
    print("• Execution time depends on market conditions")
    print("• Good for maintaining anonymity")

def compare_strategies():
    """
    Compare all strategies side by side for the same order.
    """
    print("=" * 60)
    print("STRATEGY COMPARISON")
    print("=" * 60)
    
    # Same order parameters
    symbol = "AAPL"
    order_size = 1000000  # $1M
    side = OrderSide.BUY
    urgency = UrgencyLevel.MEDIUM
    market_data = create_sample_market_data(symbol, days=1)
    
    strategies = [
        MarketOrderStrategy(),
        TWAPStrategy(),
        VWAPStrategy(),
        POVStrategy()
    ]
    
    results = []
    
    for strategy in strategies:
        try:
            if isinstance(strategy, POVStrategy):
                result = strategy.execute(symbol, order_size, side, urgency, market_data, pov_percentage=0.05)
            else:
                result = strategy.execute(symbol, order_size, side, urgency, market_data)
            
            results.append((strategy.name, result))
        except Exception as e:
            print(f"Error with {strategy.name}: {e}")
            continue
    
    print(f"Order: Buy ${order_size:,.0f} of {symbol}")
    print(f"Urgency: {urgency.value}")
    print()
    
    print(f"{'Strategy':<20} {'Cost':<15} {'Shortfall':<12} {'Slices':<8}")
    print("-" * 60)
    
    for name, result in results:
        print(f"{name:<20} ${result.total_cost:<14,.0f} {result.implementation_shortfall:<11.4f}% {len(result.slices):<8}")
    
    print()
    print("INTERPRETATION:")
    print("• Market Order: Fastest, highest cost")
    print("• TWAP: Balanced, predictable")
    print("• VWAP: Volume-aware, often best price")
    print("• POV: Consistent market presence")

def main():
    """Run all demonstrations."""
    print("EXECUTION INTELLIGENCE API - STRATEGY EXAMPLES")
    print("Understanding How Each Execution Strategy Works")
    print()
    
    # Run individual strategy examples
    demonstrate_market_order_strategy()
    demonstrate_twap_strategy()
    demonstrate_vwap_strategy()
    demonstrate_pov_strategy()
    
    # Compare all strategies
    compare_strategies()
    
    print("=" * 60)
    print("KEY TAKEAWAYS")
    print("=" * 60)
    print("1. Market Order: Speed over cost - use for urgent orders")
    print("2. TWAP: Time-based slicing - good for large orders over time")
    print("3. VWAP: Volume-aware slicing - often best execution quality")
    print("4. POV: Consistent market presence - good for anonymity")
    print()
    print("5. Implementation Shortfall: Lower is better (cost vs. benchmark)")
    print("6. Number of Slices: More slices = less market impact but slower")
    print("7. Total Cost: Includes all fees, slippage, and market impact")
    print()
    print("8. Choose strategy based on:")
    print("   - Order urgency")
    print("   - Order size")
    print("   - Market conditions")
    print("   - Cost vs. speed preferences")

if __name__ == "__main__":
    main()
