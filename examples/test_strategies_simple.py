"""
Simple Strategy Testing - Step by Step

This file shows you how to test each execution strategy
and understand what the results mean.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.strategies import (
    MarketOrderStrategy, TWAPStrategy, VWAPStrategy, POVStrategy,
    OrderSide, UrgencyLevel, MarketData
)
import pandas as pd
from datetime import datetime, timedelta
import numpy as np

def create_simple_market_data():
    """Create simple market data for testing."""
    market_data = []
    base_price = 100.0
    
    for i in range(10):  # 10 data points
        timestamp = datetime.now() + timedelta(minutes=i)
        price = base_price + i * 0.1  # Slight upward trend
        
        # Simple bid-ask spread
        spread = price * 0.002  # 0.2% spread
        bid_price = price - spread / 2
        ask_price = price + spread / 2
        
        market_data.append(MarketData(
            timestamp=pd.Timestamp(timestamp),
            bid_price=bid_price,
            ask_price=ask_price,
            bid_size=1000.0,
            ask_size=1000.0,
            last_price=price,
            volume=50000.0,
            volatility=0.02,
            spread=spread,
            order_book_imbalance=0.0
        ))
    
    return market_data

def test_market_order():
    """Test Market Order Strategy."""
    print("=== TESTING MARKET ORDER STRATEGY ===")
    
    # 1. Create the strategy
    strategy = MarketOrderStrategy()
    print(f"✓ Created {strategy.name}")
    
    # 2. Set up test parameters
    symbol = "TEST"
    order_size = 10000  # $10K order
    side = OrderSide.BUY
    urgency = UrgencyLevel.HIGH
    market_data = create_simple_market_data()
    
    print(f"✓ Order: Buy ${order_size:,} of {symbol}")
    print(f"✓ Urgency: {urgency.value}")
    print(f"✓ Market data points: {len(market_data)}")
    
    # 3. Execute the strategy
    try:
        result = strategy.execute(symbol, order_size, side, urgency, market_data)
        print("✓ Strategy executed successfully!")
        
        # 4. Analyze results
        print(f"\nRESULTS:")
        print(f"  Total Cost: ${result.total_cost:,.2f}")
        print(f"  Implementation Shortfall: {result.implementation_shortfall:.4f}%")
        print(f"  Number of Slices: {len(result.slices)}")
        
        # 5. What this means
        print(f"\nWHAT THIS MEANS:")
        print(f"  • You paid ${result.total_cost:,.2f} for ${order_size:,} worth of stock")
        print(f"  • Implementation shortfall of {result.implementation_shortfall:.4f}% means")
        print(f"    you paid {result.implementation_shortfall:.4f}% more than the benchmark price")
        print(f"  • {len(result.slices)} slice(s) means the order was executed in {len(result.slices)} piece(s)")
        
        if len(result.slices) == 1:
            print(f"  • Single slice = immediate execution (fast but potentially costly)")
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_twap_strategy():
    """Test TWAP Strategy."""
    print("\n=== TESTING TWAP STRATEGY ===")
    
    # 1. Create the strategy
    strategy = TWAPStrategy()
    print(f"✓ Created {strategy.name}")
    
    # 2. Set up test parameters
    symbol = "TEST"
    order_size = 50000  # $50K order
    side = OrderSide.SELL
    urgency = UrgencyLevel.MEDIUM
    market_data = create_simple_market_data()
    
    print(f"✓ Order: Sell ${order_size:,} of {symbol}")
    print(f"✓ Urgency: {urgency.value}")
    print(f"✓ Market data points: {len(market_data)}")
    
    # 3. Execute the strategy
    try:
        result = strategy.execute(symbol, order_size, side, urgency, market_data)
        print("✓ Strategy executed successfully!")
        
        # 4. Analyze results
        print(f"\nRESULTS:")
        print(f"  Total Cost: ${result.total_cost:,.2f}")
        print(f"  Implementation Shortfall: {result.implementation_shortfall:.4f}%")
        print(f"  Number of Slices: {len(result.slices)}")
        
        # 5. Show slice details
        print(f"\nSLICE DETAILS:")
        total_size = 0
        for i, slice_exec in enumerate(result.slices):
            total_size += slice_exec.size
            print(f"  Slice {i+1}: ${slice_exec.size:,.0f} at ${slice_exec.price:.2f}")
        
        print(f"  Total executed: ${total_size:,.0f}")
        
        # 6. What this means
        print(f"\nWHAT THIS MEANS:")
        print(f"  • TWAP broke your ${order_size:,} order into {len(result.slices)} pieces")
        print(f"  • Each piece was executed at different times to minimize market impact")
        print(f"  • Slower execution but potentially better average price")
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_vwap_strategy():
    """Test VWAP Strategy."""
    print("\n=== TESTING VWAP STRATEGY ===")
    
    # 1. Create the strategy
    strategy = VWAPStrategy()
    print(f"✓ Created {strategy.name}")
    
    # 2. Set up test parameters
    symbol = "TEST"
    order_size = 30000  # $30K order
    side = OrderSide.BUY
    urgency = UrgencyLevel.LOW
    market_data = create_simple_market_data()
    
    print(f"✓ Order: Buy ${order_size:,} of {symbol}")
    print(f"✓ Urgency: {urgency.value}")
    print(f"✓ Market data points: {len(market_data)}")
    
    # 3. Execute the strategy
    try:
        result = strategy.execute(symbol, order_size, side, urgency, market_data)
        print("✓ Strategy executed successfully!")
        
        # 4. Analyze results
        print(f"\nRESULTS:")
        print(f"  Total Cost: ${result.total_cost:,.2f}")
        print(f"  Implementation Shortfall: {result.implementation_shortfall:.4f}%")
        print(f"  Number of Slices: {len(result.slices)}")
        
        # 5. Show slice details
        print(f"\nSLICE DETAILS:")
        for i, slice_exec in enumerate(result.slices):
            percentage = (slice_exec.size / order_size) * 100
            print(f"  Slice {i+1}: ${slice_exec.size:,.0f} ({percentage:.1f}%) at ${slice_exec.price:.2f}")
        
        # 6. What this means
        print(f"\nWHAT THIS MEANS:")
        print(f"  • VWAP adjusts slice sizes based on market volume patterns")
        print(f"  • Higher volume periods get larger slices")
        print(f"  • Lower volume periods get smaller slices")
        print(f"  • Often provides the best execution quality")
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_pov_strategy():
    """Test POV Strategy."""
    print("\n=== TESTING POV STRATEGY ===")
    
    # 1. Create the strategy
    strategy = POVStrategy()
    print(f"✓ Created {strategy.name}")
    
    # 2. Set up test parameters
    symbol = "TEST"
    order_size = 40000  # $40K order
    side = OrderSide.BUY
    urgency = UrgencyLevel.MEDIUM
    market_data = create_simple_market_data()
    pov_percentage = 0.05  # 5% of market volume
    
    print(f"✓ Order: Buy ${order_size:,} of {symbol}")
    print(f"✓ POV Percentage: {pov_percentage*100}%")
    print(f"✓ Urgency: {urgency.value}")
    print(f"✓ Market data points: {len(market_data)}")
    
    # 3. Execute the strategy
    try:
        result = strategy.execute(
            symbol, order_size, side, urgency, market_data, 
            pov_percentage=pov_percentage
        )
        print("✓ Strategy executed successfully!")
        
        # 4. Analyze results
        print(f"\nRESULTS:")
        print(f"  Total Cost: ${result.total_cost:,.2f}")
        print(f"  Implementation Shortfall: {result.implementation_shortfall:.4f}%")
        print(f"  Number of Slices: {len(result.slices)}")
        
        # 5. Show slice details
        print(f"\nSLICE DETAILS:")
        for i, slice_exec in enumerate(result.slices):
            percentage = (slice_exec.size / order_size) * 100
            print(f"  Slice {i+1}: ${slice_exec.size:,.0f} ({percentage:.1f}%) at ${slice_exec.price:.2f}")
        
        # 6. What this means
        print(f"\nWHAT THIS MEANS:")
        print(f"  • POV maintains consistent market presence ({pov_percentage*100}% of volume)")
        print(f"  • Slice sizes vary with market volume")
        print(f"  • Predictable market impact")
        print(f"  • Good for maintaining anonymity")
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def compare_all_strategies():
    """Compare all strategies for the same order."""
    print("\n=== COMPARING ALL STRATEGIES ===")
    
    # Same order parameters
    symbol = "TEST"
    order_size = 20000  # $20K order
    side = OrderSide.BUY
    urgency = UrgencyLevel.MEDIUM
    market_data = create_simple_market_data()
    
    strategies = [
        ("Market Order", MarketOrderStrategy()),
        ("TWAP", TWAPStrategy()),
        ("VWAP", VWAPStrategy()),
        ("POV", POVStrategy())
    ]
    
    results = []
    
    for name, strategy in strategies:
        try:
            if isinstance(strategy, POVStrategy):
                result = strategy.execute(symbol, order_size, side, urgency, market_data, pov_percentage=0.05)
            else:
                result = strategy.execute(symbol, order_size, side, urgency, market_data)
            
            results.append((name, result))
            print(f"✓ {name}: Success")
            
        except Exception as e:
            print(f"✗ {name}: Error - {e}")
            continue
    
    if results:
        print(f"\nCOMPARISON RESULTS:")
        print(f"{'Strategy':<15} {'Cost':<12} {'Shortfall':<12} {'Slices':<8}")
        print("-" * 50)
        
        for name, result in results:
            print(f"{name:<15} ${result.total_cost:<11,.0f} {result.implementation_shortfall:<11.4f}% {len(result.slices):<8}")
        
        print(f"\nWHAT TO LOOK FOR:")
        print(f"• Cost: Lower is better (less money spent)")
        print(f"• Shortfall: Lower is better (closer to benchmark price)")
        print(f"• Slices: More slices = less market impact but slower execution")
        
        # Find best strategy
        best_cost = min(results, key=lambda x: x[1].total_cost)
        best_shortfall = min(results, key=lambda x: x[1].implementation_shortfall)
        
        print(f"\nBEST PERFORMANCE:")
        print(f"• Lowest Cost: {best_cost[0]} (${best_cost[1].total_cost:,.2f})")
        print(f"• Best Price: {best_shortfall[0]} ({best_shortfall[1].implementation_shortfall:.4f}%)")

def main():
    """Run all tests."""
    print("EXECUTION INTELLIGENCE API - SIMPLE STRATEGY TESTING")
    print("=" * 60)
    print("This will test each execution strategy step by step")
    print("and show you what the results mean.")
    print()
    
    # Test each strategy individually
    test_market_order()
    test_twap_strategy()
    test_vwap_strategy()
    test_pov_strategy()
    
    # Compare all strategies
    compare_all_strategies()
    
    print("\n" + "=" * 60)
    print("TESTING COMPLETE!")
    print("=" * 60)
    print("Key things you learned:")
    print("1. Each strategy has different trade-offs")
    print("2. Market Order = Fast but potentially costly")
    print("3. TWAP = Balanced time-based execution")
    print("4. VWAP = Volume-aware execution")
    print("5. POV = Consistent market presence")
    print()
    print("6. Implementation Shortfall measures cost vs. benchmark")
    print("7. More slices = less market impact but slower execution")
    print("8. Choose strategy based on your priorities (speed vs. cost)")

if __name__ == "__main__":
    main()
