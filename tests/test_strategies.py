"""
Tests for execution strategies.
"""

import pytest
import pandas as pd
from datetime import datetime, timedelta

from src.core.strategies import (
    MarketOrderStrategy,
    TWAPStrategy,
    VWAPStrategy,
    POVStrategy,
    MarketData,
    OrderSide,
    UrgencyLevel
)


@pytest.fixture
def sample_market_data():
    """Create sample market data for testing."""
    data = []
    base_price = 100.0
    
    for i in range(50):
        timestamp = datetime.now() + timedelta(minutes=i)
        data.append(MarketData(
            timestamp=timestamp,
            bid_price=base_price - 0.01,
            ask_price=base_price + 0.01,
            bid_size=1000000,
            ask_size=1000000,
            last_price=base_price,
            volume=500000 + i * 1000,
            volatility=0.02,
            spread=0.02,
            order_book_imbalance=0.1
        ))
        base_price += 0.001
    
    return data


def test_market_order_strategy(sample_market_data):
    """Test market order strategy execution."""
    strategy = MarketOrderStrategy()
    
    result = strategy.execute(
        symbol="AAPL",
        order_size=10000,
        side=OrderSide.BUY,
        urgency=UrgencyLevel.MEDIUM,
        market_data=sample_market_data
    )
    
    assert result.total_cost > 0
    assert len(result.slices) == 1
    assert result.slices[0].size == 10000
    assert result.slices[0].order_type == "market"


def test_twap_strategy(sample_market_data):
    """Test TWAP strategy execution."""
    strategy = TWAPStrategy()
    
    result = strategy.execute(
        symbol="AAPL",
        order_size=10000,
        side=OrderSide.BUY,
        urgency=UrgencyLevel.MEDIUM,
        market_data=sample_market_data
    )
    
    assert result.total_cost > 0
    assert len(result.slices) > 1
    assert all(slice_data.order_type == "limit" for slice_data in result.slices)


def test_vwap_strategy(sample_market_data):
    """Test VWAP strategy execution."""
    strategy = VWAPStrategy()
    
    result = strategy.execute(
        symbol="AAPL",
        order_size=10000,
        side=OrderSide.BUY,
        urgency=UrgencyLevel.MEDIUM,
        market_data=sample_market_data
    )
    
    assert result.total_cost > 0
    assert len(result.slices) > 0
    assert result.metrics.get("volume_weighted") is True


def test_pov_strategy(sample_market_data):
    """Test POV strategy execution."""
    strategy = POVStrategy()
    
    result = strategy.execute(
        symbol="AAPL",
        order_size=10000,
        side=OrderSide.BUY,
        urgency=UrgencyLevel.MEDIUM,
        market_data=sample_market_data
    )
    
    assert result.total_cost > 0
    assert len(result.slices) > 0
    assert result.metrics.get("volume_based") is True


def test_urgency_adjustments(sample_market_data):
    """Test that urgency levels affect execution."""
    strategy = TWAPStrategy()
    
    # Low urgency should result in more slices
    low_result = strategy.execute(
        symbol="AAPL",
        order_size=10000,
        side=OrderSide.BUY,
        urgency=UrgencyLevel.LOW,
        market_data=sample_market_data
    )
    
    # High urgency should result in fewer slices
    high_result = strategy.execute(
        symbol="AAPL",
        order_size=10000,
        side=OrderSide.BUY,
        urgency=UrgencyLevel.HIGH,
        market_data=sample_market_data
    )
    
    assert len(low_result.slices) >= len(high_result.slices)


def test_implementation_shortfall_calculation(sample_market_data):
    """Test implementation shortfall calculation."""
    strategy = MarketOrderStrategy()
    
    result = strategy.execute(
        symbol="AAPL",
        order_size=10000,
        side=OrderSide.BUY,
        urgency=UrgencyLevel.MEDIUM,
        market_data=sample_market_data
    )
    
    # Implementation shortfall should be calculated
    assert hasattr(result, 'implementation_shortfall')
    assert isinstance(result.implementation_shortfall, (int, float))



