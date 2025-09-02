"""
FastAPI endpoints for the Execution Intelligence API.

This package provides REST API endpoints for executing trades,
optimizing execution strategies, and analyzing performance.
"""

from .main import app
from .models import (
    ExecutionRequest,
    ExecutionResponse,
    SlippageRequest,
    SlippageResponse,
    OptimizationRequest,
    OptimizationResponse
)

__all__ = [
    "app",
    "ExecutionRequest",
    "ExecutionResponse", 
    "SlippageRequest",
    "SlippageResponse",
    "OptimizationRequest",
    "OptimizationResponse"
]
