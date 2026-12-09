"""Public facade for the kiln_feed_stream subpackage."""

from .contracts import (
    DEFAULT_CLINKER_YIELD_RATIO,
    SENTINEL_READINGS,
    FeedSliceBatch,
    KilnFeedSample,
    StreamValidationError,
    is_finite_positive,
    is_sentinel_reading,
)
from .service import KilnFeedStreamService

__all__ = [
    "DEFAULT_CLINKER_YIELD_RATIO",
    "FeedSliceBatch",
    "KilnFeedSample",
    "KilnFeedStreamService",
    "SENTINEL_READINGS",
    "StreamValidationError",
    "is_finite_positive",
    "is_sentinel_reading",
]
