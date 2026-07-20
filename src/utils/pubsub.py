"""
Publish-Subscribe message broker for inter-thread communication.

This module provides a thread-safe message broker that allows different
components (sensors, estimators, SLAM) to communicate asynchronously.
"""

import threading
from typing import Callable, Dict, List, Any
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class MessageBroker:
    """Thread-safe publish-subscribe message broker."""

    def __init__(self):
        self._subscribers: Dict[str, List[Callable]] = defaultdict(list)
        self._lock = threading.Lock()

    def subscribe(self, topic: str, callback: Callable[[Any], None]):
        """
        Subscribe to a topic.

        Args:
            topic: Topic name to subscribe to
            callback: Function to call when message is published to topic
        """
        with self._lock:
            self._subscribers[topic].append(callback)
            logger.debug(f"Subscribed to topic: {topic}")

    def unsubscribe(self, topic: str, callback: Callable[[Any], None]):
        """
        Unsubscribe from a topic.

        Args:
            topic: Topic name to unsubscribe from
            callback: Callback function to remove
        """
        with self._lock:
            if callback in self._subscribers[topic]:
                self._subscribers[topic].remove(callback)
                logger.debug(f"Unsubscribed from topic: {topic}")

    def publish(self, topic: str, message: Any):
        """
        Publish a message to a topic.

        Args:
            topic: Topic name to publish to
            message: Message data to publish
        """
        with self._lock:
            subscribers = self._subscribers[topic].copy()

        for callback in subscribers:
            try:
                callback(message)
            except Exception as e:
                logger.error(f"Error in subscriber callback for topic {topic}: {e}")

    def get_topics(self) -> List[str]:
        """Get list of all topics with subscribers."""
        with self._lock:
            return list(self._subscribers.keys())
