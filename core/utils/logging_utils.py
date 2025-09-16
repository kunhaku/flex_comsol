"""Logging utilities for the project."""
import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import datetime
import numpy as np

def setup_logger(
    name: str,
    log_level: int = logging.INFO,
    log_file: Optional[Path] = None,
    console: bool = True
) -> logging.Logger:
    """Set up a logger with both file and console handlers.
    
    Args:
        name: Name of the logger
        log_level: Logging level (e.g., logging.INFO, logging.DEBUG)
        log_file: Path to log file. If None, only console logging is used.
        console: Whether to enable console logging
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    
    # Clear existing handlers to avoid duplicate logs
    logger.handlers = []
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Add file handler if log file is specified
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    # Add console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    return logger

class NumpyEncoder(logging.Formatter):
    """Custom formatter to handle numpy arrays in log messages."""
    def format(self, record):
        import numpy as np
        if isinstance(record.msg, (np.ndarray, np.generic)):
            if record.msg.size > 10:  # Truncate large arrays
                record.msg = f"{type(record.msg).__name__} shape={record.msg.shape} dtype={record.msg.dtype} (truncated)"
            else:
                record.msg = str(record.msg)
        return super().format(record)

def log_execution_time(logger: logging.Logger):
    """Decorator to log the execution time of a function."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            start_time = datetime.datetime.now()
            logger.debug(f"Starting {func.__name__}")
            
            try:
                result = func(*args, **kwargs)
                elapsed = (datetime.datetime.now() - start_time).total_seconds()
                logger.info(f"{func.__name__} completed in {elapsed:.4f} seconds")
                return result
            except Exception as e:
                logger.error(f"Error in {func.__name__}: {str(e)}", exc_info=True)
                raise
                
        return wrapper
    return decorator

def log_array_stats(
    logger: logging.Logger,
    name: str,
    array: np.ndarray,
    level: int = logging.DEBUG
):
    """Log statistics about a numpy array."""
    if not isinstance(array, np.ndarray):
        logger.log(level, f"{name}: Not a numpy array")
        return
        
    stats = {
        'shape': array.shape,
        'dtype': array.dtype,
        'min': np.min(array) if array.size > 0 else None,
        'max': np.max(array) if array.size > 0 else None,
        'mean': np.mean(array) if array.size > 0 else None,
        'is_finite': np.all(np.isfinite(array)) if array.size > 0 else None
    }
    
    logger.log(level, f"{name} stats: {stats}")
