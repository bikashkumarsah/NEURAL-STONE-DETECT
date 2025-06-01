"""
Kaggle Training Package for Kidney Stone Detection
Contains AlexNet and Faster R-CNN models
"""

__version__ = "1.0.0"
__author__ = "Kidney Stone Detection Team"

# Make imports available at package level
try:
    from .alexnet_counting_model import AlexNetCounting
    from .rcnn_model import FasterRCNNKidneyStone
    
    __all__ = ['AlexNetCounting', 'FasterRCNNKidneyStone']
    
except ImportError as e:
    print(f"Warning: Could not import some models: {e}")
    __all__ = [] 