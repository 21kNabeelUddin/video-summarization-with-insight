"""
Quick test script to verify installation and basic functionality
"""
import sys
from pathlib import Path

def test_imports():
    """Test if all modules can be imported"""
    print("Testing module imports...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        import cv2
        print(f"✓ OpenCV {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV import failed: {e}")
        return False
    
    try:
        from ultralytics import YOLO
        print(f"✓ Ultralytics (YOLOv8)")
    except ImportError as e:
        print(f"✗ Ultralytics import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    print("\n✓ All core dependencies imported successfully!\n")
    return True


def test_modules():
    """Test if our custom modules can be imported"""
    print("Testing custom modules...")
    
    modules = [
        'config',
        'utils',
        'video_processor',
        'person_detector',
        'person_tracker',
        'person_extractor',
        'frame_compositor',
        'video_generator',
        'main'
    ]
    
    for module_name in modules:
        try:
            __import__(module_name)
            print(f"✓ {module_name}")
        except ImportError as e:
            print(f"✗ {module_name}: {e}")
            return False
    
    print("\n✓ All custom modules imported successfully!\n")
    return True


def test_yolo_model():
    """Test if YOLOv8 model can be loaded"""
    print("Testing YOLOv8 model loading...")
    
    try:
        from ultralytics import YOLO
        import config
        
        print(f"Loading model: {config.YOLO_MODEL}")
        model = YOLO(config.YOLO_MODEL)
        print(f"✓ YOLOv8 model loaded successfully!")
        print(f"  Model: {config.YOLO_MODEL}")
        print(f"  Classes: {len(model.names)}")
        
        return True
    except Exception as e:
        print(f"✗ YOLOv8 model loading failed: {e}")
        return False


def test_pipeline_init():
    """Test if pipeline can be initialized"""
    print("\nTesting pipeline initialization...")
    
    try:
        from main import VideoSummarizationPipeline
        
        pipeline = VideoSummarizationPipeline()
        print("✓ Pipeline initialized successfully!\n")
        
        return True
    except Exception as e:
        print(f"✗ Pipeline initialization failed: {e}")
        return False


def main():
    """Run all tests"""
    print("="*60)
    print("Video Summarization System - Installation Test")
    print("="*60 + "\n")
    
    # Test imports
    if not test_imports():
        print("\n✗ Dependency test failed!")
        print("Please run: pip install -r requirements.txt")
        return
    
    # Test custom modules
    if not test_modules():
        print("\n✗ Module test failed!")
        print("Please check that all files are in the src/ directory")
        return
    
    # Test YOLOv8 model
    if not test_yolo_model():
        print("\n✗ YOLOv8 model test failed!")
        print("The model will be downloaded on first use")
    
    # Test pipeline
    if not test_pipeline_init():
        print("\n✗ Pipeline test failed!")
        return
    
    print("="*60)
    print("✓ ALL TESTS PASSED!")
    print("="*60)
    print("\nYour system is ready to process videos!")
    print("\nNext steps:")
    print("1. Place your video file in the project directory")
    print("2. Run: python main.py --input your_video.mp4")
    print("3. Check the output/ directory for results")
    print("\nFor help: python main.py --help")


if __name__ == '__main__':
    main()
