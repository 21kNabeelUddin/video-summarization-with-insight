"""
Example usage script for video summarization
"""
from pathlib import Path
from main import VideoSummarizationPipeline

def example_basic_usage():
    """Basic usage example"""
    print("Example 1: Basic Usage")
    print("-" * 50)
    
    # Initialize pipeline
    pipeline = VideoSummarizationPipeline()
    
    # Process video
    results = pipeline.process_video(
        input_video_path='path/to/your/video.mp4',
        output_dir='output',
        save_intermediate=False
    )
    
    if results['success']:
        print(f"Success! Composite saved to: {results['composite_frame_path']}")
    else:
        print(f"Failed: {results.get('message')}")


def example_with_intermediate_files():
    """Example with intermediate file saving"""
    print("\nExample 2: Save Intermediate Files")
    print("-" * 50)
    
    pipeline = VideoSummarizationPipeline()
    
    results = pipeline.process_video(
        input_video_path='path/to/your/video.mp4',
        output_dir='output_detailed',
        save_intermediate=True  # Save background, crops, comparison
    )
    
    print(f"Results saved to: {results['composite_frame_path']}")


def example_batch_processing():
    """Example: Process multiple videos"""
    print("\nExample 3: Batch Processing")
    print("-" * 50)
    
    pipeline = VideoSummarizationPipeline()
    
    video_dir = Path('videos')
    video_files = list(video_dir.glob('*.mp4'))
    
    for video_path in video_files:
        print(f"\nProcessing: {video_path.name}")
        
        results = pipeline.process_video(
            input_video_path=str(video_path),
            output_dir=f'output/{video_path.stem}'
        )
        
        if results['success']:
            print(f"✓ {video_path.name} processed successfully")
        else:
            print(f"✗ {video_path.name} failed")


if __name__ == '__main__':
    print("="*60)
    print("Person-Centric Video Summarization - Examples")
    print("="*60)
    
    # Uncomment the example you want to run:
    
    # example_basic_usage()
    # example_with_intermediate_files()
    # example_batch_processing()
    
    print("\nTo use:")
    print("1. Edit this file and set your video path")
    print("2. Uncomment one of the example functions")
    print("3. Run: python examples.py")
    print("\nOr use the command line:")
    print("python main.py --input your_video.mp4 --output output/")
