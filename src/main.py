"""
Main pipeline for Person-Centric Video Summarization
"""
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse

# Import modules
import config
from video_processor import VideoProcessor
from person_detector import PersonDetector
from person_tracker import PersonTracker
from person_extractor import PersonExtractor
from frame_compositor import FrameCompositor
from video_generator import VideoGenerator


class VideoSummarizationPipeline:
    """Main pipeline for video summarization"""
    
    def __init__(self):
        """Initialize pipeline components"""
        print("Initializing Video Summarization Pipeline...")
        
        # Initialize components
        self.detector = PersonDetector()
        self.tracker = PersonTracker()
        self.extractor = PersonExtractor()
        self.compositor = FrameCompositor()
        self.generator = VideoGenerator()
        
        print("Pipeline initialized successfully\n")
    
    def process_video(self,
                     input_video_path: str,
                     output_dir: str = None,
                     save_intermediate: bool = False,
                     video_name: str = None) -> dict:
        """
        Process video and create condensed output
        
        Args:
            input_video_path: Path to input video
            output_dir: Output directory (default: config.OUTPUT_DIR)
            save_intermediate: Whether to save intermediate results
            video_name: Custom name for output files (overrides input filename)
        
        Returns:
            Dictionary with results and statistics
        """
        output_dir = output_dir or config.OUTPUT_DIR
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        video_name = video_name or Path(input_video_path).stem
        
        print("="*60)
        print(f"Processing video: {input_video_path}")
        print("="*60 + "\n")
        
        # Step 1: Load video and extract frames
        print("Step 1: Loading video and extracting frames...")
        video_proc = VideoProcessor(input_video_path)
        frames = video_proc.extract_frames(frame_skip=config.FRAME_SKIP)
        
        # Step 2: Extract background
        print("\nStep 2: Extracting background frame...")
        background = video_proc.get_background_frame(frames, method=config.BACKGROUND_METHOD)
        
        if save_intermediate:
            bg_path = Path(output_dir) / f"{video_name}_background.jpg"
            cv2.imwrite(str(bg_path), background)
            print(f"Background saved to: {bg_path}")
        
        # Step 3: Detect and track people
        print("\nStep 3: Detecting and tracking people...")
        
        for frame_idx, frame in tqdm(frames, desc="Processing frames"):
            # Track people using YOLOv8 built-in tracker
            tracked_objects = self.detector.track_persons(frame)
            
            # Update tracker history and state
            self.tracker.update(tracked_objects, frame_idx)
            
            # Extract and store person crops
            for obj in tracked_objects:
                timestamp = video_proc.get_frame_timestamp(frame_idx)  # Uses config.TIMESTAMP_FORMAT
                
                self.extractor.store_person_detection(
                    track_id=obj['track_id'],
                    frame=frame,
                    bbox=obj['bbox'],
                    confidence=obj['confidence'],
                    frame_idx=frame_idx,
                    timestamp=timestamp
                )
        
        print(f"\nDetected {self.extractor.get_person_count()} unique persons")
        
        print(f"\nDetected {self.extractor.get_person_count()} unique persons")
        
        # Merge fragmented tracks before proceeding
        print("\nStep 3.1: Merging fragmented tracks...")
        merges = self.tracker.merge_fragmented_tracks()
        
        # Apply merges to extractor as well
        for id_to_keep, id_to_remove in merges:
            self.extractor.merge_tracks(id_to_keep, id_to_remove)
            
        print(f"Final Count: {self.extractor.get_person_count()} unique persons")
        
        # Step 4: Get best crops for each person
        persons_data = self.extractor.get_all_best_crops()
        
        if not persons_data:
            print("Warning: No persons detected in video!")
            return {
                'success': False,
                'message': 'No persons detected'
            }
        
        print(f"Selected {len(persons_data)} person crops for composition")
        
        # Step 5: Create composite frame
        print("\nStep 5: Creating composite frame...")
        composite_frame = self.compositor.create_composite_frame(
            background=background,
            persons_data=persons_data,
            tracker_history=self.tracker.track_history
        )
        composite_path = Path(output_dir) / f"{video_name}_composite.jpg"
        self.generator.save_composite_frame(composite_frame, str(composite_path))
        
        # Step 5b: Create BriefCam-style summary video
        print("\nStep 5b: Creating BriefCam-style summary video...")
        from briefcam_video import create_briefcam_style_video
        
        video_path = Path(output_dir) / f"{video_name}_summary.mp4"
        create_briefcam_style_video(
            background=background,
            video_path=input_video_path,
            tracker_history=self.tracker.get_all_tracks(),
            output_path=str(video_path),
            fps=video_proc.fps,
            total_frames=video_proc.total_frames
        )
        
        # Step 6: Generate statistics
        print("\nStep 6: Generating statistics...")
        stats = self.generator.generate_statistics(
            persons_data,
            video_proc.duration,
            video_proc.total_frames
        )
        
        # Save statistics
        stats_path = Path(output_dir) / f"{video_name}_stats.json"
        self.generator.save_statistics(stats, str(stats_path))
        
        # Print summary
        self.generator.print_summary(stats)
        
        # Optional: Create side-by-side comparison
        if save_intermediate and 'frames' in locals() and frames:
            print("\nCreating side-by-side comparison...")
            # Use a frame with people for comparison
            sample_frame = frames[len(frames) // 2][1]  # Middle frame
            comparison = self.generator.create_side_by_side_comparison(
                sample_frame,
                composite_frame
            )
            comparison_path = Path(output_dir) / f"{video_name}_comparison.jpg"
            cv2.imwrite(str(comparison_path), comparison)
            print(f"Comparison saved to: {comparison_path}")
        
        # Clean up frames from memory (important for long videos)
        if 'frames' in locals():
            del frames
            import gc
            gc.collect()
        
        # Optional: Save person crops
        if save_intermediate:
            print("\nSaving individual person crops...")
            crops_dir = Path(output_dir) / f"{video_name}_crops"
            self.extractor.save_person_crops(str(crops_dir))
        
        # Cleanup
        video_proc.release()
        
        print("\n" + "="*60)
        print("Processing complete!")
        print("="*60)
        
        return {
            'success': True,
            'composite_frame_path': str(composite_path),
            'video_path': str(video_path),
            'stats_path': str(stats_path),
            'stats': stats
        }


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Person-Centric Video Summarization (BriefCam-style)'
    )
    parser.add_argument(
        '--input',
        '-i',
        type=str,
        required=True,
        help='Path to input video file'
    )
    parser.add_argument(
        '--output',
        '-o',
        type=str,
        default=config.OUTPUT_DIR,
        help='Output directory (default: output/)'
    )
    parser.add_argument(
        '--save-intermediate',
        action='store_true',
        help='Save intermediate results (crops, background, etc.)'
    )
    
    args = parser.parse_args()
    
    # Validate input
    if not Path(args.input).exists():
        print(f"Error: Input video not found: {args.input}")
        return
    
    # Run pipeline
    pipeline = VideoSummarizationPipeline()
    results = pipeline.process_video(
        args.input,
        args.output,
        save_intermediate=args.save_intermediate
    )
    
    if results['success']:
        print(f"\n✓ Composite frame: {results['composite_frame_path']}")
        print(f"✓ Summary video: {results['video_path']}")
        print(f"✓ Statistics: {results['stats_path']}")
    else:
        print(f"\n✗ Processing failed: {results.get('message', 'Unknown error')}")


if __name__ == '__main__':
    main()
