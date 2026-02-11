"""
Script to download sample traffic cam videos for testing
"""
import os
from pathlib import Path

def print_sample_video_sources():
    """Print sources for sample traffic cam videos"""
    
    print("="*70)
    print("SAMPLE VIDEO SOURCES - Traffic Camera Footage with People")
    print("="*70)
    print()
    
    print("📹 Option 1: YouTube (Free, Easy)")
    print("-" * 70)
    print("Search YouTube for:")
    print("  • 'traffic camera footage pedestrians'")
    print("  • 'surveillance camera people walking'")
    print("  • 'street camera pedestrian crossing'")
    print("  • 'CCTV footage people'")
    print()
    print("Download using:")
    print("  1. Online: https://www.y2mate.com/ or https://ytmp3.cc/")
    print("  2. Command line: yt-dlp (install: pip install yt-dlp)")
    print("     Usage: yt-dlp -f 'best[height<=720]' <youtube_url>")
    print()
    
    print("📹 Option 2: Pexels (Free Stock Videos)")
    print("-" * 70)
    print("Website: https://www.pexels.com/search/videos/traffic%20people/")
    print()
    print("Recommended searches:")
    print("  • 'pedestrian crossing'")
    print("  • 'people walking street'")
    print("  • 'traffic intersection'")
    print("  • 'sidewalk people'")
    print()
    
    print("📹 Option 3: Pixabay (Free Stock Videos)")
    print("-" * 70)
    print("Website: https://pixabay.com/videos/search/traffic/")
    print()
    print("Recommended searches:")
    print("  • 'pedestrians'")
    print("  • 'street people'")
    print("  • 'crosswalk'")
    print()
    
    print("📹 Option 4: Sample Dataset (Research)")
    print("-" * 70)
    print("MOT Challenge Dataset:")
    print("  Website: https://motchallenge.net/")
    print("  Contains pedestrian tracking videos")
    print()
    print("VIRAT Dataset:")
    print("  Website: https://viratdata.org/")
    print("  Aerial and ground surveillance videos")
    print()
    
    print("="*70)
    print("QUICK START RECOMMENDATIONS")
    print("="*70)
    print()
    print("🎯 Best for Testing:")
    print("  1. Go to: https://www.pexels.com/video/people-crossing-the-street-854100/")
    print("  2. Download the video (Free Download button)")
    print("  3. Save to project directory")
    print("  4. Run: python main.py --input <downloaded_video.mp4>")
    print()
    
    print("🎯 Alternative - YouTube Example:")
    print("  Search: 'pedestrian crossing traffic camera'")
    print("  Pick any short video (1-2 minutes)")
    print("  Download using online converter or yt-dlp")
    print()
    
    print("="*70)
    print("AFTER DOWNLOADING")
    print("="*70)
    print()
    print("Place your video in the project directory, then run:")
    print()
    print("  cd src")
    print("  python main.py --input ../your_video.mp4")
    print()
    print("Or specify full path:")
    print("  python main.py --input 'C:/path/to/video.mp4'")
    print()
    print("="*70)


def install_yt_dlp():
    """Instructions to install yt-dlp for YouTube downloads"""
    print("\n📥 To install yt-dlp for YouTube downloads:")
    print("   pip install yt-dlp")
    print("\n📥 To download a YouTube video:")
    print("   yt-dlp -f 'best[height<=720]' <youtube_url>")
    print("   Example: yt-dlp -f 'best[height<=720]' https://www.youtube.com/watch?v=...")


if __name__ == '__main__':
    print_sample_video_sources()
    
    print("\n" + "="*70)
    print("Need help downloading from YouTube?")
    response = input("Install yt-dlp? (y/n): ").lower()
    
    if response == 'y':
        print("\nInstalling yt-dlp...")
        os.system("pip install yt-dlp")
        print("\n✓ yt-dlp installed!")
        print("\nUsage: yt-dlp -f 'best[height<=720]' <youtube_url>")
    else:
        print("\nYou can install it later with: pip install yt-dlp")
