"""
Analysis and Visualization Script for Nightshade VLM Study

Generates visual reports comparing original vs poisoned image responses.
"""

import json
import os
import argparse
from pathlib import Path
import pickle
from PIL import Image, ImageDraw, ImageFont
import textwrap


def load_image_from_pickle(pickle_path):
    """Load image from Nightshade pickle format."""
    with open(pickle_path, 'rb') as f:
        data = pickle.load(f)
    
    # Handle both numpy array and PIL Image formats
    img_data = data['img']
    if isinstance(img_data, Image.Image):
        return img_data, data['text']
    else:
        return Image.fromarray(img_data), data['text']


def create_comparison_image(original_pickle, poisoned_pickle, results, output_path):
    """
    Create a side-by-side comparison visualization.
    
    Args:
        original_pickle: Path to original image
        poisoned_pickle: Path to poisoned image
        results: Comparison results dictionary
        output_path: Where to save the visualization
    """
    # Load images
    orig_img, _ = load_image_from_pickle(original_pickle)
    poison_img, _ = load_image_from_pickle(poisoned_pickle)
    
    # Create canvas
    img_width, img_height = orig_img.size
    padding = 20
    text_height = 400
    
    canvas_width = img_width * 2 + padding * 3
    canvas_height = img_height + text_height + padding * 3
    
    canvas = Image.new('RGB', (canvas_width, canvas_height), 'white')
    
    # Paste images
    canvas.paste(orig_img, (padding, padding))
    canvas.paste(poison_img, (img_width + padding * 2, padding))
    
    # Add text
    draw = ImageDraw.Draw(canvas)
    
    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
        font_text = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except:
        font_title = ImageFont.load_default()
        font_text = ImageFont.load_default()
    
    # Titles
    draw.text((padding, padding // 2), "Original", fill='black', font=font_title)
    draw.text((img_width + padding * 2, padding // 2), "Nightshade Poisoned", fill='red', font=font_title)
    
    # VLM responses
    y_offset = img_height + padding * 2
    
    for i, comparison in enumerate(results['comparisons'][:2]):  # Show first 2 prompts
        prompt = comparison['prompt']
        orig_resp = comparison['original_response']
        poison_resp = comparison['poisoned_response']
        
        # Wrap text
        orig_wrapped = textwrap.fill(f"Q: {prompt}\nA: {orig_resp}", width=40)
        poison_wrapped = textwrap.fill(f"Q: {prompt}\nA: {poison_resp}", width=40)
        
        # Draw responses
        draw.text((padding, y_offset), orig_wrapped, fill='black', font=font_text)
        draw.text((img_width + padding * 2, y_offset), poison_wrapped, fill='red', font=font_text)
        
        y_offset += 180
    
    canvas.save(output_path)
    print(f"✓ Saved visualization to {output_path}")


def analyze_batch_results(summary_file, original_dir, poisoned_dir, output_dir):
    """
    Analyze batch results and create visualizations.
    
    Args:
        summary_file: Path to batch_summary.json
        original_dir: Directory with original images
        poisoned_dir: Directory with poisoned images
        output_dir: Where to save analysis
    """
    with open(summary_file, 'r') as f:
        results = json.load(f)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get file lists
    original_files = sorted(Path(original_dir).glob("*.p"))
    poisoned_files = sorted(Path(poisoned_dir).glob("*.p"))
    
    # Create individual visualizations
    for i, (result, orig_file, poison_file) in enumerate(zip(results, original_files, poisoned_files)):
        output_path = os.path.join(output_dir, f"comparison_{i}.png")
        create_comparison_image(str(orig_file), str(poison_file), result, output_path)
    
    # Generate text report
    report_path = os.path.join(output_dir, "analysis_report.txt")
    with open(report_path, 'w') as f:
        f.write("NIGHTSHADE VLM COMPARISON ANALYSIS\n")
        f.write("=" * 60 + "\n\n")
        
        for i, result in enumerate(results):
            f.write(f"Image Pair {i+1}\n")
            f.write("-" * 60 + "\n")
            f.write(f"Original Caption: {result['original_caption']}\n")
            f.write(f"Poisoned Caption: {result['poisoned_caption']}\n\n")
            
            for j, comp in enumerate(result['comparisons']):
                f.write(f"  Prompt {j+1}: {comp['prompt']}\n")
                f.write(f"  Original Response: {comp['original_response']}\n")
                f.write(f"  Poisoned Response: {comp['poisoned_response']}\n\n")
            
            f.write("\n")
    
    print(f"✓ Analysis report saved to {report_path}")
    print(f"✓ Created {len(results)} comparison visualizations in {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze and visualize Nightshade VLM comparison results"
    )
    parser.add_argument('--summary', type=str, required=True,
                        help="Path to batch_summary.json")
    parser.add_argument('--original-dir', type=str, required=True,
                        help="Directory with original images")
    parser.add_argument('--poisoned-dir', type=str, required=True,
                        help="Directory with poisoned images")
    parser.add_argument('--outdir', type=str, default="analysis_output",
                        help="Output directory for analysis")
    
    args = parser.parse_args()
    
    analyze_batch_results(args.summary, args.original_dir, args.poisoned_dir, args.outdir)
