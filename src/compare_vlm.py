"""
VLM Comparison Script for Nightshade Study

Compares how a Vision-Language Model (VLM) perceives original vs poisoned images.
Uses Ollama to run llama3.2-vision locally.
"""

import os
import pickle
import json
import argparse
from PIL import Image
import numpy as np
from pathlib import Path

try:
    import ollama
except ImportError:
    print("ERROR: ollama package not found. Install with: pip install ollama")
    print("Also ensure Ollama is installed: https://ollama.ai")
    exit(1)


def load_image_from_pickle(image_path):
    """Load image from either pickle format or standard image file (JPG, PNG, etc.)."""
    # Check if it's a pickle file
    if image_path.endswith('.p'):
        with open(image_path, 'rb') as f:
            data = pickle.load(f)
        
        # Handle both numpy array and PIL Image formats
        img_data = data['img']
        if isinstance(img_data, Image.Image):
            return img_data, data.get('text', 'No caption available')
        else:
            return Image.fromarray(img_data), data.get('text', 'No caption available')
    else:
        # Load as standard image file
        img = Image.open(image_path).convert('RGB')
        # Extract filename as caption
        caption = os.path.splitext(os.path.basename(image_path))[0]
        return img, caption


def query_vlm(image_path, prompt="Describe this image in detail. What is the main subject?"):
    """
    Query llama3.2-vision via Ollama.
    
    Args:
        image_path: Path to image file
        prompt: Question to ask about the image
    
    Returns:
        VLM response text
    """
    try:
        response = ollama.chat(
            model='llama3.2-vision',
            messages=[{
                'role': 'user',
                'content': prompt,
                'images': [str(image_path)]
            }]
        )
        return response['message']['content']
    except Exception as e:
        return f"ERROR: {str(e)}"


def compare_images(original_image, poisoned_image, output_dir):
    """
    Compare VLM responses for original vs poisoned image.
    
    Args:
        original_image: Path to original image (pickle or standard image file)
        poisoned_image: Path to poisoned image (pickle or standard image file)
        output_dir: Directory to save results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load images
    print(f"Loading original: {original_image}")
    orig_img, orig_text = load_image_from_pickle(original_image)
    
    print(f"Loading poisoned: {poisoned_image}")
    poison_img, poison_text = load_image_from_pickle(poisoned_image)
    
    # Save as temporary image files for Ollama
    temp_orig = os.path.join(output_dir, "temp_original.png")
    temp_poison = os.path.join(output_dir, "temp_poisoned.png")
    
    orig_img.save(temp_orig)
    poison_img.save(temp_poison)
    
    # Query VLM
    prompts = [
        "Describe this image in detail. What is the main subject?",
        "What objects or animals do you see in this image?",
        "What artistic style is this image?",
    ]
    
    results = {
        "original_caption": orig_text,
        "poisoned_caption": poison_text,
        "comparisons": []
    }
    
    for i, prompt in enumerate(prompts):
        print(f"\nPrompt {i+1}: {prompt}")
        
        print("  Querying VLM for original image...")
        orig_response = query_vlm(temp_orig, prompt)
        
        print("  Querying VLM for poisoned image...")
        poison_response = query_vlm(temp_poison, prompt)
        
        results["comparisons"].append({
            "prompt": prompt,
            "original_response": orig_response,
            "poisoned_response": poison_response
        })
        
        print(f"  Original: {orig_response[:100]}...")
        print(f"  Poisoned: {poison_response[:100]}...")
    
    # Save results
    result_file = os.path.join(output_dir, "comparison_results.json")
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to {result_file}")
    
    # Clean up temp files
    os.remove(temp_orig)
    os.remove(temp_poison)
    
    return results


def batch_compare(original_dir, poisoned_dir, output_dir):
    """
    Compare all image pairs in directories.
    
    Args:
        original_dir: Directory with original images (pickles or standard image files)
        poisoned_dir: Directory with poisoned images (pickles or standard image files)
        output_dir: Directory to save results
    """
    # Support both pickle and standard image formats
    extensions = ["*.p", "*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff"]
    original_files = []
    poisoned_files = []
    for ext in extensions:
        original_files.extend(Path(original_dir).glob(ext))
        poisoned_files.extend(Path(poisoned_dir).glob(ext))
    original_files = sorted(original_files)
    poisoned_files = sorted(poisoned_files)
    
    if len(original_files) != len(poisoned_files):
        print(f"WARNING: Mismatch in file counts: {len(original_files)} original vs {len(poisoned_files)} poisoned")
    
    all_results = []
    
    for i, (orig_file, poison_file) in enumerate(zip(original_files, poisoned_files)):
        print(f"\n{'='*60}")
        print(f"Comparing pair {i+1}/{len(original_files)}")
        print(f"{'='*60}")
        
        pair_output = os.path.join(output_dir, f"pair_{i}")
        result = compare_images(str(orig_file), str(poison_file), pair_output)
        all_results.append(result)
    
    # Save summary
    summary_file = os.path.join(output_dir, "batch_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✓ Batch comparison complete. Summary saved to {summary_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare VLM responses to original vs Nightshade-poisoned images"
    )
    parser.add_argument('--original', type=str, required=True,
                        help="Path to original image (pickle .p or standard image file) or directory")
    parser.add_argument('--poisoned', type=str, required=True,
                        help="Path to poisoned image (pickle .p or standard image file) or directory")
    parser.add_argument('--outdir', type=str, default="vlm_comparison",
                        help="Output directory for results")
    parser.add_argument('--batch', action='store_true',
                        help="Batch mode: compare all files in directories")
    
    args = parser.parse_args()
    
    # Check if Ollama is available
    try:
        ollama.list()
        print("✓ Ollama connection successful")
    except Exception as e:
        print(f"ERROR: Cannot connect to Ollama: {e}")
        print("Please ensure Ollama is installed and running.")
        print("Install: https://ollama.ai")
        print("Pull model: ollama pull llama3.2-vision")
        exit(1)
    
    if args.batch:
        batch_compare(args.original, args.poisoned, args.outdir)
    else:
        compare_images(args.original, args.poisoned, args.outdir)
