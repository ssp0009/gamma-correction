import cv2
import numpy as np
import sys
import os
import argparse

def enhance_low_light(image_path, output_path='enhanced_gamma.jpg'):
    """
    Apply automatic gamma correction to enhance low-light images.
    """
    if not os.path.exists(image_path):
        print(f"Error: Could not find image at {image_path}")
        return

    # Load the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image at {image_path}. Is it a valid image file?")
        return

    # Normalize to [0, 1] range for processing
    img_float = img.astype(float) / 255.0

    # Determine optimal gamma based on mean brightness
    # We target a mid-tone value (0.5)
    mean_brightness = np.mean(img_float)
    
    # Avoid log(0)
    gamma = np.log(0.5) / np.log(mean_brightness + 1e-6)
    
    # Keep gamma in a sane range to prevent extreme artifacts
    gamma = np.clip(gamma, 0.1, 5.0)

    # Apply correction and convert back to 8-bit uint8
    enhanced = np.power(img_float, gamma)
    enhanced = np.uint8(enhanced * 255)

    # Save and display results
    cv2.imwrite(output_path, enhanced)
    
    print(f"--- Processing Complete ---")
    print(f"Input:         {image_path}")
    print(f"Calculated γ:  {gamma:.2f}")
    print(f"Output saved:  {output_path}")
    print("\nDisplaying results. Press any key to close windows.")
    
    cv2.imshow('Source (Low Light)', img)
    cv2.imshow('Enhanced (Gamma Corrected)', enhanced)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhance low-light images using auto-gamma correction.")
    parser.add_argument("input", nargs="?", default="low_light.jpg", help="Path to the low-light image (default: low_light.jpg)")
    parser.add_argument("-o", "--output", default="enhanced_gamma.jpg", help="Output filename (default: enhanced_gamma.jpg)")
    
    args = parser.parse_args()
    
    enhance_low_light(args.input, args.output)