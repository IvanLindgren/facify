
import os
import cv2
import numpy as np
import imageio
from facify_lib.morpher import UniversalMorpher

def test_morpher():
    print("Testing UniversalMorpher...")
    
    # Check if predictor file exists, otherwise warn
    predictor_path = "shape_predictor_68_face_landmarks.dat"
    if not os.path.exists(predictor_path):
        print(f"Warning: {predictor_path} not found. Face detection will be skipped, using fallback center mapping.")
    
    morpher = UniversalMorpher(predictor_path)
    
    # Create dummy images for testing
    print("Creating dummy images...")
    src = np.zeros((600, 600, 3), dtype=np.uint8)
    src[:] = (255, 0, 0) # Blue
    cv2.circle(src, (300, 300), 100, (0, 255, 0), -1) # Green circle
    
    dst = np.zeros((600, 600, 3), dtype=np.uint8)
    dst[:] = (0, 0, 255) # Red
    cv2.rectangle(dst, (200, 200), (400, 400), (255, 255, 0), -1) # Cyan rect
    
    print("Running create_morph...")
    try:
        frames = morpher.create_morph(src, dst, num_frames=10, fps=10, resolution=300, num_seeds=500)
        print(f"Success! Generated {len(frames)} frames.")
        
        output_gif = "test_output.gif"
        imageio.mimsave(output_gif, frames, fps=10)
        print(f"Saved to {output_gif}")
        
    except Exception as e:
        print(f"Error during morphing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_morpher()
