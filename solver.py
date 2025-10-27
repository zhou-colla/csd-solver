import os
from pathlib import Path
import numpy as np
from PIL import Image
from daltonlens import simulate
import matplotlib.pyplot as plt
from color_blindness_processor import ColorBlindnessProcessor

INPUT_FOLDER = 'input'
OUTPUT_FOLDER = 'output'
CVD_TYPE = simulate.Deficiency.PROTAN # Protanopia (Red-blindness)
SIMULATOR = simulate.Simulator_Brettel1997()

def process_simulation(image_path, deficiency_type):
    """
    Loads an image and simulates a color vision deficiency.
    Returns the simulated PIL Image object.
    """
    try:
        im_pil = Image.open(image_path).convert('RGB')
        im_np = np.asarray(im_pil)
    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}")
        return None
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

    # --- SIMULATION ---
    simulated_im_np = SIMULATOR.simulate_cvd(
        im_np,
        deficiency=deficiency_type,
        severity=1.0  # Full dichromacy
    )
    simulated_im_pil = Image.fromarray(simulated_im_np)
    
    return simulated_im_pil

def batch_process_images():
    Path(OUTPUT_FOLDER).mkdir(exist_ok=True)
    print(f"Processing images in: {INPUT_FOLDER}")
    print(f"Results will be saved to: {OUTPUT_FOLDER}")
    
    for file_name in os.listdir(INPUT_FOLDER):
        if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            input_file_path = Path(INPUT_FOLDER) / file_name
            base_name = input_file_path.stem
            
            corrected_output_path = Path(OUTPUT_FOLDER) / f"{base_name}_corrected.jpg"
            simulated_output_path = Path(OUTPUT_FOLDER) / f"{base_name}_simulated.jpg"
            
            print(f"\n--- Processing {file_name} ---")

            # --- STEP 1: SIMULATION ---
            simulated_image = process_simulation(input_file_path, CVD_TYPE)

            if simulated_image:
                simulated_image.save(simulated_output_path)
                print(f"Simulated image saved to: {simulated_output_path.name}")
            else:
                print(f"Skipping simulation for {file_name} due to error.")
                continue

            # --- STEP 2: CORRECTION (Using dalton library) ---
            try:
                ColorBlindnessProcessor.correct(
                    input_path=str(input_file_path),
                    protanopia_degree=1.0,
                    deutranopia_degree=0.0,
                    return_type='save',
                    save_path=str(corrected_output_path)
                )
                print(f"Corrected image saved to: {corrected_output_path.name}")
            except Exception as e:
                print(f"Correction failed for {file_name}: {e}")
                
            # --- STEP 3: Display the result ---
            if simulated_image and Path(corrected_output_path).exists():
                original = Image.open(input_file_path).convert('RGB')
                corrected = Image.open(corrected_output_path).convert('RGB')

                fig, axes = plt.subplots(1, 3, figsize=(18, 6))
                titles = ['Original Image', 'Simulated Protanopia View', 'Corrected Image']
                images = [original, simulated_image, corrected]

                for ax, img, title in zip(axes, images, titles):
                    ax.imshow(img)
                    ax.set_title(title)
                    ax.axis('off')

                plt.suptitle(f"Results for: {file_name}")
                plt.tight_layout()
                plt.show()

if __name__ == "__main__":
    batch_process_images()