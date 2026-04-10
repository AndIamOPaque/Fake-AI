import os
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm

def convert_single_file(input_path, output_path):
    """
    Converts a single AAC file to FLAC using FFmpeg.
    """
    # Skip if the file already exists (great if your pipeline crashes and restarts)
    if output_path.exists():
        return True

    # FFmpeg command: -y (overwrite), -i (input), -c:a flac (audio codec)
    command = [
        "ffmpeg", 
        "-y", 
        "-i", str(input_path), 
        "-c:a", "flac", 
        "-loglevel", "error", # Hides the massive FFmpeg text dump
        str(output_path)
    ]
    
    try:
        subprocess.run(command, check=True)
        return True
    except subprocess.CalledProcessError:
        print(f"\n❌ Error converting: {input_path.name}")
        return False

def batch_convert_pipeline(input_folder, output_folder, max_workers=4):
    """
    Scans a directory for AAC files and converts them to FLAC using multi-threading.
    """
    input_dir = Path(input_folder)
    output_dir = Path(output_folder)
    
    # Create the output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all .aac files (or .m4a which often contains AAC)
    aac_files = list(input_dir.rglob("*.aac")) + list(input_dir.rglob("*.m4a"))
    
    if not aac_files:
        print("No AAC files found in the input directory.")
        return

    print(f"Found {len(aac_files)} files. Starting conversion with {max_workers} threads...")

    # Prepare input/output path pairs
    conversion_tasks = []
    for aac_file in aac_files:
        # Keep the original filename but change the extension
        flac_filename = aac_file.with_suffix('.flac').name
        flac_path = output_dir / flac_filename
        conversion_tasks.append((aac_file, flac_path))

    # Run the multi-threaded conversion
    success_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Map the function to the tasks, wrapped in tqdm for a progress bar
        futures = [executor.submit(convert_single_file, inp, out) for inp, out in conversion_tasks]
        
        for future in tqdm(futures, total=len(conversion_tasks), desc="Converting to FLAC"):
            if future.result():
                success_count += 1

    print(f"\n✅ Pipeline Complete! Successfully converted {success_count}/{len(aac_files)} files.")

# --- How to run it ---
if __name__ == "__main__":
    # Point these to your specific directories
    INPUT_DATA_DIR = "./call audio"
    OUTPUT_DATA_DIR = "./processed_flac_audio"
    
    # max_workers = number of parallel conversions (Set to your CPU core count for max speed)
    batch_convert_pipeline(INPUT_DATA_DIR, OUTPUT_DATA_DIR, max_workers=8)