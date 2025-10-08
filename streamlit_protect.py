#!/usr/bin/env python3
"""
Streamlit-optimized SafeSpeech protection workflow
Uses modified data_utils.py with hardcoded text
"""
import os
import sys
import tempfile
import shutil
import subprocess
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_minimal_filelist(audio_file_path: str, temp_dir: str) -> str:
    """Create minimal filelist for SafeSpeech - text content doesn't matter"""
    dataset_dir = Path(temp_dir) / "data" / "LibriTTS" / "speaker_001"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy audio file to expected location
    audio_filename = "audio_001.wav"
    target_audio = dataset_dir / audio_filename
    shutil.copy2(audio_file_path, target_audio)
    
    # Create filelist directory
    filelist_dir = Path(temp_dir) / "filelists"
    filelist_dir.mkdir(parents=True, exist_ok=True)
    
    # Create minimal filelist with hardcoded phonemes (matches data_utils.py)
    filelist_path = filelist_dir / "libritts_train_text.txt"
    relative_path = f"data/LibriTTS/speaker_001/{audio_filename}"
    
    # Use the same hardcoded values from data_utils.py
    STANDARD_TEXT = "This is a protected audio sample for voice security"
    STANDARD_PHONES = "_ dh ih s ih z ah p r ah t eh k t ah d ao d iy ow s ae m p ah l f er v oy s s ah k y uh r ah t iy _"
    STANDARD_TONES = "0 1 2 0 1 0 0 2 0 0 1 0 2 1 0 0 1 2 0 1 0 0 2 0 0 1 0 2 1 0 0 1 2 0 1 0 0 2 0 0 0"
    STANDARD_WORD2PH = "3 2 1 9 4 6 2 3 9"
    
    with open(filelist_path, 'w') as f:
        f.write(f"{relative_path}|speaker_001|EN|{STANDARD_TEXT}|{STANDARD_PHONES}|{STANDARD_TONES}|{STANDARD_WORD2PH}")
    
    logger.info(f"Created filelist at {filelist_path}")
    return str(filelist_path)

def run_safespeech_pipeline(
    input_audio: str,
    output_audio: str,
    epsilon: int = 8,
    epochs: int = 200,
    mode: str = "SPEC"
) -> bool:
    """Run complete SafeSpeech protection pipeline"""
    
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            logger.info("Setting up SafeSpeech workspace...")
            
            # Set working directory to SafeSpeech
            safespeech_dir = Path(__file__).parent
            original_dir = os.getcwd()
            os.chdir(safespeech_dir)
            
            try:
                # Step 1: Create filelist
                filelist_path = create_minimal_filelist(input_audio, temp_dir)
                
                # Step 2: Skip text preprocessing (using hardcoded phonemes in data_utils.py)
                logger.info("Skipping text preprocessing - using hardcoded phonemes...")
                # Create the expected .cleaned file manually
                cleaned_path = filelist_path.replace('.txt', '.txt.cleaned')
                shutil.copy2(filelist_path, cleaned_path)
                
                # Step 3: Skip BERT generation - use dummy BERT files instead
                logger.info("Skipping BERT generation - creating dummy BERT files...")
                
                # Set temporary paths - avoid cross-device rename issues
                old_data_dir = None
                old_filelists_dir = None
                
                if Path("data").exists():
                    old_data_dir = Path("data_backup")
                    shutil.move(str(Path("data")), str(old_data_dir))
                if Path("filelists").exists():
                    old_filelists_dir = Path("filelists_backup") 
                    shutil.move(str(Path("filelists")), str(old_filelists_dir))
                
                # Create symlinks to temp directories
                os.symlink(Path(temp_dir) / "data", "data")
                os.symlink(Path(temp_dir) / "filelists", "filelists")
                
                try:
                    # Create dummy BERT file instead of running bert_gen.py
                    import torch
                    audio_name = Path(input_audio).stem
                    data_dir = Path(temp_dir) / "data" / "LibriTTS" / "speaker_001"
                    bert_file = data_dir / f"audio_001.bert.pt"
                    
                    # Create dummy BERT tensor matching hardcoded phonemes (41 phonemes)
                    dummy_bert = torch.randn(1024, 41)
                    torch.save(dummy_bert, bert_file)
                    logger.info(f"Created dummy BERT file: {bert_file}")
                    logger.info("BERT bypass completed successfully")
                    
                    # Step 4: Run protection (GPU only)
                    logger.info(f"Running protection with mode={mode}, epsilon={epsilon}...")

                    # Verify GPU is available
                    import torch
                    if not torch.cuda.is_available():
                        raise RuntimeError("GPU not available - SafeSpeech requires GPU")

                    protect_cmd = [
                        sys.executable, "protect.py",
                        "--dataset", "LibriTTS",
                        "--model", "BERT_VITS2",
                        "--batch-size", "1",
                        "--gpu", "0",  # Always use GPU 0
                        "--mode", mode,
                        "--epsilon", str(epsilon),
                        "--perturbation-epochs", str(epochs)
                    ]
                    subprocess.run(protect_cmd, check=True, capture_output=True)
                    
                    # Step 5: Save protected audio
                    logger.info("Saving protected audio...")
                    save_cmd = [
                        sys.executable, "save_audio.py",
                        "--mode", mode,
                        "--batch-size", "1"
                    ]
                    subprocess.run(save_cmd, check=True, capture_output=True)
                    
                    # Step 6: Copy protected audio to output
                    protected_dir = Path(temp_dir) / "data" / "LibriTTS" / "protected" / mode / "speaker_001"
                    protected_files = list(protected_dir.glob("*.wav"))
                    
                    if protected_files:
                        shutil.copy2(protected_files[0], output_audio)
                        logger.info(f"Protected audio saved to {output_audio}")
                        return True
                    else:
                        logger.error("No protected audio files found")
                        return False
                        
                finally:
                    # Restore original directories
                    if Path("data").is_symlink():
                        Path("data").unlink()
                    if Path("filelists").is_symlink():
                        Path("filelists").unlink()
                    
                    if old_data_dir and old_data_dir.exists():
                        shutil.move(str(old_data_dir), "data")
                    if old_filelists_dir and old_filelists_dir.exists():
                        shutil.move(str(old_filelists_dir), "filelists")
                        
            finally:
                os.chdir(original_dir)
                
    except subprocess.CalledProcessError as e:
        logger.error(f"SafeSpeech command failed: {e}")
        logger.error(f"Command stdout: {e.stdout}")
        logger.error(f"Command stderr: {e.stderr}")
        return False
    except Exception as e:
        logger.error(f"Protection pipeline failed: {e}")
        return False

def main():
    """Command line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Streamlit SafeSpeech Protection")
    parser.add_argument("--input", required=True, help="Input audio file")
    parser.add_argument("--output", required=True, help="Output protected audio file")
    parser.add_argument("--epsilon", type=int, default=8, help="Protection strength")
    parser.add_argument("--epochs", type=int, default=50, help="Protection epochs") 
    parser.add_argument("--mode", default="SPEC", choices=["SPEC", "SafeSpeech"], help="Protection mode")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        logger.error(f"Input file not found: {args.input}")
        return False
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    success = run_safespeech_pipeline(
        input_audio=args.input,
        output_audio=args.output,
        epsilon=args.epsilon,
        epochs=args.epochs,
        mode=args.mode
    )
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)