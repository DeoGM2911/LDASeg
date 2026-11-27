"""
Verification script for Denoiser training pipeline.
1. Creates dummy data.
2. Updates train_denoiser_config.ini to point to dummy data and limit epochs to 1.
   Leaves pretrained paths empty so it uses random initialized VAE and ImgEnc.
3. Runs train_denoiser.py.
4. Checks for output logs/checkpoints.
5. Cleans up.
"""
import os
import sys
import shutil
import subprocess
import configparser
import numpy as np
from skimage import io

PARENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TEST_DIR = os.path.abspath(os.path.dirname(__file__))

TEMP_DATA_DIR = os.path.join(TEST_DIR, 'temp_denoiser_train_data')
TEMP_LOG_DIR = os.path.join(TEST_DIR, 'temp_denoiser_training_logs')
CONFIG_FILE = os.path.join(TEST_DIR, 'temp_train_denoiser_config.ini')

def create_dummy_data():
    sample_dir = os.path.join(TEMP_DATA_DIR, 'sample_001')
    os.makedirs(sample_dir, exist_ok=True)
    img = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
    files = {
        'image_001.png': img,
        'label0_001.png': (img > 100).astype(np.uint8) * 255,
        'label1_001.png': (img > 100).astype(np.uint8) * 255, # Duplicate just to satisfy LIDCDataset
        'label2_001.png': (img > 100).astype(np.uint8) * 255,
        'label3_001.png': (img > 100).astype(np.uint8) * 255,
    }
    for fname, data in files.items():
        io.imsave(os.path.join(sample_dir, fname), data, check_contrast=False)
    print(f"Created dummy data in {TEMP_DATA_DIR}")

def create_test_config(learn_sigma):
    # Read template config
    config = configparser.ConfigParser()
    train_config_path = os.path.join(PARENT_DIR, 'configs', 'train_denoiser_config.ini')
    if not os.path.exists(train_config_path):
        raise FileNotFoundError(f"Missing {train_config_path}")
    config.read(train_config_path)
    
    # Modify for testing
    config['Data']['DatasetDir'] = TEMP_DATA_DIR
    config['Data']['ValidationDir'] = TEMP_DATA_DIR
    config['Logging']['LogDir'] = TEMP_LOG_DIR
    config['Training']['Epochs'] = '1'
    config['Training']['BatchSize'] = '1'
    config['Logging']['SaveInterval'] = '1'
    config['Data']['NumWorkers'] = '0' # Avoid multiprocessing issues in test
    
    # Force CPU for testing
    if 'Device' not in config:
        config['Device'] = {}
    config['Device']['Device'] = 'cpu'
    
    # Ensure pretrained checkpoints are empty so it runs with random initialization
    config['Pretrained']['VAECheckpoint'] = ''
    config['Pretrained']['ImageEncoderCheckpoint'] = ''
    
    with open(CONFIG_FILE, 'w') as f:
        config.write(f)
    print(f"Created test config {CONFIG_FILE} for LearnSigma={learn_sigma}")

def override_denoiser_config_learnsigma(learn_sigma):
    """Write a temporary denoiser config that toggles LearnSigma."""
    denoiser_cfg_path = os.path.join(PARENT_DIR, 'configs', 'denoiser_config.ini')
    cfg = configparser.ConfigParser()
    cfg.read(denoiser_cfg_path)
    if 'Denoiser' not in cfg:
        cfg['Denoiser'] = {}
    cfg['Denoiser']['LearnSigma'] = str(learn_sigma)
    
    # We write it out to a temporary path, then point train_denoiser.py to it implicitly,
    # but since train_denoiser hardcodes loading from configs/denoiser_config.ini via its own
    # inner mechanism (it loads standard paths), we temporarily overwrite the actual 
    # denoiser_config.ini to inject the test value, then restore it.
    
    with open(denoiser_cfg_path, 'w') as f:
        cfg.write(f)

def run_training():
    print("Running Denoiser training script...")
    train_script = os.path.join(PARENT_DIR, 'train_denoiser.py')
    cmd = [sys.executable, train_script, '--config', os.path.abspath(CONFIG_FILE)]
    try:
        output = subprocess.check_output(cmd, stderr=subprocess.STDOUT, cwd=PARENT_DIR)
        print("Training script finished successfully.")
        print(output.decode('utf-8'))
    except subprocess.CalledProcessError as e:
        print(f"Training failed with code {e.returncode}")
        print(e.output.decode('utf-8'))
        raise e

def verify_output(learn_sigma):
    if not os.path.exists(TEMP_LOG_DIR):
        raise FileNotFoundError(f"Log dir {TEMP_LOG_DIR} not found")
    
    logs = os.listdir(TEMP_LOG_DIR)
    print(f"Testing logs found: {logs}")
    
    expected_ckpt = 'denoiser_checkpoint_epoch_1_ddim.pth' if learn_sigma else 'denoiser_checkpoint_epoch_1.pth'
    has_checkpoint = expected_ckpt in logs
    has_log = 'train_denoiser.log' in logs
    
    if has_checkpoint and has_log:
        print(f"Verification SUCCESS: Denoiser Checkpoints ({expected_ckpt}) and logs created.")
    else:
        raise AssertionError(f"Verification FAILED: Missing {expected_ckpt} or logs.")

def cleanup():
    if os.path.exists(TEMP_DATA_DIR): shutil.rmtree(TEMP_DATA_DIR)
    if os.path.exists(TEMP_LOG_DIR): shutil.rmtree(TEMP_LOG_DIR)
    if os.path.exists(CONFIG_FILE): os.remove(CONFIG_FILE)
    print("Cleanup done.")

def test_denoiser_training_pipeline():
    """Entry point for pytest."""
    denoiser_cfg_path = os.path.join(PARENT_DIR, 'configs', 'denoiser_config.ini')
    # Back up the raw file (not a ConfigParser round-trip, which drops comments)
    with open(denoiser_cfg_path, 'rb') as f:
        orig_cfg_bytes = f.read()

    try:
        cleanup()
        create_dummy_data()
        
        for learn_sigma in [False, True]:
            print(f"\n--- Testing Training Pipeline with LearnSigma={learn_sigma} ---")
            create_test_config(learn_sigma)
            override_denoiser_config_learnsigma(learn_sigma)
            run_training()
            verify_output(learn_sigma)
            
            # intermediate cleanup of logs for the next iteration
            if os.path.exists(TEMP_LOG_DIR): shutil.rmtree(TEMP_LOG_DIR)
            
    finally:
        # Restore original denoiser config
        with open(denoiser_cfg_path, 'wb') as f:
            f.write(orig_cfg_bytes)
        cleanup()

if __name__ == "__main__":
    test_denoiser_training_pipeline()
