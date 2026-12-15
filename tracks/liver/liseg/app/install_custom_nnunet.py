#!/usr/bin/env python3
from pathlib import Path
import shutil
import nnunetv2

root = Path('/workspace/DATASET')
pkg = Path(nnunetv2.__path__[0])
copies = [
    (root / 'mT_Dataset.py', pkg / 'training' / 'dataloading' / 'mT_Dataset.py'),
    (root / 'cotta_wrapper.py', pkg / 'inference' / 'cotta_wrapper.py'),
    (root / 'nnUNetTrainer.py', pkg / 'training' / 'nnUNetTrainer' / 'nnUNetTrainer.py'),
    (root / 'predict_from_raw_data.py', pkg / 'inference' / 'predict_from_raw_data.py'),
]
for src, dst in copies:
    if not src.is_file():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f'[install_custom] {src} -> {dst}')

logger_file = pkg / 'training' / 'logging' / 'nnunet_logger.py'
text = logger_file.read_text()
if 'nnUNetLogger = LocalLogger' not in text:
    logger_file.write_text(text.rstrip() + '\n\n# CARE compatibility alias for custom trainer\nnnUNetLogger = LocalLogger\n')
    print('[install_custom] added nnUNetLogger alias')
else:
    print('[install_custom] nnUNetLogger alias already present')
