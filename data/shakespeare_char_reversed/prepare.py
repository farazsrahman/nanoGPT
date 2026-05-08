"""
Prepare the reversed Shakespeare dataset.
Loads train.bin and val.bin from shakespeare_char, reverses the full token arrays,
and saves to shakespeare_char_reversed/. The model trained on this data learns
right-to-left autoregressive prediction on the same corpus.
"""
import os
import pickle
import numpy as np

src_dir = os.path.join(os.path.dirname(__file__), '..', 'shakespeare_char')
dst_dir = os.path.dirname(__file__)

for split in ['train', 'val']:
    data = np.fromfile(os.path.join(src_dir, f'{split}.bin'), dtype=np.uint16)
    reversed_data = data[::-1].copy()
    reversed_data.tofile(os.path.join(dst_dir, f'{split}.bin'))
    print(f"{split}: {len(data)} tokens reversed and saved")

# Copy meta.pkl unchanged — same vocab
import shutil
shutil.copy(os.path.join(src_dir, 'meta.pkl'), os.path.join(dst_dir, 'meta.pkl'))
print("meta.pkl copied")
