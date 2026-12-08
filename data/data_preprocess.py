"""
Dataset preprocessing for IR-VIS image fusion.

Supports MSRS, LLVIP, TNO and similar IR-VIS paired datasets.
"""

from torch.utils.data import Dataset
from PIL import Image
import os
import random
import warnings
import torchvision.transforms.functional as TF


class FusionDataset(Dataset):
    """
    Dataset class for IR-VIS image pairs.

    Expects directory structure:
        root_dir/
        └── IR/
            ├── image1.png
            ├── image2.png
            ...
        └── VIS/
            ├── image1.png
            ├── image2.png
            ...

    Args:
        root_dir: Path to IR images directory (VIS path derived by replacing 'IR/' with 'VIS/')
    """

    def __init__(self, root_dir):
        self.root_dir = root_dir
        img_path = sorted(os.listdir(self.root_dir))
        img_ir_list_path = [self.root_dir + '/' + x for x in img_path]

        # Validate VIS counterparts exist
        valid_pairs = []
        for ir_path in img_ir_list_path:
            vis_path = ir_path.replace('IR/', 'VIS/')
            if os.path.exists(vis_path):
                valid_pairs.append(ir_path)
            else:
                warnings.warn(f"VIS file not found for {ir_path}, skipping.")

        self.img_ir_path = valid_pairs
        print(f"[FusionDataset] {len(self.img_ir_path)} IR-VIS pairs loaded from {root_dir}")

    def transform(self, img_ir, img_vis):
        """Apply synchronized transforms to IR-VIS pair."""
        # Convert to grayscale
        img_ir = TF.to_grayscale(img_ir)
        img_vis = TF.to_grayscale(img_vis)

        # Synchronized random horizontal flip
        if random.random() > 0.5:
            img_ir = TF.hflip(img_ir)
            img_vis = TF.hflip(img_vis)

        # Synchronized random vertical flip
        if random.random() > 0.5:
            img_ir = TF.vflip(img_ir)
            img_vis = TF.vflip(img_vis)

        # Convert to tensor
        img_ir = TF.to_tensor(img_ir)
        img_vis = TF.to_tensor(img_vis)
        return img_ir, img_vis

    def __getitem__(self, idx):
        img_ir_name = self.img_ir_path[idx]
        img_vis_name = img_ir_name.replace('IR/', 'VIS/')
        img_ir = Image.open(img_ir_name)
        img_vis = Image.open(img_vis_name)
        img_ir, img_vis = self.transform(img_ir, img_vis)
        return img_ir, img_vis

    def __len__(self):
        return len(self.img_ir_path)


# Backward compatibility alias
data_preprocess = FusionDataset
