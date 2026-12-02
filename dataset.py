from pathlib import Path
import csv
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def load_split(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows or any(not r.get('image') or not r.get('patient_id') for r in rows):
        raise ValueError(f'{path}: image and patient_id are required')
    if len({r['image'] for r in rows}) != len(rows):
        raise ValueError(f'{path}: duplicate image paths')
    return rows


def check_splits(splits):
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            for key in ('patient_id', 'image'):
                if {r[key] for r in splits[a]} & {r[key] for r in splits[b]}:
                    raise ValueError(f'{key} overlap between {a} and {b}')


def geometry(image, mask, size, train):
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    if mask is not None:
        mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    if not train:
        return image, mask
    if random.random() < .5:
        side = random.randint(int(size*.8), size)
        y, x = random.randint(0, size-side), random.randint(0, size-side)
        image = cv2.resize(image[y:y+side, x:x+side], (size, size))
        if mask is not None:
            mask = cv2.resize(mask[y:y+side, x:x+side], (size,size), interpolation=cv2.INTER_NEAREST)
    for axis in (0, 1):
        if random.random() < .5:
            image = np.flip(image, axis).copy()
            if mask is not None:
                mask = np.flip(mask, axis).copy()
    if random.random() < .5:
        m = cv2.getRotationMatrix2D((size/2, size/2), random.uniform(-10,10), random.uniform(.9,1.1))
        m[:, 2] += [random.uniform(-.05,.05)*size, random.uniform(-.05,.05)*size]
        image = cv2.warpAffine(image, m, (size,size), borderMode=cv2.BORDER_REFLECT_101)
        if mask is not None:
            mask = cv2.warpAffine(mask, m, (size,size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return image, mask


def strong_augment(images):
    # Appearance-only transforms; no change to the teacher's spatial mapping.
    device = images.device
    result = []
    for x in images.detach().cpu().permute(0,2,3,1).numpy():
        x = np.clip(x*255, 0,255).astype(np.uint8)
        if random.random() < .3:
            lab = cv2.cvtColor(x, cv2.COLOR_RGB2LAB)
            lab[:,:,0] = cv2.createCLAHE(clipLimit=2., tileGridSize=(8,8)).apply(lab[:,:,0])
            x = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        x = x.astype(np.float32)/255.
        if random.random() < .5:
            x = x*random.uniform(.8,1.2) + random.uniform(-.1,.1)
        if random.random() < .3:
            x = np.clip(x,0,1)**random.uniform(.8,1.2)
        if random.random() < .3:
            x += np.random.normal(0,.025,x.shape).astype(np.float32)
        if random.random() < .3:
            x = cv2.GaussianBlur(x,(3,3),random.uniform(.2,1.2))
        result.append(np.clip(x,0,1))
    return torch.from_numpy(np.stack(result)).permute(0,3,1,2).contiguous().to(device)


class ColposcopyDataset(Dataset):
    def __init__(self, root, rows, size=512, labeled=True, train=False):
        self.root, self.rows = Path(root), rows
        self.size, self.labeled, self.train = size, labeled, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = cv2.imread(str(self.root / row['image']), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(row['image'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = None
        if self.labeled:
            if not row.get('mask'):
                raise ValueError('Missing mask: '+row['image'])
            mask = cv2.imread(str(self.root / row['mask']), cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise FileNotFoundError(row['mask'])
            if mask.ndim != 2 or mask.shape != image.shape[:2] or not np.isin(mask,[0,1,2,3]).all():
                raise ValueError('Mask must be aligned and contain integer IDs 0..3: '+row['mask'])
        image, mask = geometry(image, mask, self.size, self.train)
        item = {'image': torch.from_numpy(image.copy()).permute(2,0,1).float()/255.,
                'path': row['image'], 'patient_id': row['patient_id']}
        if mask is not None:
            item['mask'] = torch.from_numpy(mask.astype(np.int64))
        return item
