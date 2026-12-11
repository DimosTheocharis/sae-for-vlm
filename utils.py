from torch.utils.data import DataLoader, Subset, Dataset
from PIL import Image
from torchvision.datasets import ImageNet, ImageFolder
import torch.nn as nn
from models.clip import Clip
from models.dino import Dino
from models.siglip import Siglip
import os
from transformers import AutoTokenizer, CLIPTextModelWithProjection

IMG_EXTENSIONS = ('.jpeg', '.jpg', '.png')

class FlatImageNet(Dataset):
    """ImageNet split stored as a flat folder (Hugging Face `imagenet-1k` layout),
    with the wnid at the end of each file name, e.g. ILSVRC2012_val_00000001_n01751748.JPEG.
    Labels are indices into the sorted wnids, the same as torchvision's ImageNet/ImageFolder."""
    def __init__(self, root, transform=None):
        self.transform = transform
        files = sorted(f for f in os.listdir(root) if f.lower().endswith(IMG_EXTENSIONS))
        if not files:
            raise RuntimeError(f"No images found in {root}")
        wnids = [os.path.splitext(f)[0].rsplit('_', 1)[-1] for f in files]
        bad = [f for f, w in zip(files, wnids) if not w.startswith('n')]
        if bad:
            raise RuntimeError(f"Could not parse a wnid from file names like {bad[0]!r} in {root}")
        self.classes = sorted(set(wnids))
        self.class_to_idx = {w: i for i, w in enumerate(self.classes)}
        self.samples = [(os.path.join(root, f), self.class_to_idx[w]) for f, w in zip(files, wnids)]
        self.imgs = self.samples
        self.targets = [t for _, t in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        return img, target

def get_imagenet(root, split, transform):
    split_dir = os.path.join(root, split)
    if os.path.exists(os.path.join(root, 'meta.bin')) or \
            any(f.endswith('.tar') or f.endswith('devkit_t12.tar.gz') for f in os.listdir(root)):
        return ImageNet(root=root, split=split, transform=transform)  # official layout
    if not os.path.isdir(split_dir):
        raise RuntimeError(f"Expected a '{split}' folder in {root} (extract {split}_images.tar.gz there)")
    if any(os.path.isdir(os.path.join(split_dir, d)) for d in os.listdir(split_dir)):
        return ImageFolder(root=split_dir, transform=transform)  # split/<wnid>/*.JPEG
    return FlatImageNet(split_dir, transform=transform)  # flat Hugging Face layout

def get_collate_fn(processor):
    def collate_fn(batch):
        images = [img[0] for img in batch]
        return processor(images=images, return_tensors="pt", padding=True)
    return collate_fn

def get_dataset(args, preprocess, processor, split, subset=1.0):
    if args.dataset_name == 'cc3m':
        # if subset < 1.0:
        #     raise NotImplementedError
        # return get_cc3m(args, preprocess, split)
        raise NotImplementedError
    elif args.dataset_name == 'inat_birds':
        ds = ImageFolder(root=os.path.join(args.data_path, split), transform=preprocess)
    elif args.dataset_name == 'inat':
        ds = ImageFolder(root=os.path.join(args.data_path, split), transform=preprocess)
    elif args.dataset_name == 'imagenet':
        ds = get_imagenet(args.data_path, split, preprocess)
    elif args.dataset_name == 'cub':
        ds = ImageFolder(root=os.path.join(args.data_path, split), transform=preprocess)

    keep_every = int(1.0 / subset)
    if keep_every > 1:
        ds = Subset(ds, list(range(0, len(ds), keep_every)))
    if processor is not None:
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=get_collate_fn(processor))
    else:
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    return ds, dl

def get_model(args):
    if args.model_name.startswith('clip'):
        clip = Clip(args.model_name, args.device)
        return clip, clip.processor
    elif args.model_name.startswith('dino'):
        dino = Dino(args.model_name, args.device)
        return dino, dino.processor
    elif args.model_name.startswith('siglip'):
        siglip = Siglip(args.model_name, args.device)
        return siglip, siglip.processor

def get_text_model(args):
    if args.model_name.startswith('clip'):
        model = CLIPTextModelWithProjection.from_pretrained(f"openai/{args.model_name}").to(args.device)
        tokenizer = AutoTokenizer.from_pretrained(f"openai/{args.model_name}")
        return model, tokenizer

class IdentitySAE(nn.Module):
    def encode(self, x):
        return x
    def decode(self, x):
        return x
