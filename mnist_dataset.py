import torch 
from torch.utils.data import Dataset
import idx2numpy
import numpy as np

def collate_fn(items: list) -> dict[torch.Tensor]:
    images = [np.expand_dims(item.image, axis=0) for item in items]
    labels = [item.label for item in items]
    
    images = np.stack(images, axis=0)
    labels = np.stack(labels, axis=0)

    return {
        "image": torch.tensor(images, dtype=torch.float32)/ 255.0,
        "label": torch.tensor(labels, dtype=torch.long)
    }

class Item:
    def __init__ (self, image, label):
        self.image = image
        self.label = label

class MNISTDataset(Dataset):
    def __init__ (self, image_path: str, label_path: str):
        images = idx2numpy.convert_from_file(image_path)
        labels = idx2numpy.convert_from_file(label_path)
        
        self._data = [
            Item(
                image=np.array(image),
                label=label
            )
            for image, label in zip(images.tolist(), labels.tolist())
        ]
    
    def __len__ (self) -> int:
        return len(self._data)
    
    def __getitem__ (self, index: int) -> dict:
        return self._data[index] 