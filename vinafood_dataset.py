import torch
from torch.utils.data import Dataset
import os
import cv2 as cv


def collate_fn (samples: list[dict])->dict:
    images = [sample["image"] for sample in samples]
    labels = [sample["label"] for sample in samples]
 
    images = torch.stack(images, dim=0)
    labels = torch.tensor(labels)
  
    return {
        "images": images,
        "labels": labels
    }

class VinafoodDataset(Dataset):

    def __init__(self, path: str, image_size: tuple[int, int]):
        super().__init__()
        self.image_size = image_size

        self.label2idx = {}
        self.idx2label = {}     

        self.data = self.load_data(path)

    def load_data(self, path: str):

        data = []
        label_id = 0

        for folder in os.listdir(path):
            label_name = folder
            if label_name not in self.label2idx:
                self.label2idx[label_name] = label_id
                self.idx2label[label_id] = label_name
                label_id += 1
      
            current_label_id = self.label2idx[label_name]
            folder_path = os.path.join(path, folder)         

            for image_file in os.listdir(folder_path):
                image_path = os.path.join(folder_path, image_file)


                data.append({
                    "image_path": image_path,
                    "label": current_label_id 
                })

        return data

   

    def __len__(self):
        return len(self.data)
   

    def __getitem__(self, index):

        item = self.data[index]   
        image_path = item["image_path"]
        label = item["label"] 


        image = cv.imread(image_path)
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB) 
        image = cv.resize(image, self.image_size)

        image = torch.tensor(image, dtype=torch.float32) / 255.0
        image = image.permute(2, 0, 1) # Chuyển từ (H, W, C) -> (C, H, W)

        return {
            "image": image,
            "label": label
        }

