from fastapi import FastAPI, UploadFile, File, HTTPException, APIRouter, Depends
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
import streamlit as st
from all_project.db.database import SessionLocal
from all_project.db.models import Module
# from all_project.db.schema import ModuleSchema
from sqlalchemy.orm import Session

async def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


cifar100_labels = {0: 'apple', 1: 'aquarium_fish', 2: 'baby', 3: 'bear', 4: 'beaver', 5: 'bed', 6: 'bee', 7: 'beetle', 8: 'bicycle', 9: 'bottle', 10: 'bowl', 11: 'boy', 12: 'bridge', 13: 'bus', 14: 'butterfly', 15: 'camel', 16: 'can', 17: 'castle', 18: 'caterpillar', 19: 'cattle', 20: 'chair', 21: 'chimpanzee',
                   22: 'clock', 23: 'cloud', 24: 'cockroach', 25: 'couch', 26: 'crab', 27: 'crocodile', 28: 'cup', 29: 'dinosaur', 30: 'dolphin', 31: 'elephant', 32: 'flatfish', 33: 'forest', 34: 'fox', 35: 'girl', 36: 'hamster', 37: 'house', 38: 'kangaroo', 39: 'keyboard', 40: 'lamp', 41: 'lawn_mower', 42: 'leopard',
                   43: 'lion', 44: 'lizard', 45: 'lobster', 46: 'man', 47: 'maple_tree', 48: 'motorcycle', 49: 'mountain', 50: 'mouse', 51: 'mushroom', 52: 'oak_tree', 53: 'orange', 54: 'orchid', 55: 'otter', 56: 'palm_tree', 57: 'pear', 58: 'pickup_truck', 59: 'pine_tree', 60: 'plain', 61: 'plate', 62: 'poppy', 63: 'porcupine',
                   64: 'possum', 65: 'rabbit', 66: 'raccoon', 67: 'ray', 68: 'road', 69: 'rocket', 70: 'rose', 71: 'sea', 72: 'seal', 73: 'shark', 74: 'shrew', 75: 'skunk', 76: 'skyscraper', 77: 'snail', 78: 'snake', 79: 'spider', 80: 'squirrel', 81: 'streetcar', 82: 'sunflower', 83: 'sweet_pepper', 84: 'table',
                   85: 'tank', 86: 'telephone', 87: 'television', 88: 'tiger', 89: 'tractor', 90: 'train', 91: 'trout', 92: 'tulip', 93: 'turtle', 94: 'wardrobe', 95: 'whale', 96: 'willow_tree', 97: 'wolf', 98: 'woman', 99: 'worm'}


class VGGsmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 100)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x



transform =transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor()
])

check_image_app =APIRouter(prefix='/Cifar100', tags=['CIFAR100'])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model =VGGsmall()
model.load_state_dict(torch.load('model_vgg(100).pth',map_location=device))
model.to(device)
model.eval()

def cifar100_change():
    st.title('CIFAR 100')
    st.write('Загрузити изброженния  и модел  пабробует ее распознать')
    file= st.file_uploader('Выберити изброжение', type=['png', 'jpg', 'jpeg ', 'svg'])

    if not file:
        st.info('Загружити файл')
    else:
        st.image(file,caption='Загружоное избражение')

        if st.button('Опредилит изброжение'):
            try:
                image_data = file.read()

                if not image_data:
                    raise HTTPException(status_code=400, detail='Файл кошулган жок')
                img = Image.open(io.BytesIO(image_data)).convert('RGB')
                img_tensor = transform(img).unsqueeze(0).to(device)

                with torch.no_grad():
                     y_pred = model(img_tensor)
                     pred = y_pred.argmax(dim=1).item()
                     pred_name = cifar100_labels[pred]
                     confidence = torch.softmax(y_pred, dim=1)[0][pred].item()
                st.success(f'Индекс: {pred}, Жанр: {pred_name}')
                st.info(f"Точность: {confidence:.4f}")

                # --- ДОБАВЛЯЕМ В БАЗУ ---
                db = SessionLocal()
                try:
                    new_entry = Module(
                        model_name="cifar100",
                        status="image",
                        input_path=file.name,
                        prediction=pred_name,
                        confidence=confidence
                    )
                    db.add(new_entry)
                    db.commit()
                    db.refresh(new_entry)
                    st.write(f"Запись добавлена в базу, ID: {new_entry.id}")
                finally:
                     db.close()
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
