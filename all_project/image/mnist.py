from fastapi import FastAPI, UploadFile, File, HTTPException, APIRouter, Depends
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import  Image
from torchvision.datasets import MNIST
from all_project.db.database import SessionLocal
from all_project.db.models import Module
# from all_project.db.schema import ModuleSchema
from sqlalchemy.orm import Session
import streamlit as st

async def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class CheckImage(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )
    self.fc = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16 * 14 * 14, 64),
        nn.ReLU(),
        nn.Linear(64, 10)
    )
  def forward(self, x):
    x = self.first(x)
    x = self.fc(x)
    return x

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])
check_image_app = APIRouter(prefix='/mnist', tags=['MNIST'])
type_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckImage()
model.load_state_dict(torch.load('model_mnist.pth', map_location=type_device))
model.to(type_device)
model.eval()


def mnist_change():
    st.title("MNIST — Распознавание рукописных цифр 🔢")
    st.write("Загрузите изображение с цифрой (0–9), модель определит число.")
    file = st.file_uploader("Загрузите изображение", type=["png", "jpg", "jpeg"])

    if not file:
        st.info('Загружити файл')
    else:
        st.image(file,caption='Загружоное избражение')

        if st.button('Опредилит изброжение'):
            try:
                image_data = file.read()
                if not image_data:
                    raise  HTTPException(status_code=400, detail='Файл кошулган жок')

                img = Image.open(io.BytesIO(image_data))
                img_tensor = transform(img).unsqueeze(0).to(type_device)

                with torch.no_grad():
                    y_pred = model(img_tensor)
                    pred = y_pred.argmax(dim=1).item()
                    pred_class = str(pred)
                    confidence = torch.softmax(y_pred, dim=1)[0][pred].item()
                st.success(f'Индекс: {pred}, Жанр: {pred_class}')
                st.info(f"Точность: {confidence:.4f}")

                # --- ДОБАВЛЯЕМ В БАЗУ ---
                db = SessionLocal()
                try:
                    new_entry = Module(
                        model_name="MNIST",
                        status="image",
                        input_path=file.name,
                        prediction=pred_class,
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
