from torchaudio import transforms, datasets, info, load
from fastapi import FastAPI, UploadFile, File, HTTPException, APIRouter, Depends
import torch, torchaudio
import torch.nn as nn
import torch.nn.functional as F
from torchaudio import transforms
import io
import soundfile as sf
import os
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


classes = ['air_conditioner', 'car_horn', 'children_playing', 'dog_bark', 'drilling',
           'engine_idling', 'gun_shot', 'jackhammer', 'siren', 'street_music']


numer_classes = len(classes)

class CheckAudio(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((8,8))
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(64 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    )
  def forward(self, x):
    x = x.unsqueeze(1)
    x = self.first(x)
    x = self.second(x)
    return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

labels = torch.load('label_urban.pth', weights_only=False)
index_to_label = {ind: lab for ind, lab in enumerate(labels)}
model = CheckAudio()
model.load_state_dict(torch.load("model_urban.pth", map_location=device))
model.to(device)
model.eval()

transform = transforms.MelSpectrogram(
    sample_rate=16000,
    n_mels=64
)
max_len = 500


def change_audio(wf, sr):
    if sr != 16000:
        new_sr = transforms.Resample(orig_freq=sr, new_freq=16000)
        wf = new_sr(torch.tensor(wf))

    spec = transform(wf).squeeze(0)
    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]
    if spec.shape[1] < max_len:
        count_len = max_len - spec.shape[1]
        spec = F.pad(spec, (0, count_len))
    return spec


urban_app = APIRouter(prefix='/urban', tags=['Urban'])


def urban_change():
    st.title('GTZAN')
    st.write('Загрузите аудио, модель попытается её распознать')

    file = st.file_uploader('Выберите WAV файл', type=['wav'])

    if file:
        st.audio(file)
        if st.button('Определить аудио'):
            try:
                data = file.read()
                if not data:
                    raise HTTPException(status_code=400, detail='Empty file')
                wf, sr = sf.read(io.BytesIO(data), dtype='float32')
                wf = torch.tensor(wf).T

                spec = change_audio(wf, sr).to(device)

                with torch.no_grad():
                    y_pred = model(spec)
                    pred_idx = torch.argmax(y_pred, dim=1)
                    if pred_idx.numel() == 1:
                        pred_ind = pred_idx.item()
                    else:
                        pred_ind = pred_idx[0].item()
                    pred_class = classes[pred_ind]
                    confidence = torch.softmax(y_pred, dim=1)[0][pred_ind].item()
                st.success(f"index: {pred_idx}, class: {pred_class}")
                st.info(f"Точность: {confidence:.4f}")

                # --- ДОБАВЛЯЕМ В БАЗУ ---
                db = SessionLocal()
                try:
                    new_entry = Module(
                        model_name="urban",
                        status="audio",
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
                st.error(f"Произошла ошибка: {str(e)}")

    else:
         st.info('Загрузите аудио файл')