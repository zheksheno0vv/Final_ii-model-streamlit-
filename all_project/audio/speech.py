from fastapi import FastAPI, UploadFile, File, HTTPException,APIRouter, Depends
import uvicorn, torch, torchaudio, io
import torch.nn as nn
from torchaudio import transforms
import torch.nn.functional as F
import soundfile as sf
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

Yes_classes = {0: 'yes', 1: 'No'}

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
        nn.AdaptiveAvgPool2d((8, 8))

    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, 2)
    )

  def forward(self, x):
    x = x.unsqueeze(1)
    x = self.first(x)
    x = self.second(x)
    return x


type_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# l\abels = torch.load('labels_yes_no.pth')
model = CheckAudio()
model.load_state_dict(torch.load('audio_yesno.pth', map_location=type_device))
model.to(type_device)
model.eval()


transform = transforms.MelSpectrogram(
    sample_rate=8000,
    n_mels=64
)
max_len = 100


def change_audio(wf, sr):
    if sr != 8000:
        new_sr = transforms.Resample(orig_freq=sr, new_freq=8000)
        wf = new_sr(wf.clone().detach())

    spec = transform(wf).squeeze(0)

    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]

    if spec.shape[1] < max_len:
        count_len = max_len - spec.shape[1]
        spec = F.pad(spec, (0, count_len))

    return spec


check_audio = APIRouter(prefix='/speech', tags=['Speech'])


def speech_change():
    st.title('GTZAN')
    st.write('Загрузите аудио, модель попытается её распознать')

    file = st.file_uploader('Выберите WAV файл', type=['wav'])

    if file:
        st.audio(file)
        if st.button('Определить аудио'):
            try:
                data = file.read()
                if not data:
                    raise HTTPException(status_code=400, detail='Файл пустой')

                wf, sr = sf.read(io.BytesIO(data), dtype='float32')
                wf = torch.tensor(wf).T

                spec = change_audio(wf, sr).unsqueeze(0).to(type_device)

                with torch.no_grad():
                    y_pred = model(spec)
                    pred_ind = torch.argmax(y_pred, dim=1).item()
                    pred_class = Yes_classes[pred_ind]
                    confidence = torch.softmax(y_pred, dim=1)[0][pred_ind].item()
                st.success(f'Индекс: {pred_ind}, Жанр: {pred_class}')
                st.info(f"Точность: {confidence:.4f}")
                # --- ДОБАВЛЯЕМ В БАЗУ ---
                db = SessionLocal()
                try:
                   new_entry = Module(
                     model_name="speech",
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


