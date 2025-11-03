import io
import streamlit as st
from fastapi  import FastAPI, UploadFile, HTTPException, File,APIRouter, Depends
import torch
import torch.nn as nn
import torchaudio
import torch.nn.functional as F
import io
import uvicorn
import soundfile as sf
import torchaudio.transforms as transforms
from all_project.db.database import SessionLocal
from all_project.db.models import Module
# from all_project.db.schema import ModuleSchema
from sqlalchemy.orm import Session

class CheckAudio(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3,padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3,padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((8, 8))
        )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    )

  def forward(self, x):
    x = x.unsqueeze(1)
    x = self.first(x)
    x = self.second(x)
    return x

type_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform = transforms.MelSpectrogram(
  sample_rate=22050,
  n_mels=64
  )
max_len = 500

genres = torch.load('label_gtzan.pth')
index_to_label =  {ind:lab for ind,lab in enumerate(genres)}
model = CheckAudio()
model.load_state_dict(torch.load('audio_gtzan.pth',map_location=type_device))
model.to(type_device)
model.eval()


audio_App = APIRouter(prefix='/gtzan', tags=['Gtzan'])

async def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def  change_audio(wf,sr):
    if sr != 22050:
        resample = transforms.Resample(orig_freq=sr, new_freq=22050)
        wf = resample(wf)

    spec = transform(wf).squeeze(0)

    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]

    if spec.shape[1] < max_len:
        count_len = max_len - spec.shape[1]
        spec = F.pad(spec, (0, count_len))

    return spec

def gtzan_change():
    st.title('GTZAN')
    st.write('Загрузите аудио, модель попытается её распознать')

    file = st.file_uploader('Выберите WAV файл', type=['wav'])

    if file:
        st.audio(file)
        if st.button('Определить аудио'):
            try:
                data = file.read()
                if not data:
                    st.error('Файл пустой')
                    return

                wf, sr = sf.read(io.BytesIO(data), dtype='float32')
                wf = torch.tensor(wf).T
                spec = change_audio(wf, sr).unsqueeze(0).to(type_device)

                with torch.no_grad():
                    y_pred = model(spec)
                    pred_ind = torch.argmax(y_pred, dim=1).item()
                    pred_class = index_to_label[pred_ind]
                    confidence = torch.softmax(y_pred, dim=1)[0, pred_ind].item()

                st.success(f'Индекс: {pred_ind}, Жанр: {pred_class}')
                st.info(f"Точность: {confidence:.4f}")

                # --- Сохранение в базу ---
                db = SessionLocal()
                try:
                    new_entry = Module(
                        model_name="GTZAN",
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