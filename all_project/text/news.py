
import torch
import torchtext
from fastapi import FastAPI, APIRouter, Depends
from pydantic import BaseModel
import uvicorn
import torch.nn as nn
from torchtext.data import get_tokenizer
from googletrans import Translator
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



classes = ['Word', 'Sport', 'Business', 'Sci/Tech']

class Check_NEWS(nn.Module):
  def __init__(self, vocab_size):
    super().__init__()
    self.first_embedding = nn.Embedding(vocab_size, 64)
    self.lstm = nn.LSTM(64, 128, batch_first=True)
    self.lin = nn.Linear(128, 4)

  def forward(self, text):
    first = self.first_embedding(text)
    _, (hid, _) = self.lstm(first)
    return self.lin(hid[-1])


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab = torch.load('new_vocab.pth')

tokenizer = get_tokenizer('basic_english')
def change_words(words):
  return [vocab[i] for i in tokenizer(words)]

model = Check_NEWS(len(vocab))
model.load_state_dict(torch.load('model_new.pth', map_location=device))
model.to(device)
model.eval()


translator = Translator()
new_app = APIRouter(prefix='/news', tags=['AG NEWS CLASSICATIONS'])

class TextSchema(BaseModel):
  text: str

class TextOutSchema(BaseModel):
  text: str
  label :str


def news_change():
    st.title("Классификация новостей (AG News)")
    st.write("Введите текст новости — модель определит её категорию.")

    text_input = st.text_area("Введите текст", placeholder="Например: Microsoft представила новый ИИ для бизнеса...")

    if st.button("Определить текст"):
        if not text_input.strip():
            st.warning("Пожалуйста, введите текст.")
            return

        with st.spinner("Перевожу и анализирую..."):
            # Безопасный перевод
            try:
                translated = translator.translate(text_input, dest='en').text
            except Exception as e:
                st.warning(f"Не удалось перевести текст: {e}")
                translated = text_input  # fallback на оригинальный текст

            st.info(f"Текст для классификации: {translated}")

            # Токенизация и подготовка тензора
            tokens = change_words(translated)
            if not tokens:
                st.error("Не удалось распознать слова в тексте.")
                return

            text_tensor = torch.tensor(tokens, dtype=torch.int64).unsqueeze(0).to(device)

            # Предсказание
            with torch.no_grad():
                y_pred = model(text_tensor)
                pred_idx = torch.argmax(y_pred, dim=1).item()
                confidence = torch.softmax(y_pred, dim=1)[0][pred_idx].item()
                label = classes[pred_idx]

            # --- Добавление в базу ---
            try:
                db = SessionLocal()
                new_entry = Module(
                    model_name="AG NEWS",
                    status="text",
                    input_path=None,
                    prediction=label,
                    confidence=confidence
                )
                db.add(new_entry)
                db.commit()
                db.refresh(new_entry)
            finally:
                db.close()

            # --- Вывод результата ---
            st.success(f"Категория: {label}")
            st.metric("Уверенность", f"{confidence*100:.2f}%")
            st.caption(f"ID записи в БД: {new_entry.id}")
