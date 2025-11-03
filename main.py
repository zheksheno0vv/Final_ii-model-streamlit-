from fastapi import FastAPI
import uvicorn
from all_project.image import cifar100,  fashion_mnist, mnist
from all_project.audio import urban, gtzan, speech
from all_project.text import news
from all_project.db.database import SessionLocal
import streamlit as st


all_app = FastAPI(title="FinalProjects")


async def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


st.title("Добро пожаловать в AI Models")
st.markdown("Используйте обученные модели (изображений, аудио, текста")

with st.sidebar:
    st.header('Выбор')
    name = st.radio('Тандоо', ['GTZAN', 'Speech Commands', 'UrbanSound8K', 'CIFAR100', 'Fashion_MNIST', 'MNIST', 'AG NEWS'])

if name == 'GTZAN':
    gtzan.gtzan_change()
elif name == 'Speech Commands':
    speech.speech_change()
elif name == 'UrbanSound8K':
    urban.urban_change()
if name == 'AG NEWS':
    news.news_change()
if name == 'CIFAR100':
    cifar100.cifar100_change()
elif name == 'MNIST':
    mnist.mnist_change()
elif name == 'Fashion_MNIST':
    fashion_mnist.fashion_change()

all_app.include_router(mnist.check_image_app)
all_app.include_router(fashion_mnist.check_image_app)
all_app.include_router(cifar100.check_image_app)

all_app.include_router(gtzan.audio_App)
all_app.include_router(speech.check_audio)
all_app.include_router(urban.urban_app)
all_app.include_router(news.new_app)






if __name__ == "__main__":
    uvicorn.run(all_app, host="127.0.0.1", port=8001)
