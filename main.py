import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import(
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image

def load_model():
    model = MobileNetV2(weights="imagenet")
    return model

def preprocess(image):
    img = np.array(image)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img


def classified_image(model, image):
    try:
        processed_image = preprocess(image)  # Endret fra preprocess_image til preprocess
        predictions = model.predict(processed_image)
        decoded_predictions = decode_predictions(predictions, top=3)[0]

        return decoded_predictions
    
    except Exception as e:
        st.error(f"Error classifiying image {str(e)}")
        return None


def main():
    st.title("Image classifier")
    st.set_page_config(page_title="AI Bilde Classifier", page_icon="!!!!", layout="centered")
    st.write ("Last opp et bilde og la AI fortelle hva det er i den")

    @st.cache_resource
    def load_cashed_model():
        return load_model()
    
    model = load_cashed_model()

    uploaded_file = st.file_uploader("Velg et bilde....", type=["jpg", "png"])

    if uploaded_file is not None:
        image = st.image(
            uploaded_file, caption="Uploaded image", use_container_width=True
        )
        btn = st.button("Classified image")

        if btn:
            with st.spinner("Analyserer bilde"):
                image = Image.open(uploaded_file)
                predictions = classified_image(model, image)

                if predictions:
                    st.subheader("Predictions")
                    for _, label, score in predictions:
                        st.write(f"**{label}**: {score:.2%}")

if __name__ == "__main__":
    main()

