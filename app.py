from io import BytesIO
import os
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st

from scripts.predict_image import predict_image


ROOT = Path(__file__).resolve().parent
DEMO_MODEL = ROOT / "artifacts/image_forest/random_forest.joblib"
DEMO_IMAGE = ROOT / "data/fixture/raw/test/competition_001.jpg"


def main() -> None:
    st.set_page_config(page_title="Классификация планктона", page_icon="🔬")
    st.title("Классификация планктона")

    configured_model = os.getenv("PLANKTON_MODEL")
    model_path = Path(configured_model) if configured_model else DEMO_MODEL
    if not model_path.is_file():
        st.error("Файл модели отсутствует. Подготовьте модель по инструкции в README.")
        return
    if not configured_model:
        st.info("Демонстрационная модель обучена на синтетических изображениях.")

    upload = st.file_uploader("Загрузите изображение", type=["jpg", "jpeg", "png"])
    if upload is not None:
        image_bytes = upload.getvalue()
    elif not configured_model and DEMO_IMAGE.is_file() and st.button("Открыть тестовое изображение"):
        image_bytes = DEMO_IMAGE.read_bytes()
    else:
        return

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            if source.format not in {"JPEG", "PNG"}:
                st.error("Поддерживаются только файлы JPEG и PNG.")
                return
            preview = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("Изображение повреждено или не поддерживается.")
        return

    try:
        probabilities = predict_image(model_path, BytesIO(image_bytes))
    except (OSError, ValueError, KeyError):
        st.error("Не удалось получить прогноз. Проверьте файл модели и её схему признаков.")
        return

    st.image(preview, caption="Входное изображение", width=250)
    st.subheader("Вероятности классов")
    ranked = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))
    st.dataframe(
        [{"Класс": name, "Вероятность, %": probability * 100} for name, probability in ranked],
        hide_index=True,
        column_config={"Вероятность, %": st.column_config.NumberColumn(format="%.2f")},
    )


if __name__ == "__main__":
    main()
