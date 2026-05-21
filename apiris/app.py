import streamlit as st

# Asumiendo que tu función predict_species está en functions.py
from functions import predict_species

# Configuración de la página
st.set_page_config(
    page_title="Iris Predictor Pro",
    page_icon="🌸",
    layout="centered",
)

# Estilo personalizado con Markdown (Opcional pero recomendado)
st.markdown(
    """
  <style>
  .main {
    background-color: #f5f7f9;
  }
  .stButton>button {
    width: 100%;
    border-radius: 5px;
    height: 3em;
    background-color: #4CAF50;
    color: white;
  }
  </style>
  """,
    unsafe_allow_html=True,
)

# Encabezado con imagen/icono
st.title("🌸 Clasificador de Flores Iris")
st.write("Introduce las dimensiones de la flor para obtener una predicción instantánea.")
st.divider()

# Organización en columnas para que se vea más limpio que en Tkinter
col1, col2 = st.columns(2)
with col1:
    sepal_l = st.number_input("Sépalo: Largo (cm)", min_value=0.0, step=0.1, format="%.1f")
    sepal_w = st.number_input("Sépalo: Ancho (cm)", min_value=0.0, step=0.1, format="%.1f")
with col2:
    petal_l = st.number_input("Pétalo: Largo (cm)", min_value=0.0, step=0.1, format="%.1f")
    petal_w = st.number_input("Pétalo: Ancho (cm)", min_value=0.0, step=0.1, format="%.1f")

st.divider()

# Botón de acción
if st.button("🚀 Clasificar Especie"):
    # Verificación simple de que los valores no sean cero
    if all([sepal_l, sepal_w, petal_l, petal_w]):
        try:
            # Llamamos a tu función original
            result = predict_species(sepal_l, sepal_w, petal_l, petal_w)

            # Mostramos el resultado con un mensaje de éxito visual
            st.balloons()  # ¡Un toque de celebración!
            st.success(f"### Resultado: La especie es {result}")

            # Tip extra: Podrías añadir una imagen según el resultado
            # if result == 'setosa': st.image('setosa.jpg')

        except Exception as e:
            st.error(f"Hubo un error en la predicción: {e}")
    else:
        st.warning("Por favor, asegúrate de que todos los valores sean mayores a 0.")

# Pie de página
st.caption("Desarrollado usando Streamlit y Python")