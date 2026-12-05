import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Configurar la página web de la aplicación
st.set_page_config(page_title="Predicción de Consumo (MPG)", page_icon="🚗", layout="centered")

st.title("🚗 Predicción de Eficiencia de Combustible (MPG)")
st.write("Esta aplicación estima el rendimiento en millas por galón (mpg) de un automóvil con base en sus características técnicas (sin el año del modelo) utilizando una Red Neuronal (MLP).")

# 1. Cargar preprocesadores y modelo
@st.cache_resource
def load_assets():
    encoder = joblib.load('encoder_origin.joblib')
    imputer = joblib.load('knn_imputer.joblib')
    scaler = joblib.load('minmax_scaler.joblib')
    model = joblib.load('best_mlp_model.joblib')
    return encoder, imputer, scaler, model

try:
    encoder, imputer, scaler, model = load_assets()
    st.success("¡Modelos y preprocesadores cargados correctamente!")
except Exception as e:
    st.error(f"Error al cargar los archivos .joblib. Asegúrate de tener los archivos listos. Detalle: {e}")
    st.stop()

# 2. Formulario para la entrada de datos del usuario
st.header("Características del Automóvil")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        cylinders = st.number_input(
            "Número de Cilindros (cylinders):",
            min_value=3,
            max_value=8,
            value=4,
            step=1
        )
        
        weight = st.number_input(
            "Peso en Libras (weight):",
            min_value=1500.0,
            max_value=5000.0,
            value=2800.0,
            step=50.0
        )

    with col2:
        acceleration = st.number_input(
            "Aceleración de 0 a 60 mph en segundos (acceleration):",
            min_value=8.0,
            max_value=25.0,
            value=15.0,
            step=0.1
        )

        origin = st.selectbox(
            "Región de Origen (origin):",
            options=['usa', 'europe', 'japan']
        )

    submit_button = st.form_submit_button(label="Calcular Eficiencia de Combustible")

# 3. Procesamiento y Predicción al hacer clic en el botón
if submit_button:
    input_data = pd.DataFrame({
        'cylinders': [float(cylinders)],
        'weight': [float(weight)],
        'acceleration': [float(acceleration)],
        'origin': [origin]
    })

    try:
        # Paso A: Codificación de 'origin'
        encoded_origin_arr = encoder.transform(input_data[['origin']])
        encoded_cols = encoder.get_feature_names_out(['origin'])
        encoded_origin_df = pd.DataFrame(encoded_origin_arr, columns=encoded_cols, index=input_data.index)

        # Combinar columnas
        input_data_encoded = pd.concat([input_data.drop(columns=['origin']), encoded_origin_df], axis=1)

        # Paso B: Imputación KNN
        input_imputed_arr = imputer.transform(input_data_encoded)
        input_final = pd.DataFrame(input_imputed_arr, columns=input_data_encoded.columns, index=input_data_encoded.index)

        # Paso C: Normalización MinMaxScaler (Solo 'weight', 'acceleration', 'cylinders')
        cols_to_scale = ['weight', 'acceleration', 'cylinders']
        input_final[cols_to_scale] = scaler.transform(input_final[cols_to_scale])

        # Asegurar orden exacto de columnas para el modelo (sin model_year)
        column_order = ['cylinders', 'weight', 'acceleration', 'origin_europe', 'origin_japan', 'origin_usa']
        X_input = input_final[column_order]

        # Predicción
        prediccion_mpg = model.predict(X_input)[0]

        st.markdown("---")
        st.subheader("🎯 Resultado de la Estimación")
        st.metric(
            label="Rendimiento Estimado en Combustible",
            value=f"{prediccion_mpg:.2f} mpg",
            delta=f"{(prediccion_mpg * 0.425144):.2f} km/l (en km/litro)"
        )

    except Exception as e:
        st.error(f"Ocurrió un error al procesar los datos para la predicción: {e}")
