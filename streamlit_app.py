# Manejo de datos
import pandas as pd
import numpy as np

#Visualización de datos
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
import streamlit as st

#Analisis profundo de datos
from ydata_profiling import ProfileReport

# Generación del modelo de clasificación y explicación de resultados
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.metrics import precision_score, recall_score, f1_score, roc_curve, roc_auc_score, auc
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
import joblib
from scipy.stats import chi2_contingency


@st.cache_data
def load_csv_uploaded(uploaded_file):
    return pd.read_csv(uploaded_file, sep=',', low_memory=False)

@st.cache_data
def load_csv_from_path(path):
    return pd.read_csv(path, sep=',', low_memory=False)

# --- Interfaz ---
st.title("Modelo de Clasificación para Selección de Variables Relevantes")

st.markdown("Carga un archivo CSV, y luego selecciona Variables de Trabajo y Variable Objetivo para ejecutar el análisis")

# Carga de archivo: solo mediante uploader
uploaded = st.file_uploader("Cargar archivo CSV", type=["csv"])

if uploaded is None:
    st.info("Carga un archivo CSV para continuar")
    st.stop()
else:
    data_df = load_csv_uploaded(uploaded)

#st.write("Archivo cargado correctamente. Columnas detectadas:", list(data_df.columns)[:50])



def filtrar_columnas(df, columnas_deseadas):
    df_filtrado = df[columnas_deseadas]
    return df_filtrado

def eliminar_columnas(df, columnas_a_eliminar):
    df_filtrado = df.drop(columns=columnas_a_eliminar)
    return df_filtrado

def frecuencia_target(df, target):
  return df[target].value_counts()

def eliminar_filas_con_nulos(df):
    df_filtrado = df.dropna()
    return df_filtrado

def alistar_datos(df):
    df_filtrado=df
    df_filtrado.replace(['#NULL!', 'n/a', 'NA', 'None', ''], np.nan, inplace=True)
    df_filtrado = df_filtrado.apply(pd.to_numeric, errors='coerce')
    #df_filtrado.info()
    return df_filtrado

def transformar_infanib12mec(df, columna):
    """
    Reemplaza los valores 2 y 3 por 2 en la columna especificada del DataFrame.

    Parámetros:
    - df: DataFrame de entrada
    - columna: nombre de la columna a transformar (str)

    Retorna:
    - DataFrame con la columna transformada
    """
    df_a= df[df[columna]!=0]
    df_a[columna] = df_a[columna].replace({1: 0})
    df_a[columna] = df_a[columna].replace({2: 1})
    df_a[columna] = df_a[columna].replace({3: 1})
    return df_a

def preprocesar_datos(df, categorical_cols, numerical_cols, target):
    """
    Preprocesa los datos, convirtiando cada columna en su tipo especifico de dato.
    Elimina filas con valores nulos.
    Transforma los datos de la columna target, para dejar solo dos clases, la normal y la no normal.

    Args:
        df (pd.DataFrame): EL data frame de entrada.
        categorical_cols (list): Lista con los nombres de las variables categoricas.
        numerical_cols (list): Lista con los nombres de las variables numericas.
        target (str): Nombre de la variable target.

    Returns:
        tuple: dataframe ajustado
    """
    df=alistar_datos(df)

    # Convert columns to specified types
    for col in categorical_cols:
        df[col] = df[col].astype('category')
    for col in numerical_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df=transformar_infanib12mec(df,target)

    df=eliminar_filas_con_nulos(df)

    return df

def identificar_correlacion_var_categoricas(df, threshold=0.05):
    """
    Identifies pairs of categorical features in a DataFrame that are highly correlated
    using the Chi-squared test of independence.

    Args:
        df (pd.DataFrame): The input DataFrame.
        threshold (float): The p-value threshold for considering two variables
                           highly related. A lower threshold indicates a stronger
                           requirement for independence (i.e., a higher likelihood
                           of dependence if p-value is below the threshold).

    Returns:
        list: A list of tuples, where each tuple contains the names of the two
              highly related categorical features.
    """
    variables_altamente_relacionadas = []
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns

    for i in range(len(categorical_cols)):
        for j in range(i + 1, len(categorical_cols)):
            col1 = categorical_cols[i]
            col2 = categorical_cols[j]

            # Create a contingency table
            contingency_table = pd.crosstab(df[col1], df[col2])

            # Perform the Chi-squared test
            chi2, p, dof, expected = chi2_contingency(contingency_table)

            # Check if the p-value is below the threshold (indicating dependence)
            if p < threshold:
                variables_altamente_relacionadas.append({
                    'variable_1': col1,
                    'variable_2': col2,
                    'p_value': round(p, 5)
                })

    return pd.DataFrame(variables_altamente_relacionadas)

# Example usage (replace 'your_dataframe' with the name of your DataFrame):
# For this to work, ensure your DataFrame contains categorical columns.
# You might need to convert some columns to 'category' dtype if they are
# currently represented as numbers but are actually categorical.
# highly_correlated = identify_correlated_categorical_features(df_infanib3_5)
# print("Highly related categorical features (p-value < 0.05):")
# print(highly_correlated)

def separar_datos (df, target,numerical_cols):

    # Separate target variable
    X = df.drop(target, axis=1)
    y = df[target]

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Standardize numerical features
    scaler = StandardScaler()
    if numerical_cols:
        X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
        X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

    return X_train, X_test, y_train, y_test, scaler

def modelamiento_datos(X_train, X_test, y_train, y_test):
    """
    Trains a RandomForestClassifier model using GridSearchCV and evaluates it.

    Args:
        X_train (pd.DataFrame): Training features.
        X_test (pd.DataFrame): Testing features.
        y_train (pd.Series): Training target.
        y_test (pd.Series): Testing target.

    Returns:
        tuple: grid (GridSearchCV object), X_test (Testing features)
    """
    #Crear pipeline para evaluación de modelos
    pipeline = Pipeline([
    ("classifier",  RandomForestClassifier(random_state=10))
    ])
    #Definición de hiperparametros a evaluar
    param_grid = {
    "classifier__n_estimators": [5, 15, 20, 35], # No. de árboles
    "classifier__max_depth" : [2, 3, 7, 10,40], # Profundidad Máx. en Cada Árbol
    "classifier__class_weight": ["balanced"], #Balancear clases desbalanceadas
    "classifier__min_samples_split": [2, 5, 10,25,40]#, # Mínimo de muestras requeridas en un nodo hoja.
    #"classifier__min_samples_leaf": [1, 2, 4], # número mínimo de muestras que debe haber en un nodo hoja
    #"classifier__max_features": ['sqrt', 'log2', None] # Número de características a considerar en cada división.
    }

    #Definición del gridsearch y forma de evaluación

    scoring = {
    "precision": make_scorer(precision_score, average="macro", zero_division=0),
    "recall": make_scorer(recall_score, average="macro", zero_division=0),
    "f1": make_scorer(f1_score, average="macro", zero_division=0)
    }

    print("Iniciando identificación del modelo")

    grid = GridSearchCV(estimator=pipeline, param_grid=param_grid, scoring=scoring, refit="f1", cv=15, return_train_score=True)

    grid.fit(X_train, y_train)

    print("Mejor modelo identificado:")
    print(grid.best_params_)

    print("Generando visualizaciones de la evaluación del mejor modelo identificado")

    #Evaluación del modelo
    # Gráfica análisis sobreajuste
    best_results_df = pd.DataFrame(grid.cv_results_).iloc[grid.best_index_].reset_index().rename(columns={"index": "result", grid.best_index_: "value"})
    best_results_df = best_results_df.loc[best_results_df["result"].str.contains("split")]
    [best_results_df["split"], best_results_df["dataset"], best_results_df["metric"]] = zip(*best_results_df["result"].str.split("_"))
    best_results_df =best_results_df[best_results_df["split"]!='param']
    best_results_df["dataset"].replace({"test": "validation"}, inplace=True)
    #print(best_results_df)
    del best_results_df["result"]
    # Crear figura y ejes explícitos
    fig, ax = plt.subplots(figsize=(8, 10))
    st.markdown("### Resultados del Modelo Clasificatorio")
    sns.boxplot(data=best_results_df, y="value", x="metric", hue="dataset", showmeans=True, ax=ax)

    # Opcional: ajustar leyenda y layout
    ax.legend(title="dataset", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()

    # Mostrar en Streamlit y cerrar la figura
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

    #Análisis matrices de confusión
    train_val_preds = grid.best_estimator_.predict(X_train)
    test_preds = grid.best_estimator_.predict(X_test)

    # Figura con dos subplots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Train/Val
    train_val_cm = confusion_matrix(y_train, train_val_preds,
                                    labels=grid.best_estimator_.classes_, normalize="true")
    train_val_disp = ConfusionMatrixDisplay(confusion_matrix=train_val_cm,
                                            display_labels=grid.best_estimator_.classes_)
    train_val_disp.plot(ax=axes[0], cmap=plt.cm.Blues, colorbar=False)
    axes[0].set_title("Train/Val")

    # Test
    test_cm = confusion_matrix(y_test, test_preds,
                               labels=grid.best_estimator_.classes_, normalize="true")
    test_disp = ConfusionMatrixDisplay(confusion_matrix=test_cm,
                                       display_labels=grid.best_estimator_.classes_)
    test_disp.plot(ax=axes[1], cmap=plt.cm.Blues, colorbar=False)
    axes[1].set_title("Test")

    fig.tight_layout()

    # Mostrar la figura en Streamlit
    st.pyplot(fig)
    plt.close(fig)

    # Métricas del modelo (macro)
    prec_train = precision_score(y_train, train_val_preds, average="macro", zero_division=0)
    prec_test  = precision_score(y_test, test_preds, average="macro", zero_division=0)
    rec_train  = recall_score(y_train, train_val_preds, average="macro", zero_division=0)
    rec_test   = recall_score(y_test, test_preds, average="macro", zero_division=0)
    f1_train   = f1_score(y_train, train_val_preds, average="macro", zero_division=0)
    f1_test    = f1_score(y_test, test_preds, average="macro", zero_division=0)

    # Mostrar en Streamlit: título + tabla de métricas
    st.markdown("### Métricas del modelo")
    metrics_df = {
        "split": ["Train/Val", "Test"],
        "precision": [prec_train, prec_test],
        "recall": [rec_train, rec_test],
        "f1": [f1_train, f1_test]
    }
    st.table(metrics_df)

    return grid, X_test

def explicacion_modelo(grid, X_test, c_index, nombre_graf, sample_n=None):
    """
    Explica el modelo con SHAP y lo muestra en Streamlit.
    - grid: objeto GridSearchCV (o similar) con best_estimator_ que expone predict_proba
    - X_test: DataFrame con las columnas correctas
    - c_index: índice de la clase a explicar
    - nombre_graf: texto para el título
    - sample_n: si no es None, se toma una muestra aleatoria de tamaño sample_n de X_test para acelerar SHAP
    Retorna: (shap_values, X_t, fig)
    """
    # Asegurar DataFrame con columnas
    X_t = pd.DataFrame(X_test, columns=X_test.columns)

    # Muestreo opcional para rendimiento
    if sample_n is not None and sample_n < len(X_t):
        X_t = X_t.sample(n=sample_n, random_state=0).reset_index(drop=True)

    class_index = c_index

    def model_fn(X):
        # Acepta array o DataFrame; devuelve probabilidades de la clase interesada
        X_df = pd.DataFrame(X, columns=X_t.columns)
        return grid.best_estimator_.predict_proba(X_df)[:, class_index]

    # Crear explainer y calcular shap values
    explainer = shap.Explainer(model_fn, X_t)
    shap_values = explainer(X_t)

    # Generar la figura con Matplotlib sin mostrarla (show=False)
    plt.figure(figsize=(10, 6))
    try:
        shap.summary_plot(shap_values, X_t, plot_type="violin", show=False)
    except Exception:
        # Fallback si la API espera otros argumentos
        shap.summary_plot(shap_values.values if hasattr(shap_values, "values") else shap_values, X_t, plot_type="violin", show=False)

    plt.title(f"Impacto de las variables en el {nombre_graf}")
    fig = plt.gcf()

    # Mostrar en Streamlit
    st.pyplot(fig)

    # Limpiar figura para evitar solapamientos y liberar memoria
    plt.clf()
    plt.close(fig)

    return shap_values, X_t, fig

def explicacion_modelo_dependencia(shap_values, X_t, caracteristica_analizar, interaccion_analizar=None):
    shap.dependence_plot(caracteristica_analizar, shap_values.values, X_t, interaction_index=interaccion_analizar, show=False)
    plt.title(f"Análisis de impacto de la caracteristica {caracteristica_analizar}")
    plt.show()


def exportar_modelo(grid,nombre):
    nombre_ajustado="modelo_neurodesarrollo_"+nombre+".pkl"
    joblib.dump(grid.best_estimator_, nombre_ajustado)

def inverse_scale_numerical_features(X_scaled, scaler, numerical_cols):
    """
    Inverse scales the specified numerical columns in a DataFrame.

    Args:
        X_scaled (pd.DataFrame): DataFrame with scaled numerical features.
        scaler (StandardScaler): The scaler used for standardization.
        numerical_cols (list): List of numerical column names that were scaled.

    Returns:
        pd.DataFrame: DataFrame with inverse scaled numerical features.
    """
    X_original = X_scaled.copy()
    if numerical_cols:
        X_original[numerical_cols] = scaler.inverse_transform(X_scaled[numerical_cols])
    return X_original

def importancia_caracteristicas_no_normal (shap_values, X_t):
  # Obtener los valores SHAP absolutos medios para el modelo de Condición Anormal de Neurodesarrollo
  mean_abs_shap_values = np.abs(shap_values.values).mean(axis=0)

  # Crear un DataFrame con los nombres de las características y sus valores SHAP absolutos medios
  feature_importance = pd.DataFrame({
      'Feature': X_t.columns,
      'SHAP Importance': mean_abs_shap_values
  })

  # Ordenar el DataFrame por importancia SHAP de menor a mayor
  feature_importance_sort = feature_importance.sort_values(by='SHAP Importance', ascending=False)

  # Mostrar la lista de variables ordenadas por impacto para Condición Anormal de Neurodesarrollo
  st.write("Impacto de las variables en 'Condición Anormal de Neurodesarrollo' ordenado de mayor a menor")
  st.dataframe(feature_importance_sort) 

from scipy.stats import chi2_contingency, f_oneway, kruskal

def evaluar_correlacion_mixta(df, columnas_cat, columnas_num, threshold=0.05):
    """
    Evalúa correlación entre variables categóricas y numéricas, y sugiere posibles eliminaciones.

    Parámetros:
    - df: DataFrame de entrada
    - columnas_cat: lista de columnas categóricas
    - columnas_num: lista de columnas numéricas
    - threshold: umbral de significancia (p-value o correlación)

    Retorna:
    - DataFrame con columnas: var_1, var_2, tipo, valor, posible_eliminación
    """
    resultados = []

    # Numérica vs Numérica → Pearson
    corr_matrix = df[columnas_num].corr(method='pearson')
    for i in range(len(columnas_num)):
        for j in range(i + 1, len(columnas_num)):
            var1, var2 = columnas_num[i], columnas_num[j]
            corr_val = corr_matrix.loc[var1, var2]
            eliminar = 'Sí' if abs(corr_val) > 0.8 else 'No'
            resultados.append({
                'var_1': var1,
                'var_2': var2,
                'tipo': 'numérica vs numérica',
                'valor': round(corr_val, 4),
                'posible_eliminación': eliminar
            })

    # Categórica vs Categórica → Chi-cuadrado
    for i in range(len(columnas_cat)):
        for j in range(i + 1, len(columnas_cat)):
            col1 = columnas_cat[i]
            col2 = columnas_cat[j]

            # Create a contingency table
            contingency_table = pd.crosstab(df[col1], df[col2])

            # Perform the Chi-squared test only if the contingency table is not empty
            if not contingency_table.empty and min(contingency_table.shape) > 1:
                chi2, p, dof, expected = chi2_contingency(contingency_table)

                # Check if the p-value is below the threshold (indicating dependence)
                eliminar = 'Sí' if p < threshold else 'No'
                resultados.append({
                    'var_1': col1,
                    'var_2': col2,
                    'tipo': 'categórica vs categórica',
                    'valor': round(p, 5),
                    'posible_eliminación': eliminar
                })
            else:
                 resultados.append({
                    'var_1': col1,
                    'var_2': col2,
                    'tipo': 'categórica vs categórica',
                    'valor': 'N/A (insufficient data)',
                    'posible_eliminación': 'No'
                })


    # Categórica vs Numérica → ANOVA o Kruskal
    for cat in columnas_cat:
        for num in columnas_num:
            grupos = [df[num][df[cat] == nivel].dropna() for nivel in df[cat].dropna().unique()]
            # Filter out groups with less than 2 samples
            valid_groups = [g for g in grupos if len(g) >= 2]

            if len(valid_groups) >= 2:  # Ensure at least two valid groups for the test
                try:
                    stat, p = f_oneway(*valid_groups)
                except:
                    stat, p = kruskal(*valid_groups)

                eliminar = 'Sí' if p < threshold else 'No'
                resultados.append({
                    'var_1': cat,
                    'var_2': num,
                    'tipo': 'categórica vs numérica',
                    'valor': round(p, 5),
                    'posible_eliminación': eliminar
                })
            else:
                resultados.append({
                    'var_1': cat,
                    'var_2': num,
                    'tipo': 'categórica vs numérica',
                    'valor': 'N/A (insufficient data)',
                    'posible_eliminación': 'No'
                })


    return pd.DataFrame(resultados)

st.set_page_config(layout="wide", page_title="App interactiva")



# --- Listas base ---
BASE_COLUMNAS_DESEADAS = [
    "PA_LugarNacimiento", "PA_DuracionRPM", "PA_AtendioParto", "PA_DuracionTraParto", "PA_TipoParto",
    "PA_PresentacionNino", "PA_MovimientoDisminuido", "PA_SufrimientoFetalAgudo", "PA_LiqAmnioticoMeconiado",
    "PA_RitmoCardiaco", "PA_Monitoreo", "PA_NumDosisCorticoides", "PA_ComplicacionsPartoPlacentaPrevia",
    "PA_ComplicacionsPartoAbrupcio", "PA_ComplicacionsPartoMultiples", "PA_ComplicacionsPartoPatologIaCordOn",
    "PA_ComplicacionsPartoPreeclampsia", "PA_ComplicacionsPartoEclampsia", "PA_ComplicacionsPartoAmnionitis",
    "PA_ComplicacionsPartoSindromedehellp", "PA_DiasHospiMadre", "PA_DiasUCIMadre", "PA_EstActualMadre",
    "ERN_AdaptNeonatal", "RCIUpesoytallanacer", "RCIUPC", "zscorepesotalla0cat", "zscorepeso0cat",
    "zscoretalla0cat", "zscorePC0cat", "ERN_LubchencoFenton", "ERN_A_10min", "HD_DiasAlojamiento",
    "AC_AdapSeno", "AC_AdmGoteo", "AC_MadreAmamanta", "AC_CansaNinoChupando", "AC_ApoyoLactancia",
    "ERN_sepsis", "tuvotransfusiones", "apgarcat1", "apgarcat5", "pesocat", "gestacat", "UCI",
    "INFECCIONOSOCOMIAL", "BPN", "PESO1500G", "primipara", "anoxia5mn", "menosde1001",
    "UCIsinsoporteventilatorio", "DIASTOT08", "REHOSP08", "CONSULT08", "algoLA40", "infanib12m"
]

BASE_COLUMN_CAT = [
    "PA_LugarNacimiento", "PA_AtendioParto", "PA_TipoParto", "PA_PresentacionNino", "PA_MovimientoDisminuido",
    "PA_SufrimientoFetalAgudo", "PA_LiqAmnioticoMeconiado", "PA_RitmoCardiaco", "PA_Monitoreo",
    "PA_ComplicacionsPartoPlacentaPrevia", "PA_ComplicacionsPartoAbrupcio", "PA_ComplicacionsPartoMultiples",
    "PA_ComplicacionsPartoPatologIaCordOn", "PA_ComplicacionsPartoPreeclampsia", "PA_ComplicacionsPartoEclampsia",
    "PA_ComplicacionsPartoAmnionitis", "PA_ComplicacionsPartoSindromedehellp", "PA_EstActualMadre",
    "ERN_AdaptNeonatal", "RCIUpesoytallanacer", "RCIUPC", "zscorepesotalla0cat", "zscorepeso0cat",
    "zscoretalla0cat", "zscorePC0cat", "ERN_LubchencoFenton", "AC_AdapSeno", "AC_AdmGoteo",
    "AC_MadreAmamanta", "AC_CansaNinoChupando", "AC_ApoyoLactancia", "ERN_sepsis", "tuvotransfusiones",
    "apgarcat1", "apgarcat5", "pesocat", "gestacat", "UCI", "INFECCIONOSOCOMIAL", "BPN", "PESO1500G",
    "primipara", "anoxia5mn", "menosde1001", "UCIsinsoporteventilatorio", "algoLA40", "infanib12m"
]

BASE_COLUMN_NUM = [
    "PA_DuracionRPM", "PA_DuracionTraParto", "PA_NumDosisCorticoides", "PA_DiasHospiMadre",
    "PA_DiasUCIMadre", "ERN_A_10min", "HD_DiasAlojamiento", "DIASTOT08", "REHOSP08", "CONSULT08"
]

def split_columns(selected_cols):
    # crea listas final a partir de la selección
    col_cat = [c for c in selected_cols if c in BASE_COLUMN_CAT]
    col_num = [c for c in selected_cols if c in BASE_COLUMN_NUM]
    return selected_cols, col_cat, col_num

# Selección de variables a partir de la lista base
st.sidebar.header("Selección de Variables de Trabajo y Variable Objetivo")
st.markdown("""
    <style>
    /* Cambia el fondo de los tags seleccionados en el multiselect */
    .stMultiSelect div[data-baseweb="tag"] {
        background-color: #dbe9f4;  /* azul claro */
        color: black;
        border: 1px solid #a3c2e0;
    }
    </style>
    """, unsafe_allow_html=True)

# Multiselect con todos los valores seleccionados por defecto
selected = st.sidebar.multiselect(
    "Selecciona las Variables de Trabajo",
    options=BASE_COLUMNAS_DESEADAS,
    default=BASE_COLUMNAS_DESEADAS
)


if not selected:
    st.sidebar.warning("Selecciona al menos una variable para continuar")
    st.stop()

# Reconstruir listas
columnas_deseadas, column_cat, column_num = split_columns(selected)

st.sidebar.markdown(f"**Variables seleccionadas:** {len(columnas_deseadas)}")
st.sidebar.markdown(f"**Categóricas:** {len(column_cat)}")
st.sidebar.markdown(f"**Numéricas:** {len(column_num)}")



df_datos = filtrar_columnas(data_df, columnas_deseadas)


TARGET_OPTIONS = ["infanib3m", "infanib6m", "infanib9m", "infanib12m"]

# Selección de target
target = st.sidebar.selectbox("Selecciona la Variable Objetivo", TARGET_OPTIONS, index=3 if "infanib12m" in TARGET_OPTIONS else 0)

# Botón para ejecutar: coloca este bloque donde defines la UI
if st.sidebar.button("Ejecutar Análisis"):

    # 0) Validaciones básicas
    if df_datos is None:
        st.error("No hay datos cargados.")
        st.stop()

    # Asegurar que las variables seleccionadas existen en el DataFrame
    columnas_existentes = [c for c in columnas_deseadas if c in df_datos.columns]
    if len(columnas_existentes) == 0:
        st.error("Ninguna de las variables seleccionadas existe en el dataset.")
        st.stop()

    df_ajustado = preprocesar_datos(df_datos, column_cat, column_num, target)
    df_ajustado.describe()
    frecuencia= frecuencia_target(df_ajustado, target)
    print(frecuencia)

    correlacion = evaluar_correlacion_mixta(df_ajustado, column_cat, column_num)
    st.markdown("Resultados de Correlación entre las Variables de Trabajo")
    correlacion

    var_eliminar = ['INFECCIONOSOCOMIAL','PA_TipoParto','PA_PresentacionNino','PA_ComplicacionsPartoPatologIaCordOn','PA_Monitoreo','PA_ComplicacionsPartoAbrupcio','algoLA40','PA_ComplicacionsPartoSindromedehellp',
                    'PA_ComplicacionsPartoSindromedehellp','PA_EstActualMadre','RCIUPC','zscorepesotalla0cat','menosde1001','PESO1500G','BPN','AC_MadreAmamanta','AC_CansaNinoChupando',
                    'anoxia5mn','algoLA40'
                    ]
    column_cat = [
        "PA_LugarNacimiento", "PA_AtendioParto", "PA_MovimientoDisminuido", "PA_SufrimientoFetalAgudo",
        "PA_LiqAmnioticoMeconiado", "PA_RitmoCardiaco", "PA_ComplicacionsPartoPlacentaPrevia",
        "PA_ComplicacionsPartoMultiples", "PA_ComplicacionsPartoPreeclampsia", "PA_ComplicacionsPartoEclampsia",
        "PA_ComplicacionsPartoAmnionitis", "ERN_AdaptNeonatal", "RCIUpesoytallanacer",
        "zscorepeso0cat", "zscoretalla0cat", "zscorePC0cat", "ERN_LubchencoFenton",
        "AC_AdapSeno", "AC_AdmGoteo", "AC_ApoyoLactancia", "ERN_sepsis", "tuvotransfusiones",
        "apgarcat1", "apgarcat5", "pesocat", "gestacat", "UCI", "primipara",
        "UCIsinsoporteventilatorio", "infanib12m"
    ]

    column_num = [
        "PA_DuracionRPM", "PA_DuracionTraParto", "PA_NumDosisCorticoides",
        "PA_DiasHospiMadre", "PA_DiasUCIMadre", "ERN_A_10min",
        "HD_DiasAlojamiento", "DIASTOT08", "REHOSP08", "CONSULT08"
    ]


    df_nuevo=eliminar_columnas(df_datos,var_eliminar)
    df_ajustado = preprocesar_datos(df_nuevo, column_cat, column_num, target)
    df_ajustado.describe()
    frecuencia= frecuencia_target(df_ajustado, target)
    print(frecuencia)

    X_train, X_test, y_train, y_test, scaler = separar_datos(df_ajustado, target, column_num)
    modelo, x_test=modelamiento_datos(X_train, X_test, y_train, y_test)
    #Explicar modelo
    class_index=1 #Condición de Neurodesarrollo No Normal
    nombre_graf="Neurodesarrollo No Normal"
    shap_values_41, X_t_41, fig =explicacion_modelo(modelo,x_test,class_index, nombre_graf)
    st.markdown("### Importancia de las Variables de Trabajo")
    importancia_caracteristicas_no_normal(shap_values_41, X_t_41)




    st.success("Proceso finalizado.")


