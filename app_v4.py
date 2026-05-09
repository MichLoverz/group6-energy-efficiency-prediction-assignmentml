import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import io

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# ============================================================
# PAGE CONFIG & THEME
# ============================================================
st.set_page_config(
    page_title="Energy Efficiency Prediction",
    page_icon="🏢",
    layout="wide"
)

# Custom CSS: white background, blue accents
st.markdown("""
<style>
    .stApp {
        background-color: #ffffff;
    }
    .stButton > button {
        background-color: #2563EB;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 0.5rem 1.5rem;
        font-weight: 500;
    }
    .stButton > button:hover {
        background-color: #1D4ED8;
        color: white;
    }
    .nav-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.2s;
        height: 100%;
    }
    .nav-card:hover {
        border-color: #2563EB;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.15);
    }
    .nav-card-icon {
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    .nav-card-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1E293B;
        margin-bottom: 0.3rem;
    }
    .nav-card-desc {
        font-size: 0.85rem;
        color: #64748B;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #2563EB;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748B;
    }
    h1, h2, h3 {
        color: #1E293B;
    }
    .sidebar .sidebar-content {
        background-color: #F8FAFC;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD DATASET
# ============================================================
@st.cache_data
def load_data():
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=242)
    X = dataset.data.features
    y = dataset.data.targets
    df = pd.concat([X, y], axis=1)
    df.columns = [
        'Relative Compactness', 'Surface Area', 'Wall Area', 'Roof Area',
        'Overall Height', 'Orientation', 'Glazing Area', 'Glazing Area Distribution',
        'Heating Load', 'Cooling Load'
    ]
    return df


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
st.sidebar.title("🏢 Energy Efficiency ML")
st.sidebar.markdown("---")

nav_pages = ["Home", "EDA", "Description Page", "Data Preprocessing",
     "Train Your Model", "Result / Prediction Demo", "Feature Importance", "About Us"]

default_index = 0
if 'nav_target' in st.session_state:
    target = st.session_state.pop('nav_target')
    if target in nav_pages:
        default_index = nav_pages.index(target)

page = st.sidebar.radio(
    "Navigation",
    nav_pages,
    index=default_index
)
st.sidebar.markdown("---")
st.sidebar.caption("UCI ML Repository - Energy Efficiency Dataset")
st.sidebar.caption("Machine Learning Regression Project")


# ============================================================
# PAGE: HOME
# ============================================================
if page == "Home":
    st.title("Energy Efficiency Prediction")
    st.subheader("Using Machine Learning Regression Models")

    st.markdown("---")

    # --- Four Navigation Cards with Buttons ---
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="nav-card">
            <div class="nav-card-icon">📊</div>
            <div class="nav-card-title">Explore Data</div>
            <div class="nav-card-desc">Interactive EDA with histograms, scatter plots, and correlation analysis</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Go to EDA →", key="nav_eda", use_container_width=True):
            st.session_state['nav_target'] = 'EDA'
            st.rerun()

    with col2:
        st.markdown("""
        <div class="nav-card">
            <div class="nav-card-icon">📝</div>
            <div class="nav-card-title">Understand Dataset</div>
            <div class="nav-card-desc">Dataset description, feature dictionary, and workflow diagram</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Go to Description →", key="nav_desc", use_container_width=True):
            st.session_state['nav_target'] = 'Description Page'
            st.rerun()

    with col3:
        st.markdown("""
        <div class="nav-card">
            <div class="nav-card-icon">🧠</div>
            <div class="nav-card-title">Train Your Model</div>
            <div class="nav-card-desc">Select models, tune hyperparameters, compare performance</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Go to Training →", key="nav_train", use_container_width=True):
            st.session_state['nav_target'] = 'Train Your Model'
            st.rerun()

    with col4:
        st.markdown("""
        <div class="nav-card">
            <div class="nav-card-icon">🎯</div>
            <div class="nav-card-title">Predict Energy Load</div>
            <div class="nav-card-desc">Input building parameters and get predicted heating/cooling load</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Go to Prediction →", key="nav_pred", use_container_width=True):
            st.session_state['nav_target'] = 'Result / Prediction Demo'
            st.rerun()

    st.markdown("---")

    # --- Problem Statement ---
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        ### 📋 Problem Statement

        Efisiensi energi bangunan merupakan topik penting dalam arsitektur dan teknik sipil.
        Kebutuhan energi (heating & cooling load) dipengaruhi oleh parameter desain bangunan
        seperti luas permukaan, ketinggian, area kaca, dan orientasi.

        ### 🎯 Tujuan

        Membangun model **Machine Learning Regression** yang mampu memprediksi kebutuhan
        energi (heating load dan cooling load) suatu bangunan berdasarkan parameter desainnya.

        ### 🔬 Pendekatan

        - Dataset **Energy Efficiency** dari UCI ML Repository
        - Simulasi 12 bentuk bangunan berbeda menggunakan Ecotect
        - Membandingkan model: Linear Regression, Random Forest, Decision Tree, Gradient Boosting, XGBoost
        - Evaluasi: MAE, RMSE, MSE, dan R²
        """)

    with col2:
        st.markdown("### 📊 Dataset Overview")
        df = load_data()
        st.metric("Total Samples", f"{df.shape[0]}")
        st.metric("Features", "8")
        st.metric("Targets", "2 (Heating & Cooling)")
        st.metric("Missing Values", "0")

    st.markdown("---")

    st.markdown("""
    ### 🗂️ Application Structure

    | Page | Description |
    |------|-------------|
    | **Home** | Overview dan problem statement |
    | **EDA** | Interactive Exploratory Data Analysis |
    | **Description Page** | Dataset overview dan feature dictionary |
    | **Data Preprocessing** | Scaling, outlier handling, train-test split |
    | **Train Your Model** | Model training lab dengan hyperparameter tuning |
    | **Result / Prediction Demo** | Input data dan prediksi energy load |
    | **Feature Importance** | Feature importance ranking dan visualisasi |
    """)


# ============================================================
# PAGE: EDA (Interactive)
# ============================================================
elif page == "EDA":
    st.title("📊 Exploratory Data Analysis")
    st.markdown("---")

    df = load_data()

    # --- 1. Descriptive Statistics ---
    st.subheader("1. Descriptive Statistics")
    st.dataframe(df.describe().round(2), use_container_width=True)

    st.markdown("---")

    # --- 2. Interactive Histogram Generator ---
    st.subheader("2. Histogram Generator")
    hist_options = ["Show All Features"] + df.columns.tolist()
    hist_feature = st.selectbox(
        "Select feature for histogram:",
        hist_options,
        index=9,  # Default: Heating Load
        key="hist_feature"
    )
    hist_bins = st.slider("Number of bins:", 10, 50, 25, key="hist_bins")

    if hist_feature == "Show All Features":
        n_cols = 2
        n_rows = (len(df.columns) + 1) // 2
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows))
        axes = axes.flatten()
        for i, col in enumerate(df.columns):
            sns.histplot(df[col], bins=hist_bins, kde=True, color='#2563EB', ax=axes[i])
            axes[i].set_title(f'{col}')
            axes[i].set_xlabel('')
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    else:
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.histplot(df[hist_feature], bins=hist_bins, kde=True, color='#2563EB', ax=ax)
        ax.set_xlabel(hist_feature)
        ax.set_ylabel('Frequency')
        ax.set_title(f'Distribution of {hist_feature}')
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # --- 3. Correlation Heatmap ---
    st.subheader("3. Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 7))
    corr = df.corr()
    sns.heatmap(corr, annot=True, cmap='Blues', fmt='.2f', ax=ax, square=True)
    ax.set_title('Feature Correlation Matrix')
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # --- 4. Interactive Boxplot Generator ---
    st.subheader("4. Boxplot Generator")
    box_options = ["Show All Features"] + df.columns.tolist()
    box_feature = st.selectbox(
        "Select feature for boxplot:",
        box_options,
        index=9,
        key="box_feature"
    )

    if box_feature == "Show All Features":
        n_cols = 3
        n_rows = (len(df.columns) + 2) // 3
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.5 * n_rows))
        axes = axes.flatten()
        for i, col in enumerate(df.columns):
            sns.boxplot(y=df[col], color='#93C5FD', ax=axes[i])
            axes[i].set_title(f'{col}')
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(y=df[box_feature], color='#93C5FD', ax=ax)
        ax.set_title(f'Boxplot of {box_feature}')
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # --- 5. Interactive Scatter Plot Generator ---
    st.subheader("5. Scatter Plot Generator")

    scatter_mode = st.radio("Scatter plot mode:", ["Single Pair", "Show All vs Heating Load"], horizontal=True, key="scatter_mode")

    if scatter_mode == "Single Pair":
        col1, col2 = st.columns(2)
        with col1:
            scatter_x = st.selectbox(
                "X-axis feature:",
                df.columns.tolist(),
                index=1,  # Surface Area
                key="scatter_x"
            )
        with col2:
            scatter_y = st.selectbox(
                "Y-axis feature:",
                df.columns.tolist(),
                index=8,  # Heating Load
                key="scatter_y"
            )

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.scatter(df[scatter_x], df[scatter_y], alpha=0.5, c='#2563EB', s=25)
        ax.set_xlabel(scatter_x)
        ax.set_ylabel(scatter_y)
        ax.set_title(f'{scatter_x} vs {scatter_y}')
        st.pyplot(fig)
        plt.close()
    else:
        features = [c for c in df.columns if c not in ['Heating Load', 'Cooling Load']]
        n_cols = 2
        n_rows = (len(features) + 1) // 2
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
        axes = axes.flatten()
        for i, feat in enumerate(features):
            axes[i].scatter(df[feat], df['Heating Load'], alpha=0.5, c='#2563EB', s=20)
            axes[i].set_xlabel(feat)
            axes[i].set_ylabel('Heating Load')
            axes[i].set_title(f'{feat} vs Heating Load')
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # --- 6. Energy Load Insights ---
    st.subheader("6. Energy Load Insights")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Avg Heating Load", f"{df['Heating Load'].mean():.2f} kWh/m²")
    with col2:
        st.metric("Avg Cooling Load", f"{df['Cooling Load'].mean():.2f} kWh/m²")
    with col3:
        st.metric("Heating/Cooling Correlation", f"{df['Heating Load'].corr(df['Cooling Load']):.3f}")

    st.markdown("**Top 5 Highest Heating Load:**")
    top5 = df.nlargest(5, 'Heating Load')[['Relative Compactness', 'Surface Area', 'Overall Height', 'Glazing Area', 'Heating Load']]
    st.dataframe(top5, use_container_width=True, hide_index=True)

    st.markdown("**Top 5 Lowest Heating Load:**")
    bottom5 = df.nsmallest(5, 'Heating Load')[['Relative Compactness', 'Surface Area', 'Overall Height', 'Glazing Area', 'Heating Load']]
    st.dataframe(bottom5, use_container_width=True, hide_index=True)


# ============================================================
# PAGE: DESCRIPTION PAGE
# ============================================================
elif page == "Description Page":
    st.title("📝 Dataset Description")
    st.markdown("---")

    df = load_data()

    st.subheader("Dataset Overview")
    st.markdown("""
    - **Source:** UCI Machine Learning Repository
    - **Name:** Energy Efficiency Data Set
    - **URL:** https://archive.ics.uci.edu/dataset/242/energy+efficiency
    - **Creators:** Athanasios Tsanas & Angeliki Xifara
    - **Published:** Energy and Buildings, vol. 49, 2012
    - **License:** CC BY 4.0
    """)

    st.markdown("---")

    # --- Feature Dictionary (Accordion style) ---
    st.subheader("Feature Dictionary")

    with st.expander("📐 Relative Compactness (X1)"):
        st.markdown("""
        - **Type:** Continuous
        - **Range:** 0.62 – 0.98
        - **Description:** Rasio volume terhadap luas permukaan bangunan. Semakin tinggi, bangunan semakin "compact" (padat).
        """)

    with st.expander("📏 Surface Area (X2)"):
        st.markdown("""
        - **Type:** Continuous
        - **Unit:** m²
        - **Range:** 514.5 – 808.5
        - **Description:** Total luas permukaan luar bangunan.
        """)

    with st.expander("🧱 Wall Area (X3)"):
        st.markdown("""
        - **Type:** Continuous
        - **Unit:** m²
        - **Range:** 245.0 – 416.5
        - **Description:** Total luas dinding bangunan.
        """)

    with st.expander("🏠 Roof Area (X4)"):
        st.markdown("""
        - **Type:** Continuous
        - **Unit:** m²
        - **Range:** 110.25 – 220.5
        - **Description:** Total luas atap bangunan.
        """)

    with st.expander("📏 Overall Height (X5)"):
        st.markdown("""
        - **Type:** Continuous
        - **Unit:** meters
        - **Range:** 3.5 – 7.0
        - **Description:** Tinggi keseluruhan bangunan. 3.5m = 1 lantai, 7.0m = 2 lantai.
        """)

    with st.expander("🧭 Orientation (X6)"):
        st.markdown("""
        - **Type:** Integer
        - **Values:** 2, 3, 4, 5
        - **Description:** Orientasi bangunan (2=North, 3=East, 4=South, 5=West).
        """)

    with st.expander("🪟 Glazing Area (X7)"):
        st.markdown("""
        - **Type:** Continuous
        - **Range:** 0, 0.10, 0.25, 0.40
        - **Description:** Rasio area kaca terhadap luas lantai. 0 = tanpa kaca, 0.40 = 40% kaca.
        """)

    with st.expander("🪟 Glazing Area Distribution (X8)"):
        st.markdown("""
        - **Type:** Integer
        - **Values:** 0, 1, 2, 3, 4, 5
        - **Description:** Distribusi area kaca. 0=tanpa kaca, 1=uniform, 2=north, 3=east, 4=south, 5=west.
        """)

    with st.expander("🔥 Heating Load (Y1) — TARGET"):
        st.markdown("""
        - **Type:** Continuous
        - **Unit:** kWh/m²
        - **Range:** 6.01 – 43.10
        - **Description:** Kebutuhan energi pemanasan bangunan per tahun.
        """)

    with st.expander("❄️ Cooling Load (Y2) — TARGET"):
        st.markdown("""
        - **Type:** Continuous
        - **Unit:** kWh/m²
        - **Range:** 10.90 – 48.03
        - **Description:** Kebutuhan energi pendinginan bangunan per tahun.
        """)

    st.markdown("---")

    st.subheader("Raw Data Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.markdown("---")

    st.subheader("Data Shape & Info")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rows", df.shape[0])
    with col2:
        st.metric("Columns", df.shape[1])
    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())

    st.markdown("---")

    st.subheader("Regression Workflow")
    st.markdown("""
    ```
    Raw Data → EDA → Preprocessing (Scaling + Outlier Handling) → Train/Test Split → Model Training → Evaluation → Prediction
    ```

    **Models:**
    1. Linear Regression
    2. Random Forest Regressor
    3. Decision Tree Regressor
    4. Gradient Boosting Regressor
    5. XGBoost Regressor

    **Evaluation Metrics:**
    - MAE (Mean Absolute Error)
    - MSE (Mean Squared Error)
    - RMSE (Root Mean Squared Error)
    - R² Score (Coefficient of Determination)
    """)


# ============================================================
# PAGE: DATA PREPROCESSING
# ============================================================
elif page == "Data Preprocessing":
    st.title("⚙️ Data Preprocessing")
    st.markdown("---")

    df = load_data()

    # --- Step 1: Raw Data ---
    st.subheader("1. Raw Data Viewer")
    st.dataframe(df.head(10), use_container_width=True)
    st.info(f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")

    st.markdown("---")

    # --- Step 2: Missing Values ---
    st.subheader("2. Missing Values Check")
    missing = df.isnull().sum()
    missing_df = pd.DataFrame({'Feature': missing.index, 'Missing Count': missing.values})
    st.dataframe(missing_df, use_container_width=True, hide_index=True)
    st.success("✅ No missing values found in the dataset!")

    st.markdown("---")

    # --- Step 3: Preprocessing Configurator ---
    st.subheader("3. Preprocessing Configurator")

    col1, col2 = st.columns(2)

    with col1:
        test_size = st.slider("Train/Test Split Ratio (test %):", 10, 40, 20, 5)
        scaler_choice = st.selectbox("Scaling Method:", ["StandardScaler", "MinMaxScaler"])

    with col2:
        outlier_method = st.selectbox("Outlier Handling:", ["None", "IQR Removal"])
        random_state = st.number_input("Random State:", value=42, min_value=0, max_value=999)
        target_choice = st.selectbox("Target Variable:", ["Heating Load", "Cooling Load"])

    st.markdown("---")

    # --- Step 4: Apply Preprocessing ---
    st.subheader("4. Apply Preprocessing")

    if st.button("▶️ Run Preprocessing", use_container_width=True):
        X = df.drop(['Heating Load', 'Cooling Load'], axis=1)
        y = df[target_choice]

        # Outlier handling
        if outlier_method == "IQR Removal":
            Q1 = y.quantile(0.25)
            Q3 = y.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            mask = (y >= lower) & (y <= upper)
            X = X[mask]
            y = y[mask]
            st.info(f"IQR Outlier Removal: {df.shape[0] - mask.sum()} samples removed. Remaining: {mask.sum()} samples.")
        else:
            st.info("No outlier handling applied.")

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size/100, random_state=random_state
        )

        # Scaling
        if scaler_choice == "StandardScaler":
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Store in session state
        st.session_state['X_train_scaled'] = X_train_scaled
        st.session_state['X_test_scaled'] = X_test_scaled
        st.session_state['y_train'] = y_train
        st.session_state['y_test'] = y_test
        st.session_state['scaler'] = scaler
        st.session_state['scaler_name'] = scaler_choice
        st.session_state['feature_names'] = X.columns.tolist()
        st.session_state['target_name'] = target_choice
        st.session_state['preprocessing_done'] = True

        st.success(f"✅ Preprocessing completed! Target: {target_choice}")

        # Display results
        st.markdown("---")
        st.subheader("5. Preprocessing Results")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Training Samples", X_train.shape[0])
        with col2:
            st.metric("Testing Samples", X_test.shape[0])
        with col3:
            st.metric("Scaler", scaler_choice)

        # Before vs After
        st.markdown("**Before Scaling (Training Data - first 5 rows):**")
        st.dataframe(X_train.head(), use_container_width=True)

        st.markdown(f"**After Scaling with {scaler_choice} (first 5 rows):**")
        scaled_df = pd.DataFrame(X_train_scaled[:5], columns=X.columns)
        st.dataframe(scaled_df, use_container_width=True)

        # Summary table
        st.markdown("---")
        st.subheader("6. Preprocessing Summary")
        st.markdown(f"""
        | Step | Action | Result |
        |------|--------|--------|
        | 1 | Load raw data | {df.shape[0]} samples, {df.shape[1]} columns |
        | 2 | Missing values | 0 missing |
        | 3 | Outlier handling | {outlier_method} |
        | 4 | Target selected | {target_choice} |
        | 5 | Train/Test split ({100-test_size}/{test_size}) | Train: {X_train.shape[0]}, Test: {X_test.shape[0]} |
        | 6 | Feature scaling | {scaler_choice} |
        """)


# ============================================================
# PAGE: TRAIN YOUR MODEL
# ============================================================
elif page == "Train Your Model":
    st.title("🧠 Train Your Model")
    st.markdown("---")

    df = load_data()

    # Check if preprocessing was done
    if 'preprocessing_done' not in st.session_state:
        st.warning("⚠️ Preprocessing not yet applied. Using default settings (StandardScaler, 80/20, Heating Load target).")
        X = df.drop(['Heating Load', 'Cooling Load'], axis=1)
        y = df['Heating Load']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        feature_names = X.columns.tolist()
        target_name = "Heating Load"
    else:
        X_train_scaled = st.session_state['X_train_scaled']
        X_test_scaled = st.session_state['X_test_scaled']
        y_train = st.session_state['y_train']
        y_test = st.session_state['y_test']
        scaler = st.session_state['scaler']
        feature_names = st.session_state['feature_names']
        target_name = st.session_state['target_name']
        st.success(f"✅ Using preprocessed data ({st.session_state['scaler_name']}) | Target: {target_name}")

    # --- Model Selection ---
    st.subheader("Select Regression Model")

    model_options = [
        "Linear Regression",
        "Random Forest Regressor",
        "Decision Tree Regressor",
        "Gradient Boosting Regressor"
    ]
    if XGBOOST_AVAILABLE:
        model_options.append("XGBoost Regressor")

    model_choice = st.selectbox("Choose a model:", model_options)

    st.markdown("---")

    # --- Hyperparameter Tuning ---
    st.subheader("Hyperparameter Tuning")

    if model_choice == "Linear Regression":
        st.info("Linear Regression has no hyperparameters to tune.")
        model = LinearRegression()

    elif model_choice == "Random Forest Regressor":
        col1, col2, col3 = st.columns(3)
        with col1:
            n_estimators = st.slider("n_estimators:", 10, 300, 100, 10)
        with col2:
            max_depth = st.slider("max_depth:", 1, 30, 10, 1)
        with col3:
            min_samples_split = st.slider("min_samples_split:", 2, 20, 2, 1)
        model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_split=min_samples_split, random_state=42
        )

    elif model_choice == "Decision Tree Regressor":
        col1, col2 = st.columns(2)
        with col1:
            max_depth_dt = st.slider("max_depth:", 1, 30, 5, 1)
        with col2:
            min_samples_split_dt = st.slider("min_samples_split:", 2, 20, 2, 1)
        model = DecisionTreeRegressor(
            max_depth=max_depth_dt, min_samples_split=min_samples_split_dt, random_state=42
        )

    elif model_choice == "Gradient Boosting Regressor":
        col1, col2, col3 = st.columns(3)
        with col1:
            n_estimators_gb = st.slider("n_estimators:", 50, 300, 100, 10)
        with col2:
            learning_rate_gb = st.slider("learning_rate:", 0.01, 0.5, 0.1, 0.01)
        with col3:
            max_depth_gb = st.slider("max_depth:", 1, 15, 3, 1)
        model = GradientBoostingRegressor(
            n_estimators=n_estimators_gb, learning_rate=learning_rate_gb,
            max_depth=max_depth_gb, random_state=42
        )

    elif model_choice == "XGBoost Regressor" and XGBOOST_AVAILABLE:
        col1, col2, col3 = st.columns(3)
        with col1:
            n_estimators_xgb = st.slider("n_estimators:", 50, 300, 100, 10)
        with col2:
            learning_rate_xgb = st.slider("learning_rate:", 0.01, 0.5, 0.1, 0.01)
        with col3:
            max_depth_xgb = st.slider("max_depth:", 1, 15, 3, 1)
        model = XGBRegressor(
            n_estimators=n_estimators_xgb, learning_rate=learning_rate_xgb,
            max_depth=max_depth_xgb, random_state=42, verbosity=0
        )

    st.markdown("---")

    # --- Custom Model Name ---
    st.subheader("Model Name")
    model_name_input = st.text_input("Give your model a custom name (optional):", value=model_choice)

    st.markdown("---")

    # --- Train Button ---
    if st.button("🚀 Train Model", use_container_width=True):
        with st.spinner("Training model..."):
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)

            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)

        st.success(f"✅ Model '{model_name_input}' trained successfully!")

        st.markdown("---")
        st.subheader("📈 Evaluation Metrics")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("MAE", f"{mae:.4f}")
        with col2:
            st.metric("MSE", f"{mse:.4f}")
        with col3:
            st.metric("RMSE", f"{rmse:.4f}")
        with col4:
            st.metric("R² Score", f"{r2:.4f}")

        st.markdown("---")

        # Actual vs Predicted
        st.subheader("Predicted vs Actual Plot")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(y_test, y_pred, alpha=0.6, c='#2563EB', s=30)
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        ax.set_xlabel(f'Actual {target_name}')
        ax.set_ylabel(f'Predicted {target_name}')
        ax.set_title(f'{model_name_input} - Actual vs Predicted')
        st.pyplot(fig)
        plt.close()

        # Residual Plot
        st.subheader("Residual Plot")
        residuals = y_test - y_pred
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.scatter(y_pred, residuals, alpha=0.6, c='#2563EB', s=20)
        ax.axhline(y=0, color='red', linestyle='--')
        ax.set_xlabel(f'Predicted {target_name}')
        ax.set_ylabel('Residuals')
        ax.set_title('Residual Plot')
        st.pyplot(fig)
        plt.close()

        # Feature Importance (if available)
        if hasattr(model, 'feature_importances_'):
            st.subheader("Feature Importance")
            importance = model.feature_importances_
            feat_imp = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importance
            }).sort_values('Importance', ascending=True)

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.barh(feat_imp['Feature'], feat_imp['Importance'], color='#2563EB')
            ax.set_xlabel('Importance')
            ax.set_title(f'Feature Importance - {model_name_input}')
            st.pyplot(fig)
            plt.close()

        # Save to session state
        st.session_state['trained_model'] = model
        st.session_state['model_name'] = model_name_input
        st.session_state['scaler'] = scaler
        st.session_state['metrics'] = {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R²': r2}
        st.session_state['feature_names'] = feature_names
        st.session_state['target_name'] = target_name

    st.markdown("---")

    # --- Model Comparison Leaderboard ---
    st.subheader("📊 Model Comparison Leaderboard")

    if st.button("🔄 Compare All Models", use_container_width=True):
        with st.spinner("Training all models for comparison..."):
            all_models = {
                'Linear Regression': LinearRegression(),
                'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
                'Decision Tree': DecisionTreeRegressor(max_depth=5, random_state=42),
                'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
            }
            if XGBOOST_AVAILABLE:
                all_models['XGBoost'] = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42, verbosity=0)

            results = []
            for name, m in all_models.items():
                m.fit(X_train_scaled, y_train)
                pred = m.predict(X_test_scaled)
                results.append({
                    'Model': name,
                    'MAE': round(mean_absolute_error(y_test, pred), 4),
                    'MSE': round(mean_squared_error(y_test, pred), 4),
                    'RMSE': round(np.sqrt(mean_squared_error(y_test, pred)), 4),
                    'R²': round(r2_score(y_test, pred), 4)
                })

            results_df = pd.DataFrame(results).sort_values('R²', ascending=False).reset_index(drop=True)

        st.success("✅ All models compared!")
        st.dataframe(results_df, use_container_width=True, hide_index=True)

        # Bar chart
        fig, ax = plt.subplots(figsize=(10, 4))
        colors = ['#2563EB' if i == 0 else '#93C5FD' for i in range(len(results_df))]
        ax.bar(range(len(results_df)), results_df['R²'], color=colors)
        ax.set_xticks(range(len(results_df)))
        ax.set_xticklabels(results_df['Model'])
        ax.set_ylabel('R² Score')
        ax.set_title('Model Comparison - R² Score (Best model highlighted)')
        ax.set_ylim(0, 1.15)
        for i, v in enumerate(results_df['R²']):
            ax.text(i, v + 0.02, str(v), ha='center', fontweight='bold', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # --- Model Export ---
    st.subheader("💾 Model Export")

    if 'trained_model' in st.session_state:
        model_bytes = pickle.dumps(st.session_state['trained_model'])
        st.download_button(
            label="⬇️ Download Trained Model (.pkl)",
            data=model_bytes,
            file_name=f"{st.session_state.get('model_name', 'model')}.pkl",
            mime="application/octet-stream",
            use_container_width=True
        )
        st.caption(f"Model: {st.session_state.get('model_name', 'Unknown')}")
    else:
        st.info("Train a model first to enable download.")


# ============================================================
# PAGE: RESULT / PREDICTION DEMO
# ============================================================
elif page == "Result / Prediction Demo":
    st.title("🎯 Prediction Demo")
    st.markdown("---")

    df = load_data()

    # Check if model is trained
    if 'trained_model' not in st.session_state:
        st.warning("⚠️ No model trained yet. Please go to 'Train Your Model' page first.")
        st.info("Or click below to train a default model for quick prediction.")

        if st.button("Train Default Model (Random Forest → Heating Load)", use_container_width=True):
            X = df.drop(['Heating Load', 'Cooling Load'], axis=1)
            y = df['Heating Load']
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
            model.fit(X_train_scaled, y_train)
            st.session_state['trained_model'] = model
            st.session_state['scaler'] = scaler
            st.session_state['model_name'] = "Random Forest Regressor (Default)"
            st.session_state['feature_names'] = X.columns.tolist()
            st.session_state['target_name'] = "Heating Load"
            y_pred = model.predict(scaler.transform(X_test))
            st.session_state['metrics'] = {
                'MAE': mean_absolute_error(y_test, y_pred),
                'MSE': mean_squared_error(y_test, y_pred),
                'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
                'R²': r2_score(y_test, y_pred)
            }
            st.success("✅ Default model trained!")
            st.rerun()

    else:
        target_name = st.session_state.get('target_name', 'Heating Load')
        st.success(f"✅ Active Model: **{st.session_state['model_name']}** | Target: **{target_name}**")

        if 'metrics' in st.session_state:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("MAE", f"{st.session_state['metrics']['MAE']:.4f}")
            with col2:
                st.metric("MSE", f"{st.session_state['metrics']['MSE']:.4f}")
            with col3:
                st.metric("RMSE", f"{st.session_state['metrics']['RMSE']:.4f}")
            with col4:
                st.metric("R²", f"{st.session_state['metrics']['R²']:.4f}")

        st.markdown("---")
        st.subheader("Input Building Parameters")

        # Parameter explanation
        with st.expander("ℹ️ Parameter Guide - Click here for explanation"):
            st.markdown("""
            | Parameter | Explanation |
            |-----------|-------------|
            | **Relative Compactness** | Rasio volume/luas permukaan. 0.62=bangunan memanjang, 0.98=bangunan kotak compact. |
            | **Surface Area** | Total luas permukaan luar bangunan (m²). |
            | **Wall Area** | Total luas dinding (m²). |
            | **Roof Area** | Total luas atap (m²). Bangunan 1 lantai biasanya punya roof area lebih besar. |
            | **Overall Height** | Tinggi bangunan. 3.5m = 1 lantai, 7.0m = 2 lantai. |
            | **Orientation** | Arah hadap bangunan. 2=Utara, 3=Timur, 4=Selatan, 5=Barat. |
            | **Glazing Area** | Rasio kaca terhadap luas lantai. 0=tanpa jendela, 0.40=banyak kaca. |
            | **Glazing Area Distribution** | Distribusi kaca. 0=tanpa, 1=merata, 2=utara, 3=timur, 4=selatan, 5=barat. |
            """)

        col1, col2, col3 = st.columns(3)

        with col1:
            relative_compactness = st.number_input(
                "Relative Compactness",
                min_value=0.5, max_value=1.0, value=0.82, step=0.01,
                help="0.62-0.98. Semakin tinggi = bangunan semakin compact"
            )
            surface_area = st.number_input(
                "Surface Area (m²)",
                min_value=400.0, max_value=900.0, value=612.5, step=10.0,
                help="Total luas permukaan luar"
            )
            wall_area = st.number_input(
                "Wall Area (m²)",
                min_value=200.0, max_value=450.0, value=318.5, step=5.0,
                help="Total luas dinding"
            )

        with col2:
            roof_area = st.number_input(
                "Roof Area (m²)",
                min_value=100.0, max_value=250.0, value=147.0, step=5.0,
                help="Total luas atap"
            )
            overall_height = st.number_input(
                "Overall Height (m)",
                min_value=3.0, max_value=8.0, value=5.25, step=0.5,
                help="3.5m = 1 lantai, 7.0m = 2 lantai"
            )
            orientation = st.selectbox(
                "Orientation",
                options=[2, 3, 4, 5],
                format_func=lambda x: {2: "2 - North", 3: "3 - East", 4: "4 - South", 5: "5 - West"}[x],
                help="Arah hadap bangunan"
            )

        with col3:
            glazing_area = st.selectbox(
                "Glazing Area",
                options=[0.0, 0.10, 0.25, 0.40],
                index=2,
                format_func=lambda x: f"{x:.2f} ({int(x*100)}% kaca)",
                help="Rasio area kaca"
            )
            glazing_dist = st.selectbox(
                "Glazing Area Distribution",
                options=[0, 1, 2, 3, 4, 5],
                index=1,
                format_func=lambda x: {0: "0 - No glazing", 1: "1 - Uniform", 2: "2 - North", 3: "3 - East", 4: "4 - South", 5: "5 - West"}[x],
                help="Distribusi area kaca"
            )

        st.markdown("---")

        if st.button("🔮 Predict Energy Load", use_container_width=True):
            input_data = np.array([[
                relative_compactness, surface_area, wall_area, roof_area,
                overall_height, orientation, glazing_area, glazing_dist
            ]])

            input_scaled = st.session_state['scaler'].transform(input_data)
            prediction = st.session_state['trained_model'].predict(input_scaled)[0]

            st.session_state['last_prediction'] = prediction
            st.session_state['last_input'] = [relative_compactness, surface_area, wall_area, roof_area,
                                              overall_height, orientation, glazing_area, glazing_dist]
            st.session_state['last_input_scaled'] = input_scaled

        # Show results if prediction exists
        if 'last_prediction' in st.session_state:
            prediction = st.session_state['last_prediction']
            last_input = st.session_state['last_input']
            input_scaled = st.session_state['last_input_scaled']

            st.markdown("---")
            st.subheader("📊 Prediction Result")

            col1, col2 = st.columns([1, 1])

            with col1:
                icon = "🔥" if target_name == "Heating Load" else "❄️"
                st.markdown(f"""
                <div style="background-color: #EFF6FF; border: 2px solid #2563EB; border-radius: 12px; padding: 2rem; text-align: center;">
                    <p style="font-size: 1rem; color: #64748B; margin-bottom: 0.5rem;">Predicted {target_name}</p>
                    <p style="font-size: 2.5rem; font-weight: 700; color: #2563EB; margin: 0;">{icon} {prediction:.2f}</p>
                    <p style="font-size: 0.85rem; color: #94A3B8;">kWh/m² per year</p>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown("**Input Summary:**")
                input_summary = pd.DataFrame({
                    'Feature': ['Relative Compactness', 'Surface Area', 'Wall Area', 'Roof Area',
                               'Overall Height', 'Orientation', 'Glazing Area', 'Glazing Distribution'],
                    'Value': last_input
                })
                st.dataframe(input_summary, use_container_width=True, hide_index=True)

            # Energy interpretation
            with st.expander("ℹ️ Interpretasi Hasil"):
                st.markdown(f"""
                **Apa arti {prediction:.2f} kWh/m²?**

                Ini adalah perkiraan kebutuhan energi **{target_name.lower()}** bangunan per meter persegi per tahun.

                | Kategori | Range (kWh/m²) |
                |----------|----------------|
                | Sangat Efisien | < 15 |
                | Efisien | 15 – 25 |
                | Sedang | 25 – 35 |
                | Boros | > 35 |

                **Hasil prediksi kamu: {prediction:.2f} kWh/m²** → {"Sangat Efisien ✅" if prediction < 15 else "Efisien ✅" if prediction < 25 else "Sedang ⚠️" if prediction < 35 else "Boros ❌"}
                """)

            st.markdown("---")

            # Prediction Details (expandable)
            with st.expander("🔧 Prediction Details"):
                st.markdown(f"**Model Used:** {st.session_state['model_name']}")
                st.markdown(f"**Target:** {target_name}")
                st.markdown("**Transformed Features (After Scaling):**")
                scaled_df = pd.DataFrame(
                    input_scaled,
                    columns=['Rel. Compactness', 'Surface Area', 'Wall Area', 'Roof Area',
                            'Height', 'Orientation', 'Glazing Area', 'Glazing Dist.']
                )
                st.dataframe(scaled_df, use_container_width=True, hide_index=True)

                if 'metrics' in st.session_state:
                    st.markdown(f"""
                    **Model Performance:**
                    - MAE: {st.session_state['metrics']['MAE']:.4f}
                    - R² Score: {st.session_state['metrics']['R²']:.4f}
                    """)


# ============================================================
# PAGE: FEATURE IMPORTANCE
# ============================================================
elif page == "Feature Importance":
    st.title("📊 Feature Importance")
    st.markdown("---")

    df = load_data()

    target_fi = st.selectbox("Target variable for analysis:", ["Heating Load", "Cooling Load"])

    X = df.drop(['Heating Load', 'Cooling Load'], axis=1)
    y = df[target_fi]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    feature_names = X.columns.tolist()

    st.subheader(f"Feature Importance — Target: {target_fi}")
    st.markdown("Comparing which features matter most for different regression models.")

    # Train multiple models and get importances
    models_with_importance = {
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
        'Decision Tree': DecisionTreeRegressor(max_depth=5, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        models_with_importance['XGBoost'] = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42, verbosity=0)

    importance_data = {}
    for name, m in models_with_importance.items():
        m.fit(X_train_scaled, y_train)
        importance_data[name] = m.feature_importances_

    # Individual model plots
    model_select = st.selectbox("Select model to view:", list(importance_data.keys()))

    imp = importance_data[model_select]
    feat_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': imp
    }).sort_values('Importance', ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(feat_imp['Feature'], feat_imp['Importance'], color='#2563EB')
    ax.set_xlabel('Importance Score')
    ax.set_title(f'Feature Importance - {model_select} (Target: {target_fi})')
    max_val = feat_imp['Importance'].max()
    ax.set_xlim(0, max_val * 1.25)
    for bar, val in zip(bars, feat_imp['Importance']):
        ax.text(bar.get_width() + max_val * 0.02, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # Comparison table
    st.subheader("Feature Importance Comparison Table")
    comparison_df = pd.DataFrame(importance_data, index=feature_names)
    comparison_df = comparison_df.round(4)
    st.dataframe(comparison_df, use_container_width=True)

    st.markdown("---")

    # Top features summary
    st.subheader("Key Insights")

    selected_imp = pd.Series(importance_data[model_select], index=feature_names).sort_values(ascending=False)
    st.markdown(f"""
    Based on **{model_select}** model (Target: {target_fi}):
    - 🥇 **Most Important:** {selected_imp.index[0]} ({selected_imp.values[0]:.4f})
    - 🥈 **Second:** {selected_imp.index[1]} ({selected_imp.values[1]:.4f})
    - 🥉 **Third:** {selected_imp.index[2]} ({selected_imp.values[2]:.4f})

    Building compactness, height, and glazing properties tend to have
    the strongest impact on energy load prediction.
    """)


# ============================================================
# PAGE: ABOUT US
# ============================================================
elif page == "About Us":
    st.title("👥 About Us")
    st.markdown("---")

    # Team Banner
    st.markdown("""
    <div style="background: linear-gradient(135deg, #1E3A5F 0%, #2563EB 100%); border-radius: 12px; padding: 2rem; text-align: center; color: white; margin-bottom: 2rem;">
        <h2 style="color: white; margin-bottom: 0.3rem;">Group 6</h2>
        <p style="font-size: 1.1rem; color: rgba(255,255,255,0.85);">Machine Learning Assignment — Binus University</p>
        <p style="font-size: 0.9rem; color: rgba(255,255,255,0.7);">Binusian 2028</p>
    </div>
    """, unsafe_allow_html=True)

    # Team Members
    st.subheader("🎓 Team Members")

    members = [
        {"nim": "2802451541", "name": "Michael Peterson", "icon": "👨‍💻"},
        {"nim": "2802451655", "name": "Jos Hwen Sim", "icon": "👨‍💻"},
        {"nim": "2802461832", "name": "Jonathan Kuniardi", "icon": "👨‍💻"},
        {"nim": "2802450721", "name": "Nicholas Lee", "icon": "👨‍💻"},
        {"nim": "2802463440", "name": "Kenji Lawrence", "icon": "👨‍💻"},
    ]

    col1, col2, col3 = st.columns(3)
    cols = [col1, col2, col3]
    for i, m in enumerate(members):
        with cols[i % 3]:
            st.markdown(f"""
            <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 1.2rem; text-align: center; margin-bottom: 1rem;">
                <div style="font-size: 2rem;">{m['icon']}</div>
                <div style="font-size: 1rem; font-weight: 600; color: #1E293B; margin-top: 0.3rem;">{m['name']}</div>
                <div style="font-size: 0.85rem; color: #2563EB; font-weight: 500;">{m['nim']}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # University Info
    st.subheader("🏛️ University")
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("""
        <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 1.5rem; text-align: center;">
            <div style="font-size: 2.5rem;">🎓</div>
            <div style="font-size: 1.1rem; font-weight: 700; color: #1E293B; margin-top: 0.5rem;">Binus University</div>
            <div style="font-size: 0.85rem; color: #64748B;">Binusian 2028</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        | Detail | Info |
        |--------|------|
        | **University** | Binus University |
        | **Program** | Computer Science |
        | **Batch** | Binusian 2028 |
        | **Course** | Machine Learning |
        | **Assignment** | Group Project — Regression |
        | **Semester** | Even Semester 2025/2026 |
        """)

    st.markdown("---")

    # Project Info
    st.subheader("📋 Project Information")
    st.markdown("""
    | Item | Detail |
    |------|--------|
    | **Project Title** | Energy Efficiency Prediction of Buildings using Machine Learning |
    | **Type** | Regression (Supervised Learning) |
    | **Dataset** | UCI ML Repository — Energy Efficiency (ID: 242) |
    | **Models Used** | Linear Regression, Random Forest, Decision Tree, Gradient Boosting, XGBoost |
    | **Evaluation Metrics** | MAE, MSE, RMSE, R² Score |
    | **Framework** | Streamlit (Python) |
    | **Visualization** | Matplotlib, Seaborn |
    """)

    st.markdown("---")

    # Tech Stack
    st.subheader("🛠️ Tech Stack")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 1rem; text-align: center;">
            <div style="font-size: 0.85rem; font-weight: 600; color: #1E293B;">🐍 Python</div>
            <div style="font-size: 0.75rem; color: #64748B;">Core Language</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 1rem; text-align: center;">
            <div style="font-size: 0.85rem; font-weight: 600; color: #1E293B;">📊 Streamlit</div>
            <div style="font-size: 0.75rem; color: #64748B;">Web Framework</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 1rem; text-align: center;">
            <div style="font-size: 0.85rem; font-weight: 600; color: #1E293B;">🧠 Scikit-learn</div>
            <div style="font-size: 0.75rem; color: #64748B;">ML Library</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 1rem; text-align: center;">
            <div style="font-size: 0.85rem; font-weight: 600; color: #1E293B;">🚀 XGBoost</div>
            <div style="font-size: 0.75rem; color: #64748B;">Boosting Library</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Footer
    st.markdown("""
    <div style="text-align: center; color: #94A3B8; font-size: 0.85rem; padding: 1rem;">
        © 2026 Group 6 — Binus University | Machine Learning Assignment<br>
        Built with ❤️ using Python & Streamlit
    </div>
    """, unsafe_allow_html=True)
