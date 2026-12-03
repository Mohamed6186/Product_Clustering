import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Product Clustering",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main { background-color: #0e1117; }
.block-container { padding-top: 2rem; padding-bottom: 2rem; }
.hero {
    padding: 35px; border-radius: 15px;
    background: linear-gradient(135deg, #16213e, #0f3460);
    text-align: center; margin-bottom: 25px;
}
.hero h1 { color: white; font-size: 42px; }
.hero p { color: #d0d8e8; font-size: 18px; }
.info-card {
    background-color: #1c2333; padding: 22px; border-radius: 12px;
    border: 1px solid #303b50; min-height: 150px;
}
.result-card {
    background-color: #16213e; padding: 25px; border-radius: 15px;
    text-align: center; border: 1px solid #304b75;
}
.result-card h1 { color: #53b8ff; font-size: 48px; }
.result-card p { color: #d0d8e8; font-size: 18px; }
div[data-testid="stMetric"] {
    background-color: #1c2333; padding: 15px; border-radius: 10px;
}
.footer {
    text-align: center; color: #8b949e;
    padding: 20px; margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# Load the trained model, scaler, and feature order.
MODEL_PATH = Path(__file__).parent / "model" / "product_cluster_model.pkl"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(
            "Model file not found. Put product_cluster_model.pkl "
            "inside the 'model' folder."
        )
        st.stop()
    return joblib.load(MODEL_PATH)

model_data = load_model()
kmeans = model_data["model"]
scaler = model_data["scaler"]
features = model_data["features"]

# Descriptive interpretations based on the cluster averages.
cluster_info = {
    0: {
        "name": "High Performance Products",
        "description": "Products with high sales volume, revenue, and purchase frequency.",
        "emoji": "🚀"
    },
    1: {
        "name": "Regular Products",
        "description": "Products with moderate or relatively low sales activity.",
        "emoji": "📦"
    },
    2: {
        "name": "Low Activity Products",
        "description": "Products with very low quantity, revenue, and purchase frequency.",
        "emoji": "📉"
    },
    3: {
        "name": "Premium Products",
        "description": "Products with higher average prices and meaningful revenue despite lower sales volume.",
        "emoji": "💎"
    }
}

# Average feature values from the training clusters.
# These are test examples, not guaranteed cluster labels.
example_products = {
    "Example near Cluster 0": [6255, 2.89, 11207, 546],
    "Example near Cluster 1": [1013, 1.91, 858, 85],
    "Example near Cluster 2": [30, 4.15, 63, 9],
    "Example near Cluster 3": [286, 37.99, 3080, 81]
}

def predict_product_cluster(total_quantity, average_price,
                            total_revenue, purchase_frequency):
    input_data = pd.DataFrame(
        [[total_quantity, average_price, total_revenue, purchase_frequency]],
        columns=features
    )
    input_log = np.log1p(input_data)
    input_scaled = scaler.transform(input_log)
    return int(kmeans.predict(input_scaled)[0])

# Sidebar navigation
st.sidebar.title("📊 Product Clustering")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "🔮 Predict Cluster", "🤖 About Model"]
)
st.sidebar.markdown("---")
st.sidebar.info(
    "An unsupervised machine learning project using K-Means clustering."
)
st.sidebar.caption("Built with Python & Streamlit")

# HOME PAGE
if page == "🏠 Home":
    st.markdown("""
    <div class="hero">
        <h1>Product Clustering</h1>
        <p>Discover product groups using Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 📌 Project Overview")
    st.write("""
    This project uses Machine Learning to group products based on
    their sales behavior and performance.

    Instead of manually categorizing products, we use the
    **K-Means Clustering Algorithm** to discover patterns
    and similarities between products.
    """)

    st.markdown("## 🎯 Project Objectives")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h2>📊</h2><h3>Analyze Data</h3>
            <p>Understand product sales behavior through data analysis.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h2>🤖</h2><h3>Apply ML</h3>
            <p>Use K-Means to discover groups of similar products.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h2>🔮</h2><h3>Predict Cluster</h3>
            <p>Predict the cluster of a new product using its sales data.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## ⚙️ Project Technologies")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Language", "Python")
    c2.metric("Data Analysis", "Pandas")
    c3.metric("Numerical", "NumPy")
    c4.metric("Machine Learning", "Scikit-learn")
    c5.metric("Web App", "Streamlit")

    st.markdown("---")
    st.markdown("## 📈 Clustering Summary")
    c1, c2 = st.columns(2)
    c1.metric("Number of Clusters", "4")
    c2.metric("Algorithm", "K-Means")
    st.info("Navigate to Predict Cluster to test the trained model.")

# PREDICTION PAGE
elif page == "🔮 Predict Cluster":
    st.title("🔮 Product Cluster Prediction")
    st.write("""
    Enter the product's sales information below. The trained model
    will predict which cluster the product belongs to.
    """)
    st.markdown("---")
    st.subheader("📝 Product Information")

    selected_example = st.selectbox(
        "Or choose an example product to fill the fields:",
        ["Custom input"] + list(example_products.keys())
    )

    if selected_example == "Custom input":
        defaults = [100, 5.0, 500.0, 50]
    else:
        defaults = example_products[selected_example]

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            total_quantity = st.number_input(
                "Total Quantity", min_value=1,
                value=int(defaults[0]), step=10,
                help="Total number of units sold."
            )
            average_price = st.number_input(
                "Average Price", min_value=0.01,
                value=float(defaults[1]), step=0.5,
                help="Average selling price of the product."
            )
        with col2:
            total_revenue = st.number_input(
                "Total Revenue", min_value=0.01,
                value=float(defaults[2]), step=50.0,
                help="Total revenue generated by the product."
            )
            purchase_frequency = st.number_input(
                "Purchase Frequency", min_value=1,
                value=int(defaults[3]), step=5,
                help="Number of transaction records for this product."
            )

        st.markdown("---")
        submitted = st.form_submit_button(
            "🚀 Predict Product Cluster",
            use_container_width=True
        )

    if submitted:
        prediction = predict_product_cluster(
            total_quantity, average_price,
            total_revenue, purchase_frequency
        )
        result = cluster_info.get(
            prediction,
            {
                "name": f"Cluster {prediction}",
                "description": "No additional description available.",
                "emoji": "📦"
            }
        )

        st.markdown("---")
        st.subheader("🎯 Prediction Result")
        st.markdown(f"""
        <div class="result-card">
            <p>Predicted Cluster</p>
            <h1>Cluster {prediction}</h1>
            <h2>{result['emoji']} {result['name']}</h2>
            <p>{result['description']}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 📊 Your Product Information")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Quantity", f"{total_quantity:,}")
        c2.metric("Average Price", f"{average_price:,.2f}")
        c3.metric("Revenue", f"{total_revenue:,.2f}")
        c4.metric("Frequency", f"{purchase_frequency:,}")

        calculated_revenue = total_quantity * average_price
        if not np.isclose(total_revenue, calculated_revenue,
                          rtol=0.05, atol=0.01):
            st.warning(
                "Total Revenue is noticeably different from Quantity × "
                "Average Price. In this project, Revenue was calculated "
                "from Quantity × Price. Check these values if this is "
                "a real product."
            )

        st.success(f"The model assigned this product to Cluster {prediction}.")
        st.caption(
            "The example presets are based on cluster averages. "
            "They are useful for testing, but the predicted cluster "
            "is not guaranteed to match the example's cluster number."
        )

# =========================================================
# ABOUT MODEL PAGE
# =========================================================

elif page == "🤖 About Model":

    # -----------------------------------------------------
    # 1. PROJECT INTRODUCTION
    # -----------------------------------------------------

    st.title("📊 Product Clustering - Project Presentation")

    st.markdown("""
    <div class="hero">
        <h1>Product Clustering Using Machine Learning</h1>
        <p>
            An Unsupervised Learning Approach to Discover
            Product Sales Patterns
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ## 1. 📌 Project Introduction

    Product Clustering is a Machine Learning project that aims
    to group products based on their sales behavior and
    performance.

    In retail businesses, thousands of products may have
    different sales patterns. Some products generate high revenue,
    some have high sales volume, while others have low demand
    or higher prices.

    Understanding these patterns helps businesses analyze
    their products and make better data-driven decisions.

    In this project, we use **K-Means Clustering**, an
    Unsupervised Machine Learning algorithm, to discover
    groups of similar products based on their sales data.
    """)

    st.markdown("---")

    # -----------------------------------------------------
    # 2. PROJECT OBJECTIVES
    # -----------------------------------------------------

    st.markdown("## 2. 🎯 Project Objectives")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>📊 Data Analysis</h3>
            <p>
                Explore retail transaction data and understand
                product sales behavior.
            </p>
        </div>

        <br>

        <div class="info-card">
            <h3>🧹 Data Preprocessing</h3>
            <p>
                Clean and prepare raw data to make it suitable
                for Machine Learning.
            </p>
        </div>

        <br>

        <div class="info-card">
            <h3>🤖 Machine Learning</h3>
            <p>
                Apply K-Means to discover meaningful groups
                of similar products.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>🔍 Pattern Discovery</h3>
            <p>
                Identify products with similar sales
                characteristics and performance.
            </p>
        </div>

        <br>

        <div class="info-card">
            <h3>📈 Model Evaluation</h3>
            <p>
                Evaluate clustering quality using
                Elbow Method and Silhouette Score.
            </p>
        </div>

        <br>

        <div class="info-card">
            <h3>🌐 Interactive Application</h3>
            <p>
                Build a Streamlit application that allows
                users to predict the cluster of a product.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # -----------------------------------------------------
    # 3. DATASET
    # -----------------------------------------------------

    st.markdown("## 3. 📂 Dataset Description")

    st.write("""
    The project uses the **Online Retail II Dataset** from
    the UCI Machine Learning Repository.

    The dataset contains real transaction records from a
    UK-based online retail store.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", "1,067,371")
    col2.metric("Original Columns", "8")
    col3.metric("Time Period", "2009 - 2011")

    st.markdown("### Original Dataset Features")

    dataset_columns = pd.DataFrame({
        "Column": [
            "Invoice",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "Price",
            "Customer ID",
            "Country"
        ],

        "Description": [
            "Unique invoice number",
            "Product identification code",
            "Product name",
            "Quantity of products purchased",
            "Date and time of transaction",
            "Unit price of product",
            "Customer identification number",
            "Customer's country"
        ]
    })

    st.dataframe(
        dataset_columns,
        use_container_width=True,
        hide_index=True
    )

    st.info("""
    The original dataset contains two sheets covering
    transactions from December 2009 to December 2011.
    """)

    st.markdown("---")

    # -----------------------------------------------------
    # 4. DATA PREPROCESSING
    # -----------------------------------------------------

    st.markdown("## 4. 🧹 Data Preprocessing")

    st.write("""
    Before applying Machine Learning, the original dataset
    needed cleaning and preparation.
    """)

    st.markdown("### Step 1: Remove Cancelled Transactions")

    st.write("""
    Transactions with invoice numbers starting with 'C'
    were removed because they represent cancelled orders.
    """)

    st.code("""
df_clean = df.copy()

df_clean = df_clean[
    ~df_clean['Invoice'].astype(str).str.startswith('C')
]
""", language="python")

    st.markdown("### Step 2: Remove Unnecessary Columns")

    st.write("""
    The following columns were removed:

    - Customer ID
    - Invoice
    - Description

    We focused on product-level sales behavior rather than
    individual customer information or invoice details.
    """)

    st.code("""
df_clean.drop(
    columns=['Customer ID', 'Invoice', 'Description'],
    inplace=True
)
""", language="python")

    st.markdown("### Step 3: Remove Invalid Values")

    st.write("""
    Transactions with non-positive Quantity or Price were
    removed to ensure that the analysis focuses on valid
    sales records.
    """)

    st.code("""
df_clean = df_clean[
    (df_clean['Quantity'] > 0) &
    (df_clean['Price'] > 0)
]
""", language="python")

    st.success("""
    After cleaning, the dataset was ready for feature
    engineering and product-level analysis.
    """)

    st.markdown("---")

    # -----------------------------------------------------
    # 5. FEATURE ENGINEERING & AGGREGATION
    # -----------------------------------------------------

    st.markdown("## 5. ⚙️ Feature Engineering & Aggregation")

    st.write("""
    The original dataset contains transaction-level records,
    where each row represents a product transaction.

    However, our goal is to cluster products, not transactions.

    Therefore, we transformed the data from transaction-level
    into product-level data by grouping records using StockCode.
    """)

    st.markdown("### Step 1: Calculate Revenue")

    st.write("""
    We created a new feature called Revenue by multiplying
    the quantity sold by the product price.
    """)

    st.code("""
df_clean['Revenue'] = (
    df_clean['Quantity'] * df_clean['Price']
)
""", language="python")

    st.markdown("### Step 2: Group Products")

    st.write("""
    We grouped the dataset by StockCode and calculated
    four important metrics for each product.
    """)

    st.code("""
product_data = df_clean.groupby('StockCode').agg(

    Total_Quantity=('Quantity', 'sum'),

    Average_Price=('Price', 'mean'),

    Total_Revenue=('Revenue', 'sum'),

    Purchase_Frequency=('StockCode', 'count')

).reset_index()
""", language="python")

    st.markdown("### Aggregated Features")

    aggregation_info = pd.DataFrame({
        "Feature": [
            "Total_Quantity",
            "Average_Price",
            "Total_Revenue",
            "Purchase_Frequency"
        ],

        "Meaning": [
            "Total number of units sold for each product.",
            "Average selling price of each product.",
            "Total revenue generated by each product.",
            "Number of transaction records for each product."
        ]
    })

    st.dataframe(
        aggregation_info,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # -----------------------------------------------------
    # 6. FEATURES SELECTION
    # -----------------------------------------------------

    st.markdown("## 6. 📥 Features Selection")

    st.write("""
    We selected four numerical features to represent
    each product's sales behavior.
    """)

    features_table = pd.DataFrame({
        "Feature": [
            "Total_Quantity",
            "Average_Price",
            "Total_Revenue",
            "Purchase_Frequency"
        ],

        "Purpose": [
            "Measures product sales volume.",
            "Measures product price level.",
            "Measures financial performance.",
            "Measures how frequently the product appears in transactions."
        ]
    })

    st.dataframe(
        features_table,
        use_container_width=True,
        hide_index=True
    )

    st.info("""
    StockCode is used to identify and group products,
    but it is not used as a numerical feature in K-Means.
    """)

    st.markdown("---")

    # -----------------------------------------------------
    # 7. DATA TRANSFORMATION & SCALING
    # -----------------------------------------------------

    st.markdown("## 7. 🔄 Data Transformation & Scaling")

    st.markdown("### Step 1: Log Transformation")

    st.write("""
    Sales features can contain very large values and
    significant differences in scale.

    We applied the log1p transformation to reduce the
    effect of extremely large values and make the
    distributions more manageable.
    """)

    st.code("""
X = product_data[features]

X_log = np.log1p(X)
""", language="python")

    st.markdown("### Step 2: Standardization")

    st.write("""
    K-Means is distance-based, so features with larger
    numerical scales can dominate the distance calculation.

    We used StandardScaler to standardize the features
    before applying the clustering algorithm.
    """)

    st.code("""
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_log)
""", language="python")

    st.success("""
    The transformed and scaled data was ready for
    the clustering process.
    """)

    st.markdown("---")

    # -----------------------------------------------------
    # 8. ALGORITHM
    # -----------------------------------------------------

    st.markdown("## 8. 🤖 Machine Learning Algorithm")

    st.subheader("K-Means Clustering")

    st.write("""
    K-Means is an Unsupervised Machine Learning algorithm
    that divides data points into K groups called clusters.

    Each cluster has a center called a **Centroid**.

    The algorithm works by:

    1. Choosing the number of clusters K.
    2. Initializing K centroids.
    3. Assigning each data point to its nearest centroid.
    4. Updating the centroids based on the assigned points.
    5. Repeating the process until the clusters become stable.
    """)

    st.markdown("### Why K-Means?")

    st.write("""
    We selected K-Means because:

    - It is suitable for numerical data.
    - It groups products based on similarity.
    - It is relatively simple to implement and interpret.
    - It allows us to discover product groups without
      predefined labels.
    """)

    st.markdown("---")

    # -----------------------------------------------------
    # 9. SELECTING NUMBER OF CLUSTERS
    # -----------------------------------------------------

    st.markdown("## 9. 🔢 Selecting the Number of Clusters")

    st.write("""
    Choosing the correct number of clusters is an important
    step in K-Means.

    We used two evaluation approaches:
    """)

    st.markdown("### A. Elbow Method")

    st.write("""
    The Elbow Method examines how the Within-Cluster Sum
    of Squares (WCSS) changes as the number of clusters
    increases.

    We look for the point where adding more clusters
    produces a smaller improvement.
    """)

    st.markdown("### B. Silhouette Score")

    st.write("""
    The Silhouette Score measures how similar a data point
    is to its own cluster compared with other clusters.

    Its value ranges from -1 to 1:

    - Close to 1: Points are well matched to their clusters.
    - Around 0: Clusters may overlap.
    - Below 0: Some points may be assigned to the wrong cluster.
    """)

    st.markdown("### Comparison of Different K Values")

    silhouette_data = pd.DataFrame({
        "Number of Clusters (K)": [
            2, 3, 4, 5, 6, 7, 8, 9, 10
        ],

        "Silhouette Score (Sampled)": [
            0.4208,
            0.3236,
            0.3322,
            0.3166,
            0.3185,
            0.3003,
            0.3033,
            0.2924,
            0.2967
        ]
    })

    st.dataframe(
        silhouette_data,
        use_container_width=True,
        hide_index=True
    )

    st.write("""
    K = 2 achieved the highest sampled Silhouette Score.

    However, we selected K = 4 to obtain more detailed
    product groups and distinguish different sales behaviors.

    This is a trade-off between clustering quality according
    to the Silhouette Score and the level of detail in the
    resulting product groups.
    """)

    st.warning("""
    K = 4 was selected for more detailed segmentation,
    not because it achieved the highest Silhouette Score.
    """)

    st.markdown("---")

    # -----------------------------------------------------
    # 10. TRAINING THE MODEL
    # -----------------------------------------------------

    st.markdown("## 10. 🏋️ Model Training")

    st.write("""
    After selecting K = 4, we trained the K-Means model
    using the scaled product features.
    """)

    st.code("""
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

product_data['Cluster'] = (
    kmeans.fit_predict(X_scaled)
)
""", language="python")

    st.markdown("### Cluster Distribution")

    cluster_distribution = pd.DataFrame({
        "Cluster": [
            "Cluster 0",
            "Cluster 1",
            "Cluster 2",
            "Cluster 3"
        ],

        "Number of Products": [
            1518,
            1645,
            946,
            808
        ]
    })

    st.bar_chart(
        cluster_distribution.set_index("Cluster")
    )

    st.dataframe(
        cluster_distribution,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # -----------------------------------------------------
    # 11. CLUSTER ANALYSIS
    # -----------------------------------------------------

    st.markdown("## 11. 🔍 Cluster Analysis & Interpretation")

    st.write("""
    After training, we analyzed the average feature values
    within each cluster to understand the characteristics
    of the products assigned to it.
    """)

    cluster_means = pd.DataFrame({
        "Cluster": [
            "Cluster 0",
            "Cluster 1",
            "Cluster 2",
            "Cluster 3"
        ],

        "Total Quantity": [
            6255.26,
            1012.66,
            29.83,
            285.63
        ],

        "Average Price": [
            2.89,
            1.91,
            4.15,
            37.99
        ],

        "Total Revenue": [
            11207.01,
            858.05,
            63.21,
            3080.51
        ],

        "Purchase Frequency": [
            545.90,
            84.96,
            8.55,
            80.64
        ]
    })

    st.dataframe(
        cluster_means,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Understanding Each Cluster")

    with st.expander("🚀 Cluster 0 - High Performance Products"):
        st.write("""
        This group contains products with:

        - High total quantity.
        - High total revenue.
        - High purchase frequency.

        These products have strong sales activity
        compared with the other groups.
        """)

    with st.expander("📦 Cluster 1 - Regular Products"):
        st.write("""
        This group contains products with relatively
        lower average prices and moderate or lower
        sales activity compared with Cluster 0.
        """)

    with st.expander("📉 Cluster 2 - Low Activity Products"):
        st.write("""
        This group contains products with:

        - Very low total quantity.
        - Very low total revenue.
        - Very low purchase frequency.

        These products have limited sales activity.
        """)

    with st.expander("💎 Cluster 3 - Premium Products"):
        st.write("""
        This group contains products with a much higher
        average price and meaningful total revenue,
        despite having lower sales volume than Cluster 0.
        """)

    st.caption("""
    Note: Cluster names are descriptive interpretations
    based on the average values. K-Means itself generates
    numerical cluster labels.
    """)

    st.markdown("---")

    # -----------------------------------------------------
    # 12. MODEL EVALUATION
    # -----------------------------------------------------

    st.markdown("## 12. 📈 Model Evaluation")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Silhouette Score - K=4",
            "0.3229"
        )

    with col2:
        st.metric(
            "PCA Explained Variance",
            "97.58%"
        )

    st.markdown("### Silhouette Score")

    st.write("""
    The full K = 4 model achieved a Silhouette Score
    of approximately 0.323.

    This indicates that the clusters have some separation,
    although there is still room for improvement.
    """)

    st.markdown("### Principal Component Analysis (PCA)")

    st.write("""
    We also applied PCA for dimensionality reduction
    and visualization.

    The first two principal components explained
    approximately 97.58% of the variance in the
    scaled feature data.

    This means that two dimensions preserved most
    of the information in the four scaled features.
    """)

    st.info("""
    PCA was used to help visualize the data.
    The trained K-Means model itself uses the four
    original scaled features, not the two PCA components.
    """)

    st.markdown("---")

    # -----------------------------------------------------
    # 13. STREAMLIT APPLICATION
    # -----------------------------------------------------

    st.markdown("## 13. 🌐 Streamlit Web Application")

    st.write("""
    After completing the data analysis and model training,
    we built an interactive web application using Streamlit.

    The application allows users to enter numerical
    information about a product and receive a predicted
    cluster from the trained K-Means model.
    """)

    st.markdown("### How Prediction Works")

    st.write("""
    When a user enters product information:

    1. The application collects the four numerical features.
    2. It applies the same log1p transformation used during training.
    3. It applies the previously fitted StandardScaler.
    4. The trained K-Means model predicts the nearest cluster.
    5. The application displays the predicted cluster and its description.
    """)

    st.code("""
input_log = np.log1p(input_data)

input_scaled = scaler.transform(input_log)

prediction = kmeans.predict(input_scaled)
""", language="python")

    st.markdown("### Saved Model")

    st.write("""
    We saved the trained K-Means model, StandardScaler,
    and feature order using Joblib.

    This allows the Streamlit application to load the
    trained model without training it again every time
    the website starts.
    """)

    st.code("""
model_data = {
    'model': kmeans,
    'scaler': scaler,
    'features': features
}

joblib.dump(
    model_data,
    'product_cluster_model.pkl'
)
""", language="python")

    st.markdown("---")

    # -----------------------------------------------------
    # 14. PROJECT WORKFLOW SUMMARY
    # -----------------------------------------------------

    st.markdown("## 14. 🗺️ Complete Project Workflow")

    workflow = [
        ("01", "Dataset Collection", "Online Retail II Dataset"),
        ("02", "Data Cleaning", "Remove cancelled and invalid transactions"),
        ("03", "Feature Engineering", "Calculate Revenue"),
        ("04", "Product Aggregation", "Group transactions by StockCode"),
        ("05", "Feature Selection", "Select four numerical features"),
        ("06", "Preprocessing", "Log Transformation and StandardScaler"),
        ("07", "Model Selection", "Elbow Method and Silhouette Score"),
        ("08", "Model Training", "K-Means with K = 4"),
        ("09", "Evaluation", "Silhouette Score and PCA"),
        ("10", "Deployment", "Build Streamlit prediction application")
    ]

    for number, title, description in workflow:
        st.markdown(f"""
        <div class="info-card" style="min-height: auto; margin-bottom: 10px;">
            <h3>{number}. {title}</h3>
            <p>{description}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # -----------------------------------------------------
    # 15. LIMITATIONS
    # -----------------------------------------------------

    st.markdown("## 15. ⚠️ Project Limitations")

    st.write("""
    - The model depends on the four numerical sales features.
    - A product name or image alone cannot be used for prediction.
    - The cluster labels are numerical identifiers, not predefined categories.
    - K = 4 provides more detailed groups, but K = 2 achieved
      a higher sampled Silhouette Score.
    - The model assigns products to the nearest learned centroid;
      this does not guarantee a business outcome or future sales performance.
    """)

    st.markdown("---")

    # -----------------------------------------------------
    # 16. CONCLUSION
    # -----------------------------------------------------

    st.markdown("## 16. 🏁 Conclusion")

    st.write("""
    In this project, we developed a complete Machine Learning
    workflow for product segmentation.

    We started with raw retail transaction data, cleaned and
    transformed it, created product-level features, and applied
    K-Means clustering to discover groups of products with
    different sales behaviors.

    We evaluated the clustering results and built an interactive
    Streamlit application that allows users to test the trained
    model with new product information.

    The project demonstrates how Data Analysis and Unsupervised
    Machine Learning can be used together to discover patterns
    in retail data.
    """)

    st.success("""
    Project Status: Data Analysis, Model Training,
    Evaluation, and Streamlit Application Completed.
    """)

    st.markdown("---")

    st.markdown("""
    <div class="footer">
        <h3>Product Clustering Project</h3>
        <p>Machine Learning | Unsupervised Learning | K-Means</p>
        <p>Built with Python, Pandas, NumPy, Scikit-learn & Streamlit</p>
    </div>
    """, unsafe_allow_html=True)