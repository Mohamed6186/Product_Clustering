# Product Clustering

An end-to-end machine learning project that groups retail products into segments based on their sales behavior using **K-Means clustering**. The project includes data exploration and preprocessing in a Jupyter Notebook, a trained model, and an interactive **Streamlit** web application for predicting the cluster of a product.

## Project Overview

Product clustering helps explore how products differ in terms of sales volume, price, revenue, and purchase frequency. Instead of assigning predefined categories, this project uses unsupervised learning to discover groups with similar patterns in the transaction data.

## Objectives

- Explore and prepare real-world retail transaction data.
- Build product-level features from individual transactions.
- Apply K-Means clustering to segment products.
- Evaluate and interpret the resulting clusters.
- Provide an interactive interface to predict the cluster of a product using its features.

## Dataset

The project uses the **Online Retail II** dataset from the UCI Machine Learning Repository.

- **Source:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii)
- **Transactions:** 1,067,371
- **Period:** December 2009 – December 2011
- **Original fields:** Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country

The original dataset is not included in this repository. Download it from the UCI source and place it in the `data/` directory if you want to rerun the notebook from the beginning.

## Project Workflow

1. **Exploratory Data Analysis (EDA)**  
   Inspect the dataset and understand its columns and transaction patterns.

2. **Data Cleaning**  
   Remove cancelled invoices and invalid records with non-positive quantity or price. Drop columns that are not required for the product-level clustering analysis.

3. **Feature Engineering**  
   Calculate revenue for each transaction:  
   `Revenue = Quantity × Price`

4. **Product-Level Aggregation**  
   Group transactions by `StockCode` and calculate:
   - `Total_Quantity`
   - `Average_Price`
   - `Total_Revenue`
   - `Purchase_Frequency`

   `Purchase_Frequency` represents the number of transaction rows recorded for a product; it is not the number of distinct invoices.

5. **Preprocessing**  
   Apply `log1p` to reduce feature skewness, then standardize the features using `StandardScaler`.

6. **Model Training**  
   Train a K-Means model using four clusters (`K=4`) and a fixed random state for reproducibility.

7. **Evaluation and Visualization**  
   Use the Elbow Method and Silhouette Score to investigate the number of clusters. PCA is used for visualization, not as the input to the final K-Means model.

8. **Interactive Prediction**  
   The Streamlit app applies the same `log1p` transformation and fitted scaler before passing the input to the saved K-Means model.

## Selected Model Results

The final model uses **K-Means with K=4**.

| Cluster | Number of products | General interpretation |
|---|---:|---|
| 0 | 1,518 | High-volume products with high revenue and purchase frequency |
| 1 | 1,645 | Lower-volume products with relatively lower average prices |
| 2 | 946 | Products with very low quantity, revenue, and purchase frequency |
| 3 | 808 | Higher-priced products with meaningful revenue despite lower volume |

The full-model Silhouette Score for `K=4` is approximately **0.3229**. In the sampled comparison, `K=2` achieved a higher score than `K=4`. We retained `K=4` to explore a more detailed segmentation, so it should not be described as the best choice according to Silhouette Score alone.

The cluster descriptions above are interpretations based on feature averages. K-Means itself produces numeric cluster labels; these descriptions are not labels learned by the algorithm.

PCA with two components explained approximately **97.58%** of the variance in the scaled features. PCA was used for visualization and analysis only; the final K-Means model was trained on the four scaled features listed above.

## Repository Structure

```text
Product_Clustering/
│
├── app.py
├── model/
│   └── product_cluster_model.pkl
├── notebooks/
│   └── Product_Clustering.ipynb
├── data/
│   └── README.md
├── requirements.txt
├── README.md
└── .gitignore
```

> The dataset is kept outside the repository to avoid committing a large source file. The deployed Streamlit app uses the saved model and does not need the original dataset.

## Run the App Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Product_Clustering
```

### 2. (Recommended) Create and activate a virtual environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Streamlit

```bash
streamlit run app.py
```

The app will open in your browser. If it does not, Streamlit will print a local address in the terminal.

## Model Input Features

Enter the following product-level features in the prediction page:

- **Total Quantity:** Total number of units sold.
- **Average Price:** Average unit price.
- **Total Revenue:** Total sales revenue.
- **Purchase Frequency:** Number of transaction rows for the product.

The app transforms the inputs using `log1p`, scales them with the saved `StandardScaler`, and predicts a cluster using the saved K-Means model.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Streamlit
- Joblib

## Notes and Limitations

- This is an unsupervised learning project; there are no predefined target labels.
- Cluster numbers are identifiers, not rankings.
- Cluster interpretations describe patterns in this dataset and may change with different data or preprocessing choices.
- The model expects positive, meaningful feature values similar to those used during training.
- The saved model, scaler, and feature order must remain consistent with the preprocessing pipeline.

## Dataset Citation

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D

## Author

**Mohamed Ehab**

---

*Academic Machine Learning project — Product Segmentation using Unsupervised Learning.*
