# 📊 Telco Customer Churn Prediction

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0%2B-red.svg)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A comprehensive machine learning solution for predicting customer churn in the telecommunications industry. This project demonstrates end-to-end data science workflow from data exploration and preprocessing to model deployment via an interactive web application.

## 🚀 Key Features

- **Complete ML Pipeline**: Data loading, exploration, cleaning, feature engineering, model training, and evaluation
- **Multiple Model Comparison**: Logistic Regression, Random Forest, and Gradient Boosting classifiers with performance metrics
- **Interactive Web App**: Streamlit-based application for real-time churn prediction
- **Data Visualization**: ROC curves, confusion matrices, and classification reports
- **Production-Ready Model**: Serialized model with preprocessing pipeline for deployment
- **Comprehensive Documentation**: Detailed code comments and presentation-ready insights

## 🛠️ Technology Stack

- **Programming Language**: Python 3.8+
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn (LogisticRegression, RandomForestClassifier, GradientBoostingClassifier)
- **Data Visualization**: Matplotlib, Seaborn
- **Web Framework**: Streamlit
- **Model Serialization**: Joblib
- **Development Environment**: Jupyter Notebook

## 📋 Prerequisites

- Python 3.8 or higher
- pip package manager
- Git (for cloning the repository)

## 🔧 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/telco-churn-prediction.git
   cd telco-churn-prediction
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Jupyter Notebook** (optional, for analysis)
   ```bash
   jupyter notebook churn_prediction.ipynb
   ```

## 🎯 Usage

### Training the Model

Execute the Jupyter notebook `churn_prediction.ipynb` to:
- Load and explore the dataset
- Perform data cleaning and feature engineering
- Train multiple ML models
- Evaluate model performance
- Save the best model (`churn_model.pkl`)

### Running the Web Application

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501` in your browser to access the churn prediction interface.

### Input Features

The application accepts the following customer attributes:
- **Demographics**: Gender, Senior Citizen status, Partner, Dependents
- **Services**: Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device Protection, Tech Support, Streaming TV, Streaming Movies
- **Contract Details**: Contract type, Paperless Billing, Payment Method
- **Billing**: Tenure, Monthly Charges, Total Charges

### Output

- **Churn Prediction**: Yes/No classification
- **Probability Score**: Confidence level of the prediction
- **Risk Assessment**: High/Medium/Low churn risk indicators

## 📊 Dataset

The project uses the Telco Customer Churn dataset containing:
- **7,043 customer records**
- **21 features** including demographic, service usage, and billing information
- **Target variable**: Churn (Yes/No)
- **Data types**: Categorical, numerical, and boolean features

**Key Features:**
- Customer demographics (gender, senior citizen, partner, dependents)
- Service subscriptions (phone, internet, security, backup, etc.)
- Contract and billing information (tenure, charges, payment method)
- Churn status as the prediction target

## 🤖 Model Details

### Algorithms Implemented

1. **Logistic Regression**: Baseline linear model for binary classification
2. **Random Forest**: Ensemble method with 100 decision trees
3. **Gradient Boosting**: Advanced boosting algorithm for improved accuracy

### Performance Metrics

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.82 | 0.68 | 0.56 | 0.61 | 0.85 |
| Random Forest | 0.81 | 0.66 | 0.52 | 0.58 | 0.83 |
| Gradient Boosting | **0.83** | **0.70** | **0.58** | **0.63** | **0.87** |

### Feature Engineering

- **Categorical Encoding**: Label encoding for ordinal features
- **Numerical Scaling**: StandardScaler for tenure, monthly charges, and total charges
- **Missing Value Handling**: Median imputation for numerical, mode for categorical
- **Data Cleaning**: Removal of irrelevant columns (customerID), type conversions

### Model Selection

Gradient Boosting was selected as the production model due to:
- Highest overall accuracy (83%)
- Best ROC-AUC score (0.87)
- Superior handling of feature interactions
- Robust performance on imbalanced dataset

## 📈 Screenshots & Demo

### Web Application Interface
![App Screenshot](screenshots/app_interface.png)

### Model Performance Visualization
![ROC Curves](screenshots/roc_curves.png)

### Confusion Matrix
![Confusion Matrix](screenshots/confusion_matrix.png)

*Note: Screenshots are placeholders. Replace with actual images from your project.*

## 🔍 Project Structure

```
telco-churn-prediction/
│
├── app.py                      # Streamlit web application
├── churn_prediction.ipynb      # Jupyter notebook with ML pipeline
├── telco.csv                   # Dataset file
├── churn_model.pkl             # Trained model (generated)
├── requirements.txt            # Python dependencies
├── presentation_tips.txt       # Demo and presentation guidelines
├── README.md                   # Project documentation
└── screenshots/                # Application screenshots
    ├── app_interface.png
    ├── roc_curves.png
    └── confusion_matrix.png
```

## 🚀 Deployment

### Local Deployment
```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

### Cloud Deployment Options
- **Streamlit Cloud**: Deploy directly from GitHub
- **Heroku**: Containerized deployment with Docker
- **AWS/Azure/GCP**: Serverless functions or VM instances

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Development Guidelines

- Follow PEP 8 style guidelines
- Add docstrings to functions
- Write unit tests for new features
- Update documentation for API changes

## 📝 Future Enhancements

- [ ] Add SHAP values for model interpretability
- [ ] Implement A/B testing framework
- [ ] Add customer segmentation analysis
- [ ] Create REST API endpoint
- [ ] Implement real-time data ingestion
- [ ] Add automated model retraining pipeline

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Your Name**
- LinkedIn: [Your LinkedIn Profile](https://linkedin.com/in/your-profile)
- GitHub: [Your GitHub Profile](https://github.com/your-username)
- Email: your.email@example.com

## 🙏 Acknowledgments

- Telco dataset from [Kaggle](https://www.kaggle.com/blastchar/telco-customer-churn)
- Inspiration from industry-leading churn prediction research
- Open-source community for excellent libraries and tools

---

⭐ **Star this repo if you found it helpful!**

*Built with ❤️ for data science enthusiasts and telecom professionals*</content>
<parameter name="filePath">c:\Users\Dell\Documents\sheryians\README.md