# 🏦 Bank Marketing Campaign Prediction – MLOps Project

An end-to-end Machine Learning and MLOps project that predicts whether a bank customer will subscribe to a term deposit based on marketing campaign and customer-related information.

The project combines data preprocessing, feature engineering, machine learning model development, model evaluation, experiment tracking, data versioning, deployment, and model monitoring in an interactive Streamlit application.

---

## 🚀 Project Overview

Banks conduct marketing campaigns to encourage customers to subscribe to term deposits. Identifying customers who are more likely to subscribe can help improve campaign effectiveness and reduce unnecessary marketing efforts.

This project develops a binary classification system to predict customer subscription outcomes.

**Prediction Classes:**
- Yes – Customer subscribes to a term deposit.
- No – Customer does not subscribe to a term deposit.

### Dataset Information

| Description | Details |
|---|---|
| Dataset | Bank Marketing Dataset |
| Total Records | 45,211 |
| Input Features | 16 |
| Target Variable | `y` |
| Problem Type | Binary Classification |
| Prediction Classes | Yes / No |

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Development | ML Pipelines |
| Hyperparameter Tuning | RandomizedSearchCV |
| Data Versioning | DVC |
| Experiment Configuration | YAML |
| Web Application | Streamlit |
| Model Deployment | Docker |
| Version Control | Git, GitHub |

---

## 🤖 Machine Learning Models

The following classification algorithms were implemented and evaluated:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Support Vector Machine (SVM)
5. Naive Bayes

Model evaluation and comparison were performed to identify the most suitable model for the prediction task.

The selected model is integrated into the Streamlit application for customer predictions.

---

## ⚙️ Project Workflow

The project follows an end-to-end machine learning workflow:

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Model Training
6. Hyperparameter Tuning
7. Model Evaluation and Comparison
8. Model Selection
9. DVC Pipeline Management
10. Streamlit Application Development
11. Docker Containerization
12. Model Monitoring and Drift Analysis

---

## 📊 MLOps Implementation

This project extends beyond traditional machine learning model development by incorporating MLOps practices.

### 1. ML Pipeline

The machine learning workflow is organized into separate Python modules for preprocessing, model building, and evaluation.

### 2. DVC Pipeline

DVC is used to manage the machine learning pipeline and track pipeline dependencies.

Important files:

- `dvc.yaml`
- `dvc.lock`
- `params.yaml`

### 3. Model Evaluation

Multiple classification algorithms are compared using evaluation reports.

The project maintains model comparison and evaluation outputs for reference.

### 4. Prediction Logging

Customer predictions are recorded in a CSV file to maintain prediction history.

### 5. Data Drift Monitoring

A monitoring module analyzes changes in incoming data and generates drift reports.

### 6. Streamlit MLOps Dashboard

The interactive application provides five main sections:

- **Overview:** Dataset information, model status, and MLOps lifecycle.
- **Customer Prediction:** Predict term deposit subscription for individual customers.
- **Prediction History:** View previously generated predictions.
- **Drift Monitoring:** Review data drift monitoring results.
- **Model Comparison:** Compare evaluated machine learning models.

---

## 🖥️ Application Screenshots

Add your actual application screenshots in this section.

### 1. MLOps Dashboard
![MLOps Dashboard](screenshots/dashboard.png)<img width="1920" height="2554" alt="mlops dashboard" src="https://github.com/user-attachments/assets/4fbd6775-c416-4cee-a3f0-4d4ab987f636" />



### 2. Customer Prediction
![Customer Prediction](screenshots/prediction.png)<img width="1920" height="2668" alt="mlopsprediction" src="https://github.com/user-attachments/assets/402cef17-00b2-49d0-a35e-430af158fcfc" /><img width="1920" height="2668" alt="mlopsprediction2" src="https://github.com/user-attachments/assets/49a8b421-9b84-4624-846c-6462c5a960b6" />



### 3. Prediction History
![Prediction History](screenshots/history.png)<img width="1920" height="1965" alt="prediction history" src="https://github.com/user-attachments/assets/b923db9c-c6d8-403d-b3b0-a6afe6d3d887" />


### 4. Drift Monitoring
![Drift Monitoring](screenshots/drift.png)<img width="1920" height="1965" alt="mlops drift" src="https://github.com/user-attachments/assets/cb507f3b-359d-4a8f-882b-94f8cf74751a" />


### 5. Model Comparison
![Model Comparison](screenshots/model-comparison.png)<img width="1920" height="2077" alt="mlops modelcomparision" src="https://github.com/user-attachments/assets/a457e64e-61a8-465d-ac56-8d2823fbb430" />


---

## 📁 Project Structure

```text
Bank-Marketing-Campaign-Prediction/
│
├── app/
│   └── app.py
│
├── src/
│   ├── preprocessing.py
│   ├── predict.py
│   ├── model_building.py
│   ├── model_evaluation.py
│   ├── ml_pipeline.py
│   └── monitor_drift.py
│
├── data/
│
├── models/
│
├── notebooks/
│
├── reports/
│
├── logs/
│
├── .streamlit/
│   └── config.toml
│
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── README.md
```

---

## 💻 Run Locally

### Step 1: Clone the Repository

```bash
git clone https://github.com/abhinavyadav2705/bank-marketing-project.git
```

### Step 2: Navigate to the Project

```bash
cd bank-marketing-project
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
python -m streamlit run app/app.py
```

The application will open in your browser.

---

## 🐳 Docker Deployment

The application is containerized using Docker.

### Build Docker Image

```bash
docker build -t abhinavyadav2705/bank-marketing-app:latest .
```

### Run Docker Container

```bash
docker run -d --name bank-marketing-container-v2 -p 8502:8501 abhinavyadav2705/bank-marketing-app:latest
```

### Access Application

```text
http://localhost:8502
```

### Push Image to Docker Hub

```bash
docker push abhinavyadav2705/bank-marketing-app:latest
```

### Docker Hub Repository

https://hub.docker.com/r/abhinavyadav2705/bank-marketing-app

---

## 🌐 Live Deployment

**GitHub Repository:**  
https://github.com/abhinavyadav2705/bank-marketing-project

**Streamlit Cloud:**  
https://bank-marketing-project-6vpaczwy8jvnnrxdjmwhvq.streamlit.app/

**Docker Hub:**  
https://hub.docker.com/r/abhinavyadav2705/bank-marketing-app

---

## 🎯 Key Highlights

- End-to-end binary classification project.
- 45,211 customer records.
- Comparison of five machine learning algorithms.
- Feature engineering and preprocessing pipeline.
- Hyperparameter tuning.
- DVC-based pipeline management.
- Interactive Streamlit MLOps dashboard.
- Customer prediction and prediction history.
- Data drift monitoring.
- Docker-based application deployment.
- GitHub version control and cloud deployment.

---

## 🔮 Future Improvements

- Automated model retraining based on monitoring results.
- Advanced experiment tracking.
- Automated model performance monitoring.
- Continuous Integration and Continuous Deployment (CI/CD).
- Cloud-based model serving and monitoring.

---

## 👨‍💻 Author

**Abhinav Yadav**

Data Science Graduate | Aspiring Data Scientist | Machine Learning Enthusiast

**GitHub:**  
https://github.com/abhinavyadav2705

**LinkedIn:**  
https://www.linkedin.com/in/abhinavyadav2705/
