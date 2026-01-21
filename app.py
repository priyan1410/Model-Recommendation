import os
import pandas as pd
import numpy as np
import google.genai as genai
from flask import Flask, render_template, request, jsonify, send_file, session
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from io import BytesIO, StringIO
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json
from fpdf import FPDF
import pickle
import tempfile
import shutil

# ML Libraries
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif

# Load environment variables
load_dotenv()

# Configure Gemini - Auto-select working API key
def select_working_api_key():
    """Test multiple API keys and return the first working one."""
    api_keys = []

    # Collect all available API keys
    for i in range(1, 10):  # Check for GEMINI_API_KEY, GEMINI_API_KEY_2, etc.
        key_name = f"GEMINI_API_KEY" if i == 1 else f"GEMINI_API_KEY_{i}"
        key_value = os.getenv(key_name)
        if key_value:
            api_keys.append((key_name, key_value))

    if not api_keys:
        print("ERROR: No GEMINI_API_KEY found in .env file!")
        print("Please create a .env file with: GEMINI_API_KEY=your_key_here")
        return None, None

    print(f"Found {len(api_keys)} API key(s) to test...")

    # Test each API key
    for key_name, api_key in api_keys:
        print(f"Testing {key_name}...")
        try:
            # Test the API key with a simple request
            test_client = genai.Client(api_key=api_key)
            response = test_client.models.generate_content(
                model="models/gemini-2.5-flash",
                contents="Test"
            )

            # If we get here, the API key works
            print(f"✅ {key_name} is working and has quota available!")
            return api_key, key_name

        except Exception as e:
            error_str = str(e)
            if "429" in error_str and "RESOURCE_EXHAUSTED" in error_str:
                print(f"❌ {key_name} has quota exhausted, skipping...")
            else:
                print(f"❌ {key_name} failed: {error_str[:100]}..., skipping...")

    print("ERROR: No working API keys found with available quota!")
    return None, None

# Select working API key
API_KEY, SELECTED_KEY_NAME = select_working_api_key()

if not API_KEY:
    print("Please check your API keys and try again.")
    client = None
else:
    print(f"Selected working API key: {SELECTED_KEY_NAME}")
    # Initialize client with selected API key
    client = genai.Client(api_key=API_KEY)

    # List available models
    try:
        print("Listing available models...")
        models = client.list_models()
        for model in models:
            print(f"- {model.name}: {model.display_name}")
    except Exception as e:
        print(f"Error listing models: {e}")

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "ml-consultant-secret-key")
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['MODEL_FOLDER'] = 'models'
app.config['PREPROCESSED_FOLDER'] = 'preprocessed'

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODEL_FOLDER'], exist_ok=True)
os.makedirs(app.config['PREPROCESSED_FOLDER'], exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def analyze_with_gemini(df, target_column, notes="", ml_results=None):
    """Analyze dataset using Gemini AI."""
    # Check if client is available
    if client is None:
        return "# API Configuration Error\n\nNo valid Gemini API keys found. Please check your .env file and ensure you have valid API keys from https://makersuite.google.com/app/apikey"

    try:
        # Prepare data summary
        summary = {
            'rows': df.shape[0],
            'cols': df.shape[1],
            'target': target_column,
            'missing_values': int(df.isnull().sum().sum()),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'target_dtype': str(df[target_column].dtype) if target_column in df.columns else 'Not found',
            'target_unique': df[target_column].nunique() if target_column in df.columns else 0
        }
        
        # Prepare sample data (limit to 1000 characters)
        sample_data = df.head(5).to_string()
        if len(sample_data) > 1000:
            sample_data = sample_data[:1000] + "..."

        # Prepare statistical summary
        try:
            describe_data = df.describe(include='all').to_string()
            if len(describe_data) > 1500:
                describe_data = describe_data[:1500] + "..."
        except:
            describe_data = "Statistical summary not available for this dataset."

        # Create prompt
        prompt = f"""You are an expert Machine Learning Consultant. Analyze this dataset and provide professional recommendations.

DATASET SUMMARY:
- Rows: {summary['rows']}
- Columns: {summary['cols']}
- Target Variable: {summary['target']}
- Target Data Type: {summary['target_dtype']}
- Unique Values in Target: {summary['target_unique']}
- Missing Values: {summary['missing_values']}

SAMPLE DATA (first 5 rows):
{sample_data}

USER NOTES:
{notes if notes else "No additional notes provided."}
"""

        # Add ML results if available
        if ml_results:
            prompt += "\nACTUAL MODEL PERFORMANCE RESULTS:\n"
            # Sort models by performance
            sorted_models = []
            for model_name, result in ml_results.items():
                if 'error' not in result:
                    if 'test_accuracy' in result['metrics']:
                        score = result['metrics']['test_accuracy']
                    elif 'test_r2' in result['metrics']:
                        score = result['metrics']['test_r2']
                    else:
                        continue
                    sorted_models.append((model_name, score, result))

            sorted_models.sort(key=lambda x: x[1], reverse=True)

            for i, (model_name, score, result) in enumerate(sorted_models[:5]):  # Top 5 models
                prompt += f"{i+1}. {model_name}: {score:.4f}\n"

            prompt += "\n"

        prompt += """Provide a comprehensive analysis in markdown format with these sections:

# 🎯 Problem Classification
Determine if this is a classification, regression, clustering, or other ML problem.

# 📊 Data Quality Assessment
- Missing values analysis
- Data type issues
- Feature distributions

# 🤖 Model Recommendations
## Primary Model
- Best algorithm for this problem BASED ON THE ACTUAL PERFORMANCE RESULTS ABOVE
- Why it's suitable
## Alternative Models
- Other good performing models from the results"""
        
        # Generate response using the client
        response = client.models.generate_content(
            model="models/gemini-2.5-flash",
            contents=prompt
        )
        
        return response.text
        
    except Exception as e:
        error_str = str(e)

        # Check for specific API quota errors
        if "429" in error_str and "RESOURCE_EXHAUSTED" in error_str:
            error_msg = "# API Quota Exceeded\n\n"
            error_msg += "🚫 **Free Tier Limit Reached**\n\n"
            error_msg += "You've reached the daily limit of 20 requests for the Gemini API free tier.\n\n"
            error_msg += "**What this means:**\n"
            error_msg += "- You can make up to 20 AI analysis requests per day on the free plan\n"
            error_msg += "- The quota resets daily at midnight Pacific Time\n"
            error_msg += "- Each analysis request counts toward this limit\n\n"
            error_msg += "**Solutions:**\n"
            error_msg += "1. **Wait for quota reset** - Try again in a few hours\n"
            error_msg += "2. **Upgrade to paid plan** - Visit https://makersuite.google.com/app/apikey\n"
            error_msg += "3. **Use smaller datasets** - Reduce data size to potentially lower API usage\n"
            error_msg += "4. **Check usage** - Monitor at https://ai.dev/rate-limit\n\n"
            error_msg += "**Alternative approaches:**\n"
            error_msg += "- Try the visualization feature (uses less API quota)\n"
            error_msg += "- Use the data preview to understand your dataset first\n"
            error_msg += "- Consider batching multiple analyses into fewer requests\n\n"
            error_msg += "_Need more quota? Upgrade your Google AI Studio plan for higher limits._"
        else:
            error_msg = f"# Error in Analysis\n\nCould not generate analysis: {error_str}\n\n"
            error_msg += "**Possible solutions:**\n"
            error_msg += "1. Check your Gemini API key configuration\n"
            error_msg += "2. Ensure you have sufficient API quota\n"
            error_msg += "3. Try using a smaller dataset\n"
            error_msg += "4. Check your internet connection\n"
            error_msg += "5. Verify the API key has the correct permissions\n\n"
            error_msg += "Please try again or contact support."

        return error_msg

def preprocess_data(df, target_column):
    """Preprocess data: handle missing values, balance, encode, scale."""
    try:
        df_processed = df.copy()
        
        # Store original column names and types
        original_info = {
            'columns': list(df.columns),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'target': target_column,
            'original_shape': df.shape
        }
        
        # Separate target variable
        if target_column not in df_processed.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        y = df_processed[target_column]
        X = df_processed.drop(columns=[target_column])
        
        # Identify numerical and categorical columns
        numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Preprocessing pipelines
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Combine transformers
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        # Fit and transform
        X_processed = preprocessor.fit_transform(X)
        
        # Get feature names after one-hot encoding
        feature_names = []
        
        # Numeric features
        feature_names.extend(numeric_features)
        
        # Categorical features (one-hot encoded)
        if categorical_features:
            preprocessor.fit(X)  # Fit to get feature names
            cat_transformer = preprocessor.named_transformers_['cat']
            onehot = cat_transformer.named_steps['onehot']
            cat_feature_names = onehot.get_feature_names_out(categorical_features)
            feature_names.extend(cat_feature_names)
        
        # Handle target variable
        if y.dtype in ['object', 'category']:
            # Classification problem
            le = LabelEncoder()
            y_processed = le.fit_transform(y)
            target_encoder = le
            problem_type = 'classification'
        else:
            # Regression problem
            y_processed = y.values
            target_encoder = None
            problem_type = 'regression'
        
        # Handle class imbalance for classification
        if problem_type == 'classification' and len(np.unique(y_processed)) > 1:
            # Check if imbalance exists
            class_counts = np.bincount(y_processed)
            imbalance_ratio = class_counts.max() / class_counts.min()
            
            if imbalance_ratio > 2:  # Significant imbalance
                smote = SMOTE(random_state=42, k_neighbors=min(5, class_counts.min() - 1))
                X_processed, y_processed = smote.fit_resample(X_processed, y_processed)
                balancing_method = 'SMOTE'
            else:
                balancing_method = 'None (balanced)'
        else:
            balancing_method = 'Not applicable'
        
        # Feature selection if too many features
        if X_processed.shape[1] > 50:
            if problem_type == 'classification':
                selector = SelectKBest(f_classif, k=min(50, X_processed.shape[1]))
            else:
                selector = SelectKBest(f_classif, k=min(50, X_processed.shape[1]))
            X_processed = selector.fit_transform(X_processed, y_processed)
            selected_features = feature_names[selector.get_support()]
            feature_names = selected_features.tolist()
            feature_selection = f'Top {len(feature_names)} features selected'
        else:
            feature_selection = 'All features retained'
        
        # Create processed DataFrame
        processed_df = pd.DataFrame(X_processed, columns=feature_names)
        processed_df[target_column] = y_processed
        
        # Store preprocessing artifacts
        preprocessing_info = {
            'original_info': original_info,
            'preprocessor': preprocessor,
            'target_encoder': target_encoder,
            'problem_type': problem_type,
            'balancing_method': balancing_method,
            'feature_selection': feature_selection,
            'numeric_features': numeric_features,
            'categorical_features': categorical_features,
            'processed_shape': processed_df.shape,
            'missing_values_handled': True,
            'scaling_applied': True,
            'encoding_applied': True
        }
        
        return processed_df, preprocessing_info
        
    except Exception as e:
        raise Exception(f"Error in preprocessing: {str(e)}")

def train_ml_models(X_train, y_train, X_test, y_test, problem_type):
    """Train multiple ML models and return performance metrics."""
    results = {}
    
    if problem_type == 'classification':
        models = {
            'Random Forest': RandomForestClassifier(random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'SVM': SVC(random_state=42, probability=True),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'K-Nearest Neighbors': KNeighborsClassifier(),
            'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
            'LightGBM': lgb.LGBMClassifier(random_state=42)
        }
    else:  # regression
        models = {
            'Random Forest': RandomForestRegressor(random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(random_state=42),
            'Linear Regression': LinearRegression(),
            'SVM': SVR(),
            'Decision Tree': DecisionTreeRegressor(random_state=42),
            'K-Nearest Neighbors': KNeighborsRegressor(),
            'XGBoost': xgb.XGBRegressor(random_state=42),
            'LightGBM': lgb.LGBMRegressor(random_state=42)
        }
    
    # Hyperparameter grids for tuning
    param_grids = {
        'Random Forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10]
        },
        'Gradient Boosting': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7]
        },
        'Logistic Regression': {
            'C': [0.1, 1, 10],
            'penalty': ['l2']
        },
        'SVM': {
            'C': [0.1, 1, 10],
            'kernel': ['rbf', 'linear']
        },
        'Decision Tree': {
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10]
        },
        'K-Nearest Neighbors': {
            'n_neighbors': [3, 5, 7, 9],
            'weights': ['uniform', 'distance']
        },
        'XGBoost': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7]
        },
        'LightGBM': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'num_leaves': [31, 50, 100]
        }
    }
    
    for model_name, model in models.items():
        try:
            print(f"Training {model_name}...")
            
            # Perform hyperparameter tuning with GridSearchCV
            if model_name in param_grids:
                grid_search = GridSearchCV(
                    model,
                    param_grids[model_name],
                    cv=5,
                    scoring='accuracy' if problem_type == 'classification' else 'r2',
                    n_jobs=-1,
                    verbose=0
                )
                
                # Fit the model
                grid_search.fit(X_train, y_train)
                
                # Get best model and parameters
                best_model = grid_search.best_estimator_
                best_params = grid_search.best_params_
                cv_score = grid_search.best_score_
                
                # Make predictions
                y_pred = best_model.predict(X_test)
                y_pred_train = best_model.predict(X_train)
                
                # Calculate metrics
                if problem_type == 'classification':
                    test_accuracy = accuracy_score(y_test, y_pred)
                    train_accuracy = accuracy_score(y_train, y_pred_train)
                    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                    
                    metrics = {
                        'test_accuracy': round(test_accuracy, 4),
                        'train_accuracy': round(train_accuracy, 4),
                        'precision': round(precision, 4),
                        'recall': round(recall, 4),
                        'f1_score': round(f1, 4),
                        'cv_score': round(cv_score, 4)
                    }
                else:
                    test_mse = mean_squared_error(y_test, y_pred)
                    train_mse = mean_squared_error(y_train, y_pred_train)
                    test_r2 = r2_score(y_test, y_pred)
                    train_r2 = r2_score(y_train, y_pred_train)
                    
                    metrics = {
                        'test_mse': round(test_mse, 4),
                        'train_mse': round(train_mse, 4),
                        'test_r2': round(test_r2, 4),
                        'train_r2': round(train_r2, 4),
                        'cv_score': round(cv_score, 4)
                    }
                
                results[model_name] = {
                    'model': best_model,
                    'metrics': metrics,
                    'best_params': best_params,
                    'training_time': grid_search.refit_time_ if hasattr(grid_search, 'refit_time_') else None
                }
                
                print(f"  {model_name}: Test Accuracy/R2 = {metrics.get('test_accuracy', metrics.get('test_r2', 0)):.4f}")
                
            else:
                # Simple training without hyperparameter tuning
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_pred_train = model.predict(X_train)
                
                if problem_type == 'classification':
                    test_accuracy = accuracy_score(y_test, y_pred)
                    train_accuracy = accuracy_score(y_train, y_pred_train)
                    
                    metrics = {
                        'test_accuracy': round(test_accuracy, 4),
                        'train_accuracy': round(train_accuracy, 4)
                    }
                else:
                    test_r2 = r2_score(y_test, y_pred)
                    train_r2 = r2_score(y_train, y_pred_train)
                    
                    metrics = {
                        'test_r2': round(test_r2, 4),
                        'train_r2': round(train_r2, 4)
                    }
                
                results[model_name] = {
                    'model': model,
                    'metrics': metrics,
                    'best_params': {},
                    'training_time': None
                }
                
        except Exception as e:
            print(f"Error training {model_name}: {str(e)}")
            results[model_name] = {
                'error': str(e),
                'metrics': {}
            }
    
    return results

def safe_format_number(value, decimals=4):
    """Safely format a number, returning 'N/A' for non-numeric values."""
    try:
        if isinstance(value, str) and value == 'N/A':
            return 'N/A'
        return f"{float(value):.{decimals}f}"
    except (ValueError, TypeError):
        return 'N/A'

def generate_model_report(ml_results, preprocessing_info, target_column):
    """Generate comprehensive report of ML training results."""

    problem_type = preprocessing_info['problem_type']
    
    report = "# 🚀 Machine Learning Model Training Report\n\n"
    
    # Dataset Information
    report += "## 📊 Dataset Information\n"
    report += f"- **Original Shape**: {preprocessing_info['original_info']['original_shape'][0]} rows × {preprocessing_info['original_info']['original_shape'][1]} columns\n"
    report += f"- **Processed Shape**: {preprocessing_info['processed_shape'][0]} rows × {preprocessing_info['processed_shape'][1]} columns\n"
    report += f"- **Target Variable**: {target_column}\n"
    report += f"- **Problem Type**: {problem_type.capitalize()}\n\n"
    
    # Preprocessing Details
    report += "## 🔧 Preprocessing Steps Applied\n"
    report += f"- **Missing Values Handling**: {'Yes (Median for numeric, Mode for categorical)' if preprocessing_info['missing_values_handled'] else 'No'}\n"
    report += f"- **Feature Scaling**: {'Yes (StandardScaler)' if preprocessing_info['scaling_applied'] else 'No'}\n"
    report += f"- **Categorical Encoding**: {'Yes (One-Hot Encoding)' if preprocessing_info['encoding_applied'] else 'No'}\n"
    report += f"- **Class Balancing**: {preprocessing_info['balancing_method']}\n"
    report += f"- **Feature Selection**: {preprocessing_info['feature_selection']}\n"
    report += f"- **Numeric Features**: {len(preprocessing_info['numeric_features'])}\n"
    report += f"- **Categorical Features**: {len(preprocessing_info['categorical_features'])}\n\n"
    
    # Model Performance Summary
    report += "## 🏆 Model Performance Comparison\n\n"
    
    # Sort models by performance
    sorted_models = []
    for model_name, result in ml_results.items():
        if 'error' not in result:
            if problem_type == 'classification':
                score = result['metrics'].get('test_accuracy', 0)
            else:
                score = result['metrics'].get('test_r2', 0)
            sorted_models.append((model_name, score, result))
    
    sorted_models.sort(key=lambda x: x[1], reverse=True)
    
    # Create performance table
    if problem_type == 'classification':
        report += "| Model | Test Accuracy | Train Accuracy | Precision | Recall | F1-Score | CV Score |\n"
        report += "|-------|---------------|----------------|-----------|--------|----------|----------|\n"
        
        for model_name, score, result in sorted_models:
            metrics = result['metrics']
            report += f"| {model_name} | {safe_format_number(metrics.get('test_accuracy', 'N/A'))} | {safe_format_number(metrics.get('train_accuracy', 'N/A'))} | {safe_format_number(metrics.get('precision', 'N/A'))} | {safe_format_number(metrics.get('recall', 'N/A'))} | {safe_format_number(metrics.get('f1_score', 'N/A'))} | {safe_format_number(metrics.get('cv_score', 'N/A'))} |\n"
    else:
        report += "| Model | Test R² | Train R² | Test MSE | Train MSE | CV Score |\n"
        report += "|-------|---------|----------|----------|-----------|----------|\n"
        
        for model_name, score, result in sorted_models:
            metrics = result['metrics']
            report += f"| {model_name} | {safe_format_number(metrics.get('test_r2', 'N/A'))} | {safe_format_number(metrics.get('train_r2', 'N/A'))} | {safe_format_number(metrics.get('test_mse', 'N/A'))} | {safe_format_number(metrics.get('train_mse', 'N/A'))} | {safe_format_number(metrics.get('cv_score', 'N/A'))} |\n"
    
    report += "\n"
    
    # Best Model Selection
    if sorted_models:
        best_model_name, best_score, best_result = sorted_models[0]
        
        report += f"## 🏅 Best Performing Model: **{best_model_name}**\n"
        report += f"- **Score**: {safe_format_number(best_score)}\n"
        
        if best_result['best_params']:
            report += "- **Optimal Hyperparameters**:\n"
            for param, value in best_result['best_params'].items():
                report += f"  - `{param}`: `{value}`\n"
        
        report += "\n"
        
        # Model Insights
        report += "## 📈 Model Insights & Recommendations\n"
        
        # Check for overfitting
        if problem_type == 'classification':
            train_acc = best_result['metrics'].get('train_accuracy', 0)
            test_acc = best_result['metrics'].get('test_accuracy', 0)
            if train_acc - test_acc > 0.1:
                report += "⚠️ **Warning**: Potential overfitting detected (large gap between train and test accuracy)\n\n"
            else:
                report += "✅ **Good**: Model shows good generalization (train and test performance are close)\n\n"
        else:
            train_r2 = best_result['metrics'].get('train_r2', 0)
            test_r2 = best_result['metrics'].get('test_r2', 0)
            if train_r2 - test_r2 > 0.15:
                report += "⚠️ **Warning**: Potential overfitting detected (large gap between train and test R²)\n\n"
            else:
                report += "✅ **Good**: Model shows good generalization\n\n"
        
        # Feature importance for tree-based models
        if hasattr(best_result['model'], 'feature_importances_'):
            report += "### 🔍 Top 10 Most Important Features\n"
            try:
                importances = best_result['model'].feature_importances_
                if len(importances) > 0:
                    # Get feature names
                    feature_names = list(range(len(importances)))
                    
                    # Create feature importance DataFrame
                    importance_df = pd.DataFrame({
                        'feature': feature_names,
                        'importance': importances
                    })
                    importance_df = importance_df.sort_values('importance', ascending=False).head(10)
                    
                    for idx, row in importance_df.iterrows():
                        report += f"{idx+1}. Feature {int(row['feature'])}: {row['importance']:.4f}\n"
                    report += "\n"
            except:
                report += "Feature importance calculation not available\n\n"
    
    # Next Steps
    report += "## 🚀 Recommended Next Steps\n"
    report += "1. **Model Deployment**: Deploy the best model for production use\n"
    report += "2. **Monitoring**: Set up monitoring for model performance drift\n"
    report += "3. **Retraining**: Schedule regular retraining with new data\n"
    report += "4. **A/B Testing**: Test the model against existing solutions\n"
    report += "5. **Feature Engineering**: Consider creating additional features\n\n"
    
    # Technical Details
    report += "## ⚙️ Technical Details\n"
    report += "- **Train-Test Split**: 80-20 stratified split\n"
    report += "- **Cross-Validation**: 5-fold cross-validation for hyperparameter tuning\n"
    report += "- **Evaluation Metric**: " + ("Accuracy for classification" if problem_type == 'classification' else "R² for regression") + "\n"
    report += "- **Hyperparameter Tuning**: Grid Search with cross-validation\n"
    report += "- **Training Time**: Varies by model complexity\n"
    
    return report

def perform_full_ml_pipeline(df, target_column, notes=""):
    """Execute complete ML pipeline from preprocessing to model training."""
    try:
        # Validate dataset
        if df.shape[0] < 10:
            raise ValueError("Dataset must have at least 10 rows")
        if df.shape[1] < 2:
            raise ValueError("Dataset must have at least 2 columns")
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")

        # Check target column validity
        target_data = df[target_column]
        if target_data.isnull().all():
            raise ValueError(f"Target column '{target_column}' contains only null values")
        if target_data.nunique() < 2:
            raise ValueError(f"Target column '{target_column}' must have at least 2 unique values")

        # Determine problem type and validate target
        if target_data.dtype in ['object', 'category']:
            # Classification problem
            if target_data.nunique() > 50:  # Too many classes
                raise ValueError(f"Target column '{target_column}' has too many unique values ({target_data.nunique()}) for classification. Consider using regression or reducing categories.")
        else:
            # Regression problem - check if target is numeric
            try:
                pd.to_numeric(target_data.dropna(), errors='raise')
            except (ValueError, TypeError):
                raise ValueError(f"Target column '{target_column}' contains non-numeric values but is expected to be numeric for regression")

        # Step 1: Preprocess data
        print("Step 1: Preprocessing data...")
        processed_df, preprocessing_info = preprocess_data(df, target_column)
        
        # Step 2: Prepare data for training
        print("Step 2: Preparing data for training...")
        X = processed_df.drop(columns=[target_column])
        y = processed_df[target_column]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42,
            stratify=y if preprocessing_info['problem_type'] == 'classification' else None
        )
        
        # Step 3: Train models
        print("Step 3: Training ML models...")
        ml_results = train_ml_models(
            X_train, y_train, X_test, y_test, 
            preprocessing_info['problem_type']
        )
        
        # Step 4: Generate report
        print("Step 4: Generating report...")
        report = generate_model_report(ml_results, preprocessing_info, target_column)
        
        # Add Gemini analysis if available
        if client is not None:
            try:
                print("Step 5: Generating AI insights...")
                gemini_analysis = analyze_with_gemini(df, target_column, notes, ml_results)
                report += "\n" + "="*50 + "\n"
                report += "# 🤖 AI Consultant Insights\n\n"
                report += gemini_analysis
            except Exception as e:
                print(f"Gemini analysis skipped: {str(e)}")
        
        # Prepare results
        results = {
            'report': report,
            'preprocessed_data': processed_df,
            'preprocessing_info': preprocessing_info,
            'ml_results': ml_results,
            'best_model': None,
            'X_train': X_train,
            'y_train': y_train,
            'X_test': X_test,
            'y_test': y_test
        }
        
        # Identify best model
        if ml_results:
            if preprocessing_info['problem_type'] == 'classification':
                best_model_name = max(ml_results.keys(), 
                                    key=lambda x: ml_results[x].get('metrics', {}).get('test_accuracy', 0) 
                                    if 'error' not in ml_results[x] else 0)
            else:
                best_model_name = max(ml_results.keys(), 
                                    key=lambda x: ml_results[x].get('metrics', {}).get('test_r2', 0) 
                                    if 'error' not in ml_results[x] else 0)
            
            if best_model_name in ml_results and 'error' not in ml_results[best_model_name]:
                results['best_model'] = {
                    'name': best_model_name,
                    'model': ml_results[best_model_name]['model'],
                    'metrics': ml_results[best_model_name]['metrics']
                }
        
        return results
        
    except Exception as e:
        error_msg = f"# ❌ ML Pipeline Error\n\n"
        error_msg += f"An error occurred during the ML pipeline execution:\n\n"
        error_msg += f"```\n{str(e)}\n```\n\n"
        error_msg += f"**Possible solutions:**\n"
        error_msg += f"1. Check if target column exists in the dataset\n"
        error_msg += f"2. Ensure dataset has sufficient rows and columns\n"
        error_msg += f"3. Verify data types are appropriate\n"
        error_msg += f"4. Try with a smaller dataset sample\n"
        
        return {
            'report': error_msg,
            'error': str(e)
        }

def generate_visualization(df, target_column):
    """Generate visualizations for the dataset."""
    try:
        plt.style.use('default')
        fig, axes = plt.subplots(4, 1, figsize=(6, 24))
        fig.patch.set_facecolor('#1e293b')

        # Plot 1: Target Distribution
        ax1 = axes[0]
        if target_column in df.columns:
            target_data = df[target_column]
            if target_data.dtype in ['object', 'category'] or target_data.nunique() < 10:
                # Categorical target
                counts = target_data.value_counts()
                colors = plt.cm.Set3(range(len(counts)))
                wedges, texts, autotexts = ax1.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                                                   colors=colors, startangle=90, textprops={'color': 'white'})
                ax1.set_title(f'Target Distribution: {target_column}', color='white', fontsize=14, pad=20)
            else:
                # Numerical target
                ax1.hist(target_data.dropna(), bins=30, color='#6366f1', edgecolor='white', alpha=0.7)
                ax1.set_title(f'Target Distribution: {target_column}', color='white', fontsize=14, pad=20)
                ax1.set_xlabel('Value', color='white')
                ax1.set_ylabel('Frequency', color='white')
        else:
            ax1.text(0.5, 0.5, 'Target column not found', ha='center', va='center', 
                    color='white', fontsize=12, transform=ax1.transAxes)
            ax1.set_title('Target Distribution', color='white', fontsize=14, pad=20)
        
        # Plot 2: Missing Values
        ax2 = axes[1]
        missing_values = df.isnull().sum()
        missing_values = missing_values[missing_values > 0]
        if len(missing_values) > 0:
            bars = ax2.bar(range(len(missing_values)), missing_values.values, color='#ef4444')
            ax2.set_title('Missing Values by Column', color='white', fontsize=14, pad=20)
            ax2.set_xlabel('Columns', color='white')
            ax2.set_ylabel('Missing Count', color='white')
            ax2.set_xticks(range(len(missing_values)))
            ax2.set_xticklabels(missing_values.index, rotation=45, ha='right', color='white')
            ax2.tick_params(colors='white')
        else:
            ax2.text(0.5, 0.5, 'No Missing Values Found', ha='center', va='center',
                    color='#10b981', fontsize=14, fontweight='bold', transform=ax2.transAxes)
            ax2.set_title('Missing Values Analysis', color='white', fontsize=14, pad=20)

        # Plot 3: Numeric Features Distribution
        ax3 = axes[2]
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        if len(numeric_cols) > 0:
            # Remove target if it's numeric
            if target_column in numeric_cols:
                numeric_cols.remove(target_column)

            if len(numeric_cols) > 0:
                # Plot first 3 numeric columns
                cols_to_plot = numeric_cols[:3]
                for col in cols_to_plot:
                    ax3.hist(df[col].dropna(), bins=30, alpha=0.6, label=col)
                ax3.set_title('Numeric Features Distribution', color='white', fontsize=14, pad=20)
                ax3.set_xlabel('Value', color='white')
                ax3.set_ylabel('Frequency', color='white')
                ax3.legend(facecolor='#1e293b', edgecolor='white', labelcolor='white')
            else:
                ax3.text(0.5, 0.5, 'No numeric features (excluding target)', ha='center', va='center',
                        color='white', fontsize=12, transform=ax3.transAxes)
                ax3.set_title('Numeric Features', color='white', fontsize=14, pad=20)
        else:
            ax3.text(0.5, 0.5, 'No numeric columns found', ha='center', va='center',
                    color='white', fontsize=12, transform=ax3.transAxes)
            ax3.set_title('Numeric Features', color='white', fontsize=14, pad=20)

        # Plot 4: Correlation Heatmap (if enough numeric columns)
        ax4 = axes[3]
        if len(numeric_cols) >= 2:
            correlation = df[numeric_cols].corr()
            im = ax4.imshow(correlation, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
            ax4.set_title('Feature Correlation Matrix', color='white', fontsize=14, pad=20)
            ax4.set_xticks(range(len(numeric_cols)))
            ax4.set_yticks(range(len(numeric_cols)))
            ax4.set_xticklabels(numeric_cols, rotation=45, ha='right', color='white', fontsize=8)
            ax4.set_yticklabels(numeric_cols, color='white', fontsize=8)
            plt.colorbar(im, ax=ax4).ax.tick_params(colors='white')
        else:
            ax4.text(0.5, 0.5, 'Insufficient numeric columns\nfor correlation matrix',
                    ha='center', va='center', color='white', fontsize=12, transform=ax4.transAxes)
            ax4.set_title('Correlation Matrix', color='white', fontsize=14, pad=20)
        
        # Style all axes
        for ax in axes.flat:
            ax.set_facecolor('#0f172a')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('white')
        
        plt.tight_layout()
        
        # Save to bytes
        img_bytes = BytesIO()
        plt.savefig(img_bytes, format='png', dpi=100, bbox_inches='tight', 
                   facecolor=fig.get_facecolor(), edgecolor='none')
        img_bytes.seek(0)
        plt.close(fig)
        
        return base64.b64encode(img_bytes.getvalue()).decode('utf-8')
        
    except Exception as e:
        print(f"Visualization error: {str(e)}")
        # Return a placeholder image or None
        return None

@app.route('/', methods=['GET', 'POST'])
def index():
    """Main page handler."""
    report = None
    data_preview = None
    visualization = None
    columns = []
    selected_file = None
    selected_target = None
    additional_params = ""
    
    # Check for uploaded file in session
    current_file_path = session.get('current_file_path')
    if current_file_path and os.path.exists(current_file_path):
        try:
            # Load the file
            if current_file_path.endswith('.csv'):
                df = pd.read_csv(current_file_path)
            else:
                df = pd.read_excel(current_file_path)
            
            # Get data preview (limit rows for display)
            data_preview = df.head(10).to_html(
                classes='table-auto w-full text-sm',
                index=False,
                border=0
            )
            columns = list(df.columns)
            selected_file = os.path.basename(current_file_path)
            
        except Exception as e:
            print(f"Error loading file: {str(e)}")
            session.pop('current_file_path', None)
    
    if request.method == 'POST':
        action = request.form.get('action', '')
        
        if action == 'upload':
            # Handle file upload
            if 'dataset' not in request.files:
                return jsonify({'error': 'No file uploaded'}), 400
            
            file = request.files['dataset']
            
            if file.filename == '':
                return jsonify({'error': 'No file selected'}), 400
            
            if not allowed_file(file.filename):
                return jsonify({'error': 'File type not allowed. Please upload CSV or Excel files.'}), 400
            
            try:
                # Save file
                filename = secure_filename(file.filename)
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)
                
                # Store file path in session
                session['current_file_path'] = file_path
                
                # Load file to get columns
                if filename.endswith('.csv'):
                    df = pd.read_csv(file_path)
                else:
                    df = pd.read_excel(file_path)
                
                # Limit file size for preview
                if df.shape[0] > 10000:
                    df = df.head(10000)  # Limit to 10k rows for preview
                
                return jsonify({
                    'success': True,
                    'filename': filename,
                    'columns': list(df.columns),
                    'shape': f"{df.shape[0]} rows, {df.shape[1]} columns",
                    'preview': df.head(5).to_dict(orient='records')
                })
                
            except Exception as e:
                return jsonify({'error': f'Error processing file: {str(e)}'}), 400
        
        elif action == 'visualize':
            # Handle visualization
            if 'current_file_path' not in session:
                return jsonify({'error': 'Please upload a file first'}), 400
            
            target = request.form.get('target', '')
            if not target:
                return jsonify({'error': 'Please select a target column'}), 400
            
            try:
                file_path = session['current_file_path']
                if file_path.endswith('.csv'):
                    df = pd.read_csv(file_path)
                else:
                    df = pd.read_excel(file_path)
                
                # Limit data for visualization
                if df.shape[0] > 10000:
                    df = df.sample(10000, random_state=42)
                
                # Generate visualization
                visualization = generate_visualization(df, target)
                
                if visualization:
                    return jsonify({
                        'success': True,
                        'visualization': visualization,
                        'message': 'Visualization generated successfully'
                    })
                else:
                    return jsonify({'error': 'Failed to generate visualization'}), 400
                    
            except Exception as e:
                return jsonify({'error': f'Error generating visualization: {str(e)}'}), 400
        
        elif action == 'analyze':
            # Handle full analysis
            if 'current_file_path' not in session:
                return jsonify({'error': 'Please upload a file first'}), 400
            
            target = request.form.get('target', '')
            notes = request.form.get('additional_params', '')
            
            if not target:
                return jsonify({'error': 'Please select a target column'}), 400
            
            try:
                file_path = session['current_file_path']
                if file_path.endswith('.csv'):
                    df = pd.read_csv(file_path)
                else:
                    df = pd.read_excel(file_path)
                
                # Limit data for analysis to prevent timeout
                if df.shape[0] > 5000:
                    df_sample = df.sample(5000, random_state=42)
                    print(f"Sampling 5000 rows from {df.shape[0]} total rows for analysis")
                else:
                    df_sample = df
                
                # Generate analysis report
                print("Generating analysis with Gemini AI...")
                report = analyze_with_gemini(df_sample, target, notes)
                print(f"Analysis generated: {len(report) if report else 0} characters")
                
                # Generate visualization
                visualization = generate_visualization(df_sample, target)
                
                return jsonify({
                    'success': True,
                    'report': report,
                    'visualization': visualization,
                    'message': 'Analysis completed successfully'
                })
                
            except Exception as e:
                print(f"Error during analysis: {str(e)}")
                return jsonify({'error': f'Error during analysis: {str(e)}'}), 400
        
        elif action == 'train':
            # Handle ML training
            if 'current_file_path' not in session:
                return jsonify({'error': 'Please upload a file first'}), 400
            
            target = request.form.get('target', '')
            notes = request.form.get('additional_params', '')
            
            if not target:
                return jsonify({'error': 'Please select a target column'}), 400
            
            try:
                file_path = session['current_file_path']
                if file_path.endswith('.csv'):
                    df = pd.read_csv(file_path)
                else:
                    df = pd.read_excel(file_path)
                
                # Limit data for training to prevent timeout
                if df.shape[0] > 10000:
                    df_sample = df.sample(10000, random_state=42)
                    print(f"Sampling 10000 rows from {df.shape[0]} total rows for training")
                else:
                    df_sample = df
                
                # Execute ML pipeline
                print("Starting ML pipeline...")
                results = perform_full_ml_pipeline(df_sample, target, notes)
                
                # Store results in session
                session['ml_results'] = {
                    'report': results['report'],
                    'target': target,
                    'has_preprocessed_data': 'preprocessed_data' in results
                }
                
                # Save preprocessed data if available
                if 'preprocessed_data' in results:
                    preprocessed_filename = f"preprocessed_{os.path.basename(file_path)}"
                    preprocessed_path = os.path.join(app.config['PREPROCESSED_FOLDER'], preprocessed_filename)
                    results['preprocessed_data'].to_csv(preprocessed_path, index=False)
                    session['preprocessed_file'] = preprocessed_path
                
                # Save best model if available
                if 'best_model' in results and results['best_model']:
                    model_filename = f"best_model_{target}_{results['best_model']['name'].replace(' ', '_').lower()}.pkl"
                    model_path = os.path.join(app.config['MODEL_FOLDER'], model_filename)
                    with open(model_path, 'wb') as f:
                        pickle.dump(results['best_model']['model'], f)
                    session['model_file'] = model_path
                
                return jsonify({
                    'success': True,
                    'report': results['report'],
                    'has_preprocessed_data': 'preprocessed_data' in results,
                    'has_model': 'best_model' in results and results['best_model'] is not None,
                    'message': 'ML pipeline completed successfully!'
                })
                    
            except Exception as e:
                print(f"Error during training: {str(e)}")
                return jsonify({'error': f'Error during training: {str(e)}'}), 400
        
        elif action == 'clear':
            # Clear session and uploaded files
            if 'current_file_path' in session:
                file_path = session['current_file_path']
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                    except:
                        pass
                session.pop('current_file_path', None)
            
            # Clear ML results
            if 'preprocessed_file' in session:
                file_path = session['preprocessed_file']
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                    except:
                        pass
                session.pop('preprocessed_file', None)
            
            if 'model_file' in session:
                file_path = session['model_file']
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                    except:
                        pass
                session.pop('model_file', None)
            
            session.pop('ml_results', None)
            
            return jsonify({'success': True, 'message': 'Session cleared'})
    
    return render_template('index.html',
                         report=report,
                         data_preview=data_preview,
                         visualization=visualization,
                         columns=columns,
                         selected_file=selected_file,
                         selected_target=selected_target,
                         additional_params=additional_params)

@app.route('/api/columns', methods=['POST'])
def get_columns():
    """API endpoint to get columns from uploaded file."""
    if 'dataset' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['dataset']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)
        
        # Limit preview size
        if df.shape[0] > 10000:
            df = df.head(10000)
        
        return jsonify({
            'success': True,
            'columns': list(df.columns),
            'shape': f"{df.shape[0]} rows, {df.shape[1]} columns",
            'sample': df.head(5).to_dict(orient='records')
        })
        
    except Exception as e:
        return jsonify({'error': f'Error reading file: {str(e)}'}), 400

@app.route('/export', methods=['POST'])
def export_report():
    """Export the report in various formats."""
    report = request.form.get('report', '')
    format_type = request.form.get('format', 'md').lower()
    export_type = request.form.get('export_type', 'report')  # report, preprocessed, model

    if export_type == 'preprocessed':
        return download_preprocessed()
    elif export_type == 'model':
        return download_model()
    
    if not report:
        return "No report to export", 400

    if format_type == 'md':
        # Create a markdown file
        response = BytesIO()
        response.write(report.encode('utf-8'))
        response.seek(0)

        return send_file(
            response,
            as_attachment=True,
            download_name='ml_training_report.md',
            mimetype='text/markdown'
        )

    elif format_type == 'pdf':
        # Create a PDF document using FPDF
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=16, style='B')
        pdf.cell(200, 10, txt="ML Training Report", ln=True, align='C')
        pdf.ln(10)

        pdf.set_font("Arial", size=12)

        # Split report into lines and process
        lines = report.split('\n')

        for line in lines:
            line = line.strip()
            if line.startswith('# '):
                # Main heading
                pdf.set_font("Arial", size=14, style='B')
                pdf.cell(200, 10, txt=line[2:], ln=True)
                pdf.set_font("Arial", size=12)
                pdf.ln(5)
            elif line.startswith('## '):
                # Sub heading
                pdf.set_font("Arial", size=13, style='B')
                pdf.cell(200, 10, txt=line[3:], ln=True)
                pdf.set_font("Arial", size=12)
                pdf.ln(3)
            elif line.startswith('### '):
                # Sub-sub heading
                pdf.set_font("Arial", size=12, style='B')
                pdf.cell(200, 10, txt=line[4:], ln=True)
                pdf.set_font("Arial", size=12)
                pdf.ln(3)
            elif line.startswith('- ') or line.startswith('* '):
                # Bullet point
                pdf.cell(200, 10, txt='• ' + line[2:], ln=True)
            elif line.startswith('1. ') or line.startswith('2. ') or line.startswith('3. ') or line.startswith('4. ') or line.startswith('5. '):
                # Numbered list
                pdf.cell(200, 10, txt=line, ln=True)
            elif line == '':
                # Empty line
                pdf.ln(5)
            else:
                # Regular text - handle long lines
                if len(line) > 80:
                    # Split long lines
                    words = line.split()
                    current_line = ""
                    for word in words:
                        if len(current_line + " " + word) < 80:
                            current_line += " " + word if current_line else word
                        else:
                            if current_line:
                                pdf.cell(200, 10, txt=current_line, ln=True)
                            current_line = word
                    if current_line:
                        pdf.cell(200, 10, txt=current_line, ln=True)
                else:
                    pdf.cell(200, 10, txt=line, ln=True)

        # Save to BytesIO
        response = BytesIO()
        pdf.output(response)
        response.seek(0)

        return send_file(
            response,
            as_attachment=True,
            download_name='ml_training_report.pdf',
            mimetype='application/pdf'
        )

    else:
        return "Unsupported format", 400

@app.route('/download/preprocessed', methods=['GET'])
def download_preprocessed():
    """Download preprocessed data."""
    if 'preprocessed_file' not in session:
        return jsonify({'error': 'No preprocessed data available'}), 404
    
    file_path = session['preprocessed_file']
    if not os.path.exists(file_path):
        return jsonify({'error': 'Preprocessed file not found'}), 404
    
    return send_file(
        file_path,
        as_attachment=True,
        download_name=os.path.basename(file_path),
        mimetype='text/csv'
    )

@app.route('/download/model', methods=['GET'])
def download_model():
    """Download trained model."""
    if 'model_file' not in session:
        return jsonify({'error': 'No trained model available'}), 404
    
    file_path = session['model_file']
    if not os.path.exists(file_path):
        return jsonify({'error': 'Model file not found'}), 404
    
    return send_file(
        file_path,
        as_attachment=True,
        download_name=os.path.basename(file_path),
        mimetype='application/octet-stream'
    )

@app.route('/test_api', methods=['GET'])
def test_api():
    """Test the Gemini API connection."""
    try:
        # Test with a simple prompt
        response = client.models.generate_content(
            model="models/gemini-2.5-flash",
            contents="Say 'API is working' in 5 words or less."
        )

        return jsonify({
            'success': True,
            'message': 'API is working correctly!',
            'response': response.text,
            'api_key_set': bool(API_KEY)
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'api_key_set': bool(API_KEY),
            'available_models': ['gemini-1.5-flash', 'gemini-1.0-pro']
        })

@app.route('/list_models', methods=['GET'])
def list_models():
    """List available Gemini models."""
    try:
        models = client.list_models()
        model_list = []
        for model in models:
            model_list.append({
                'name': model.name,
                'display_name': model.display_name,
                'description': model.description,
                'supported_methods': model.supported_generation_methods
            })
        
        return jsonify({
            'success': True,
            'models': model_list
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/health')
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'api_configured': bool(API_KEY),
        'upload_folder': app.config['UPLOAD_FOLDER'],
        'flask_version': '3.0.0',
        'pandas_version': pd.__version__
    })

if __name__ == '__main__':
    print("=" * 60)
    print("ML Consultant AI - Complete ML Pipeline")
    print("=" * 60)
    print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"Model folder: {app.config['MODEL_FOLDER']}")
    print(f"Preprocessed folder: {app.config['PREPROCESSED_FOLDER']}")
    print(f"API Key configured: {'Yes' if API_KEY else 'No'}")
    
    if not API_KEY:
        print("\nWARNING: GEMINI_API_KEY not found!")
        print("Please create a .env file with your API key.")
        print("Example: GEMINI_API_KEY=your_key_here")
        print("\nGet your API key from: https://makersuite.google.com/app/apikey")
    
    print("\n" + "=" * 60)
    print("Server starting on http://localhost:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)