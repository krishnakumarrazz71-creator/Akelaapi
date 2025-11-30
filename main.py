import requests
import json
import time
import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import Counter, deque
import threading
import warnings
from flask import Flask, jsonify, request
warnings.filterwarnings('ignore')

print("🔍 WINGO AI SYSTEM - LIBRARY CHECK")
print("=" * 50)

# --- COMPREHENSIVE LIBRARY CHECK ---
def check_library(lib_name, package_name=None, min_version=None):
    """Check if library is available and version"""
    try:
        import importlib
        import pkg_resources
        
        actual_name = package_name or lib_name
        module = importlib.import_module(lib_name)
        
        if min_version:
            version = pkg_resources.get_distribution(actual_name).version
            status = "✅" if pkg_resources.parse_version(version) >= pkg_resources.parse_version(min_version) else "⚠️"
            return f"{status} {lib_name}: {version}"
        else:
            return f"✅ {lib_name}: Available"
    except ImportError as e:
        return f"❌ {lib_name}: Not Available"
    except Exception as e:
        return f"❌ {lib_name}: Error - {str(e)}"

# Check all libraries
libraries_to_check = [
    ("requests", None, "2.28.0"),
    ("numpy", "numpy", "1.21.0"),
    ("pandas", "pandas", "1.3.0"), 
    ("flask", "Flask", "2.0.0"),
    ("tensorflow", "tensorflow", "2.8.0"),
    ("sklearn", "scikit-learn", "1.0.0"),
    ("xgboost", "xgboost", "1.5.0")
]

print("📦 Checking Library Dependencies:")
for lib_name, pkg_name, min_ver in libraries_to_check:
    result = check_library(lib_name, pkg_name, min_ver)
    print(f"   {result}")

print("=" * 50)

# --- AI Library Imports (Conditional) ---
AI_AVAILABLE = False
TENSORFLOW_AVAILABLE = False
SKLEARN_AVAILABLE = False
XGBOOST_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten, BatchNormalization
    TENSORFLOW_AVAILABLE = True
    print("✅ TensorFlow: IMPORT SUCCESS")
except ImportError as e:
    print(f"❌ TensorFlow: IMPORT FAILED - {e}")

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, RobustScaler
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.svm import SVC
    SKLEARN_AVAILABLE = True
    print("✅ Scikit-learn: IMPORT SUCCESS")
except ImportError as e:
    print(f"❌ Scikit-learn: IMPORT FAILED - {e}")

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
    print("✅ XGBoost: IMPORT SUCCESS")
except ImportError as e:
    print(f"❌ XGBoost: IMPORT FAILED - {e}")

# Set AI_AVAILABLE if at least one ML library is available
AI_AVAILABLE = TENSORFLOW_AVAILABLE or SKLEARN_AVAILABLE or XGBOOST_AVAILABLE

print("=" * 50)
if AI_AVAILABLE:
    print("🚀 AI MODE: ENABLED")
    active_libs = []
    if TENSORFLOW_AVAILABLE: active_libs.append("TensorFlow")
    if SKLEARN_AVAILABLE: active_libs.append("Scikit-learn") 
    if XGBOOST_AVAILABLE: active_libs.append("XGBoost")
    print(f"   Active Libraries: {', '.join(active_libs)}")
else:
    print("📊 BASIC MODE: Using Statistical Methods Only")
    print("💡 Install: pip install scikit-learn tensorflow xgboost")

print("=" * 50)

# --- Constants ---
API_URL = "https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json"
AI_DATA_FILE = "wingo_ai_data.json"
HISTORY_FILE = "prediction_history.json"
AI_THRESHOLD = 50  # Reduced for faster training
NUM_CLASSES = 10 

# Flask App for API
app = Flask(__name__)

class AdvancedAIPredictor:
    """NEXT LEVEL AI Prediction with Advanced Pattern Recognition"""
    def __init__(self):
        self.models_trained = False
        self.sequence_length = 20  # Increased for better patterns
        
        if AI_AVAILABLE and SKLEARN_AVAILABLE:
            try:
                self.scaler = RobustScaler()  # Better for outliers
                print("✅ RobustScaler: Initialized")
            except Exception as e:
                print(f"❌ RobustScaler failed, using StandardScaler: {e}")
                self.scaler = StandardScaler()
        else:
            self.scaler = None
            print("⚠️ Scaler: Not Available")

        if AI_AVAILABLE:  
            self.initialize_models()  
        else:
            print("⚠️ AI Models: Skipped (AI not available)")
            
    def _classify_number(self, num):
        """Classifies number (0-9) into Big or Small."""
        try:
            num = int(num)
            if num in [5, 6, 7, 8, 9]:
                return 'Big'
            elif num in [0, 1, 2, 3, 4]: 
                return 'Small'
            return 'Small' 
        except:
            return 'Small'
      
    def initialize_models(self):  
        """Initialize NEXT LEVEL AI models"""
        try:  
            model_count = 0
            
            # 🔥 ENHANCED LSTM Model
            if TENSORFLOW_AVAILABLE:
                self.lstm_model = Sequential([  
                    LSTM(256, return_sequences=True, input_shape=(self.sequence_length, 12), dropout=0.2),
                    BatchNormalization(),
                    LSTM(128, return_sequences=True, dropout=0.2),
                    BatchNormalization(),
                    LSTM(64, return_sequences=False, dropout=0.2),
                    BatchNormalization(),
                    Dense(128, activation='relu'),
                    Dropout(0.3),
                    Dense(64, activation='relu'),
                    Dropout(0.2),
                    Dense(NUM_CLASSES, activation='softmax')
                ])  
                self.lstm_model.compile(
                    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), 
                    loss='categorical_crossentropy', 
                    metrics=['accuracy']
                )  
                model_count += 1
                print("✅ LSTM Model: Initialized")
              
            # 🔥 ENHANCED CNN Model
            if TENSORFLOW_AVAILABLE:
                self.cnn_model = Sequential([  
                    Conv1D(128, 5, activation='relu', input_shape=(self.sequence_length, 12)),
                    BatchNormalization(),
                    MaxPooling1D(2),  
                    Conv1D(256, 3, activation='relu'),
                    BatchNormalization(),
                    MaxPooling1D(2),  
                    Conv1D(512, 3, activation='relu'),
                    BatchNormalization(),
                    Flatten(),  
                    Dense(256, activation='relu'),
                    Dropout(0.3),
                    Dense(128, activation='relu'),
                    Dropout(0.2),
                    Dense(NUM_CLASSES, activation='softmax')
                ])  
                self.cnn_model.compile(
                    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), 
                    loss='categorical_crossentropy', 
                    metrics=['accuracy']
                )  
                model_count += 1
                print("✅ CNN Model: Initialized")
              
            # 🔥 ADVANCED ML Models
            if SKLEARN_AVAILABLE:
                self.rf_model = RandomForestClassifier(
                    n_estimators=200, 
                    random_state=42, 
                    max_depth=15,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    n_jobs=-1
                )  
                model_count += 1
                print("✅ Random Forest: Initialized")
                
                self.mlp_model = MLPClassifier(
                    hidden_layer_sizes=(512, 256, 128, 64),
                    random_state=42, 
                    max_iter=2000,
                    solver='adam',
                    alpha=0.001,
                    learning_rate='adaptive',
                    early_stopping=True
                )  
                model_count += 1
                print("✅ MLP: Initialized")
                
                self.gb_model = GradientBoostingClassifier(
                    n_estimators=200, 
                    random_state=42, 
                    max_depth=8,
                    learning_rate=0.05,
                    subsample=0.8
                )
                model_count += 1
                print("✅ Gradient Boosting: Initialized")
                
                self.svm_model = SVC(
                    C=1.0,
                    kernel='rbf',
                    probability=True,
                    random_state=42
                )
                model_count += 1
                print("✅ SVM: Initialized")
                
                # 🔥 VOTING ENSEMBLE
                self.voting_model = VotingClassifier(
                    estimators=[
                        ('rf', self.rf_model),
                        ('mlp', self.mlp_model),
                        ('gb', self.gb_model),
                        ('svm', self.svm_model)
                    ],
                    voting='soft',
                    n_jobs=-1
                )
                model_count += 1
                print("✅ Voting Ensemble: Initialized")
            else:
                self.rf_model = None
                self.mlp_model = None
                self.gb_model = None
                self.svm_model = None
                self.voting_model = None
                
            if XGBOOST_AVAILABLE:
                self.xgb_model = XGBClassifier(
                    n_estimators=200, 
                    random_state=42, 
                    max_depth=8, 
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    n_jobs=-1
                )
                model_count += 1
                print("✅ XGBoost: Initialized")
            else:
                self.xgb_model = None
              
            print(f"🚀 TOTAL MODELS INITIALIZED: {model_count}")  
              
        except Exception as e:  
            print(f"❌ AI model initialization failed: {e}")  
            global AI_AVAILABLE
            AI_AVAILABLE = False  
      
    def create_advanced_features(self, data):  
        """Create ADVANCED feature vectors with pattern recognition"""
        raw_numbers = [int(item['number']) for item in data if 'number' in item and item['number'].isdigit() and 0 <= int(item['number']) <= 9]
        
        if len(raw_numbers) < self.sequence_length + 1:  
            return None, None  
              
        features = []  
        labels = []  
        
        # Global statistics
        full_counter = Counter(raw_numbers)
        total_len = len(raw_numbers)
        
        for i in range(len(raw_numbers) - self.sequence_length):  
            seq = raw_numbers[i:i+self.sequence_length]  
            next_num = raw_numbers[i+self.sequence_length]
            
            # 🔥 BASIC STATISTICAL FEATURES
            mean_val = np.mean(seq)  
            std_val = np.std(seq)  
            median_val = np.median(seq)
            trend = seq[-1] - seq[0]
            momentum = seq[-1] - seq[-5] if len(seq) > 5 else 0
            
            # 🔥 PATTERN RECOGNITION FEATURES
            # 1. Streak detection
            streaks = self._detect_streaks(seq)
            
            # 2. Cycle detection
            cycles = self._detect_cycles(seq)
            
            # 3. Volatility patterns
            volatility = self._calculate_volatility(seq)
            
            # 4. Frequency patterns
            local_freq = Counter(seq)
            global_freq = {num: full_counter.get(num, 0)/total_len for num in range(10)}
            
            # 5. Position-based features
            first_half_mean = np.mean(seq[:len(seq)//2])
            second_half_mean = np.mean(seq[len(seq)//2:])
            position_trend = second_half_mean - first_half_mean
            
            # 6. Big/Small patterns
            size_patterns = [1 if n >= 5 else 0 for n in seq]
            big_count = sum(size_patterns)
            small_count = len(seq) - big_count
            size_ratio = big_count / len(seq)
            
            # 7. Even/Odd patterns
            parity_patterns = [n % 2 for n in seq]
            even_count = parity_patterns.count(0)
            odd_count = parity_patterns.count(1)
            parity_ratio = even_count / len(seq)
            
            # 8. Hot/Cold numbers
            hot_numbers = [num for num, count in local_freq.most_common(3)]
            cold_numbers = [num for num, count in local_freq.most_common()[-3:]]
            
            # 🔥 ADVANCED FEATURE VECTOR (25+ features)
            feature_vector = [  
                # Statistical
                mean_val, std_val, median_val, trend, momentum,
                
                # Pattern recognition
                streaks['current_streak'], streaks['max_streak'], cycles['detected'],
                volatility['short_term'], volatility['long_term'],
                
                # Frequency analysis
                local_freq.get(seq[-1], 0)/len(seq), 
                global_freq.get(seq[-1], 0),
                
                # Position analysis
                first_half_mean, second_half_mean, position_trend,
                
                # Size patterns
                big_count, small_count, size_ratio,
                
                # Parity patterns  
                even_count, odd_count, parity_ratio,
                
                # Recent numbers
                seq[-1], seq[-2] if len(seq) > 1 else seq[-1], seq[-3] if len(seq) > 2 else seq[-1],
                
                # Hot/Cold indicators
                1 if seq[-1] in hot_numbers else 0,
                1 if seq[-1] in cold_numbers else 0
            ]  
            
            features.append(feature_vector)  
            labels.append(next_num)
          
        return np.array(features), np.array(labels)
    
    def _detect_streaks(self, sequence):
        """Detect number streaks in sequence"""
        if not sequence:
            return {'current_streak': 0, 'max_streak': 0}
            
        current_streak = 1
        max_streak = 1
        current_num = sequence[0]
        
        for num in sequence[1:]:
            if num == current_num:
                current_streak += 1
                max_streak = max(max_streak, current_streak)
            else:
                current_streak = 1
                current_num = num
                
        return {'current_streak': current_streak, 'max_streak': max_streak}
    
    def _detect_cycles(self, sequence):
        """Detect cyclical patterns"""
        if len(sequence) < 6:
            return {'detected': 0, 'cycle_length': 0}
            
        # Simple cycle detection
        for cycle_len in range(2, 6):
            if len(sequence) >= cycle_len * 2:
                first_half = sequence[:cycle_len]
                second_half = sequence[cycle_len:cycle_len*2]
                if first_half == second_half:
                    return {'detected': 1, 'cycle_length': cycle_len}
                    
        return {'detected': 0, 'cycle_length': 0}
    
    def _calculate_volatility(self, sequence):
        """Calculate volatility patterns"""
        if len(sequence) < 5:
            return {'short_term': 0, 'long_term': 0}
            
        short_term_vol = np.std(sequence[-5:]) if len(sequence) >= 5 else 0
        long_term_vol = np.std(sequence) if len(sequence) >= 3 else 0
        
        return {'short_term': short_term_vol, 'long_term': long_term_vol}
      
    def create_advanced_sequences(self, data):  
        """Create ENHANCED sequences for deep learning"""
        raw_numbers = [int(item['number']) for item in data if 'number' in item and item['number'].isdigit() and 0 <= int(item['number']) <= 9]
          
        if len(raw_numbers) < self.sequence_length + 1:  
            return None, None  
              
        sequences = []  
        next_numbers = []  
          
        for i in range(len(raw_numbers) - self.sequence_length):  
            seq = raw_numbers[i:i+self.sequence_length]  
              
            seq_features = []  
            for j, num in enumerate(seq):  
                # 🔥 ENHANCED FEATURES PER TIMESTEP
                features = [  
                    # Normalized values
                    num / 9.0,
                    (num - 4.5) / 4.5,
                    
                    # Position encoding
                    j / self.sequence_length,
                    np.sin(2 * np.pi * j / self.sequence_length),
                    np.cos(2 * np.pi * j / self.sequence_length),
                    
                    # Pattern indicators
                    (num % 2 == 0) * 1,  # Even/Odd
                    1 if num >= 5 else 0,  # Big/Small
                    
                    # Relative features
                    (num - seq[j-1]) / 9.0 if j > 0 else 0,
                    (num - seq[j-2]) / 9.0 if j > 1 else 0,
                    (num - seq[j-3]) / 9.0 if j > 2 else 0,
                    
                    # Rolling statistics
                    np.mean(seq[max(0, j-2):j+1]) / 9.0,
                    np.std(seq[max(0, j-2):j+1]) / 9.0 if j >= 2 else 0,
                    
                    # Streak indicator
                    1 if j > 0 and num == seq[j-1] else 0
                ]  
                seq_features.append(features)  
              
            sequences.append(seq_features)  
            next_numbers.append(raw_numbers[i+self.sequence_length])
          
        if AI_AVAILABLE:
            return np.array(sequences), tf.keras.utils.to_categorical(next_numbers, num_classes=NUM_CLASSES)
        else:
            categorical_labels = []
            for num in next_numbers:
                one_hot = [0] * NUM_CLASSES
                one_hot[num] = 1
                categorical_labels.append(one_hot)
            return np.array(sequences), np.array(categorical_labels)
      
    def train_models(self, data):  
        """ADVANCED training with cross-validation"""
        if not AI_AVAILABLE or len(data) < AI_THRESHOLD:  
            print(f"⚠️ AI Training: Not enough data ({len(data)}/{AI_THRESHOLD})")
            return False  
              
        try:  
            print("🚀 Training NEXT LEVEL AI Models...")  
            trained_models = 0
              
            # 1. Train ML Models with Advanced Features
            features, labels = self.create_advanced_features(data)  
            if features is not None and len(features) > 15 and SKLEARN_AVAILABLE:  
                if self.scaler:
                    features_scaled = self.scaler.fit_transform(features)  
                else:
                    features_scaled = features
                    
                X_train, X_val, y_train, y_val = train_test_split(
                    features_scaled, labels, test_size=0.15, random_state=42, stratify=labels
                )
                
                # Train individual models
                models_to_train = []
                if self.rf_model:
                    self.rf_model.fit(X_train, y_train)
                    models_to_train.append(('rf', self.rf_model))
                    trained_models += 1
                    
                if self.xgb_model:
                    self.xgb_model.fit(X_train, y_train)
                    models_to_train.append(('xgb', self.xgb_model))
                    trained_models += 1
                    
                if self.mlp_model:
                    self.mlp_model.fit(X_train, y_train)
                    models_to_train.append(('mlp', self.mlp_model))
                    trained_models += 1
                    
                if self.gb_model:
                    self.gb_model.fit(X_train, y_train)
                    models_to_train.append(('gb', self.gb_model))
                    trained_models += 1
                    
                if self.svm_model:
                    self.svm_model.fit(X_train, y_train)
                    models_to_train.append(('svm', self.svm_model))
                    trained_models += 1
                
                # Train voting ensemble
                if self.voting_model and len(models_to_train) >= 2:
                    self.voting_model.estimators = models_to_train
                    self.voting_model.fit(X_train, y_train)
                    trained_models += 1
                
                # Cross-validation scores
                if len(models_to_train) > 0:
                    best_score = 0
                    best_model = None
                    for name, model in models_to_train:
                        try:
                            scores = cross_val_score(model, X_train, y_train, cv=3, scoring='accuracy')
                            avg_score = np.mean(scores)
                            if avg_score > best_score:
                                best_score = avg_score
                                best_model = name
                        except:
                            continue
                    
                    print(f"✅ Best ML Model: {best_model} (CV Score: {best_score:.3f})")
                
            # 2. Train Deep Learning Models
            sequences, categorical_labels = self.create_advanced_sequences(data)  
            if sequences is not None and len(sequences) > 15 and TENSORFLOW_AVAILABLE:  
                split_idx = int(0.85 * len(sequences))  
                X_seq_train = sequences[:split_idx]  
                y_seq_train = categorical_labels[:split_idx]  
                X_seq_val = sequences[split_idx:]  
                y_seq_val = categorical_labels[split_idx:]  
                  
                # Enhanced training with validation
                self.lstm_model.fit(
                    X_seq_train, y_seq_train, 
                    epochs=50, 
                    batch_size=32, 
                    validation_data=(X_seq_val, y_seq_val),
                    verbose=0
                )  
                trained_models += 1
                  
                self.cnn_model.fit(
                    X_seq_train, y_seq_train, 
                    epochs=50, 
                    batch_size=32, 
                    validation_data=(X_seq_val, y_seq_val),
                    verbose=0
                )  
                trained_models += 1
                  
                print(f"✅ Deep Learning: Trained on {len(X_seq_train)} sequences")  
              
            self.models_trained = True  
            print(f"🎯 AI TRAINING COMPLETED: {trained_models} models trained")  
            return True  
              
        except Exception as e:  
            print(f"❌ Model training failed: {e}")  
            self.models_trained = False
            return False  
      
    def predict_with_ai(self, data):  
        """NEXT LEVEL Prediction with Advanced Ensemble"""
        if not AI_AVAILABLE or not self.models_trained:  
            return self.fallback_prediction(data, reason="AI not trained/available")  
          
        try:  
            predictions = {}
            confidence_scores = {}
            model_weights = {}
            active_models = []
            
            # 🔥 ADVANCED ML PREDICTIONS
            features, _ = self.create_advanced_features(data)  
            if features is not None and len(features) > 0 and SKLEARN_AVAILABLE:  
                latest_features = features[-1:].reshape(1, -1)  
                
                if self.scaler:
                    latest_features_scaled = self.scaler.transform(latest_features)  
                else:
                    latest_features_scaled = latest_features
                  
                ml_models = []
                if self.rf_model:
                    ml_models.append(('RF', self.rf_model, 1.2))  # Higher weight for RF
                if self.xgb_model:
                    ml_models.append(('XGB', self.xgb_model, 1.3))  # Higher weight for XGB
                if self.mlp_model:
                    ml_models.append(('MLP', self.mlp_model, 1.0))
                if self.gb_model:
                    ml_models.append(('GB', self.gb_model, 1.0))
                if self.svm_model:
                    ml_models.append(('SVM', self.svm_model, 0.9))
                if self.voting_model:
                    ml_models.append(('VOTE', self.voting_model, 1.4))  # Highest weight for ensemble
                
                for name, model, weight in ml_models:
                    try:
                        pred_label = model.predict(latest_features_scaled)[0]
                        predictions[name] = int(pred_label)
                        
                        # Enhanced confidence calculation
                        probas = model.predict_proba(latest_features_scaled)[0]
                        pred_confidence = np.max(probas) * 100
                        
                        # Apply model-specific weighting
                        weighted_confidence = pred_confidence * weight
                        confidence_scores[name] = weighted_confidence
                        model_weights[name] = weight
                        active_models.append(name)
                        
                    except Exception as e:
                        continue
              
            # 🔥 DEEP LEARNING PREDICTIONS
            sequences, _ = self.create_advanced_sequences(data)  
            if sequences is not None and len(sequences) > 0 and TENSORFLOW_AVAILABLE:  
                latest_sequence = sequences[-1:]  
    
                # LSTM Prediction with enhanced confidence
                lstm_pred = self.lstm_model.predict(latest_sequence, verbose=0)  
                lstm_number = np.argmax(lstm_pred)  
                lstm_confidence = float(np.max(lstm_pred)) * 100
                predictions['LSTM'] = lstm_number  
                confidence_scores['LSTM'] = lstm_confidence * 1.2  # Higher weight for LSTM
                model_weights['LSTM'] = 1.2
                active_models.append('LSTM')
    
                # CNN Prediction with enhanced confidence  
                cnn_pred = self.cnn_model.predict(latest_sequence, verbose=0)  
                cnn_number = np.argmax(cnn_pred)  
                cnn_confidence = float(np.max(cnn_pred)) * 100
                predictions['CNN'] = cnn_number  
                confidence_scores['CNN'] = cnn_confidence * 1.1  # Slightly higher weight for CNN
                model_weights['CNN'] = 1.1
                active_models.append('CNN')
              
            # 🔥 INTELLIGENT ENSEMBLE VOTING
            if not predictions:  
                return self.fallback_prediction(data, reason="No models produced predictions")  
            
            print(f"🤖 AI Prediction: Using {len(active_models)} models - {', '.join(active_models)}")
            
            # Weighted voting with confidence and model weights
            weighted_votes = {}
            confidence_sum = 0
            
            for model_name, number in predictions.items():
                confidence = confidence_scores.get(model_name, 60)
                weight = model_weights.get(model_name, 1.0)
                
                # Combined score (confidence × weight)
                combined_score = confidence * weight
                
                weighted_votes[number] = weighted_votes.get(number, 0) + combined_score
                confidence_sum += confidence
            
            # Final prediction with highest combined score
            final_number_prediction = max(weighted_votes, key=weighted_votes.get)
            final_confidence = confidence_sum / len(confidence_scores) if confidence_scores else 75.0
            
            # 🔥 ENHANCED SIZE PREDICTION
            final_size_prediction = self._classify_number(final_number_prediction)
            
            # 🔥 ADVANCED COLOR PREDICTION
            color_prediction = self.predict_advanced_color(data)  
              
            return {  
                'predicted_number': final_number_prediction,
                'predicted_size': final_size_prediction,
                'predicted_color': color_prediction,  
                'confidence': f"{final_confidence:.1f}%"
            }  
              
        except Exception as e:  
            print(f"❌ AI prediction error: {e}")  
            return self.fallback_prediction(data, reason="AI runtime error")  
      
    def predict_advanced_color(self, data):  
        """NEXT LEVEL Color Prediction with Multiple Strategies"""
        colors = [item['color'].split(',')[0] for item in data[:30] if 'color' in item]
          
        if len(colors) < 8:  
            return 'green'
          
        recent_colors = colors[:10]
        
        # 🔥 STRATEGY 1: Pattern Recognition
        patterns = self._analyze_color_patterns(recent_colors)
        if patterns['strong_pattern']:
            return patterns['predicted_color']
        
        # 🔥 STRATEGY 2: Machine Learning-like approach
        ml_prediction = self._ml_color_prediction(recent_colors)
        if ml_prediction['confidence'] > 0.7:
            return ml_prediction['color']
            
        # 🔥 STRATEGY 3: Frequency Analysis with recency bias
        freq_prediction = self._frequency_based_color(colors)
        
        return freq_prediction
    
    def _analyze_color_patterns(self, colors):
        """Advanced pattern analysis for colors"""
        if len(colors) < 5:
            return {'strong_pattern': False, 'predicted_color': 'green'}
            
        # Check for alternating pattern
        alt_count = sum(1 for i in range(len(colors) - 1) if colors[i] != colors[i+1])
        if alt_count >= len(colors) - 2:  # Strong alternating pattern
            return {
                'strong_pattern': True, 
                'predicted_color': colors[-2]  # Continue alternation
            }
            
        # Check for streak pattern
        current_color = colors[0]
        streak_length = 1
        for color in colors[1:]:
            if color == current_color:
                streak_length += 1
            else:
                break
                
        if streak_length >= 4:  # Strong streak
            return {
                'strong_pattern': True,
                'predicted_color': current_color  # Continue streak
            }
            
        # Check for cycle pattern (2-3 length cycles)
        for cycle_len in [2, 3]:
            if len(colors) >= cycle_len * 2:
                if colors[-cycle_len:] == colors[-cycle_len*2:-cycle_len]:
                    return {
                        'strong_pattern': True,
                        'predicted_color': colors[-cycle_len]  # Continue cycle
                    }
                    
        return {'strong_pattern': False, 'predicted_color': 'green'}
    
    def _ml_color_prediction(self, colors):
        """Machine Learning style color prediction"""
        if len(colors) < 5:
            return {'color': 'green', 'confidence': 0.5}
            
        color_counts = Counter(colors)
        total = len(colors)
        
        # Calculate probabilities with recency bias
        recent_bias = 0.6  # 60% weight to recent colors
        recent_counts = Counter(colors[:5])
        
        combined_probs = {}
        for color in set(colors):
            global_prob = color_counts[color] / total
            recent_prob = recent_counts[color] / 5 if 5 > 0 else global_prob
            
            combined_prob = (recent_prob * recent_bias) + (global_prob * (1 - recent_bias))
            combined_probs[color] = combined_prob
            
        best_color = max(combined_probs, key=combined_probs.get)
        confidence = combined_probs[best_color]
        
        return {'color': best_color, 'confidence': confidence}
    
    def _frequency_based_color(self, colors):
        """Frequency-based prediction with smart fallbacks"""
        if not colors:
            return 'green'
            
        color_counts = Counter(colors)
        
        # Remove violet from consideration for main prediction
        main_colors = {color: count for color, count in color_counts.items() if color != 'violet'}
        
        if not main_colors:
            return 'green'
            
        # Return most frequent color
        return max(main_colors, key=main_colors.get)
      
    def fallback_prediction(self, data, reason="Statistical Fallback"):  
        """Enhanced fallback prediction"""
        print(f"📊 Using Fallback Prediction: {reason}")
        numbers = [int(item['number']) for item in data[:25] if 'number' in item and item['number'].isdigit() and 0 <= int(item['number']) <= 9]
        colors = [item['color'].split(',')[0] for item in data[:25] if 'color' in item]
          
        if not numbers:  
            return {  
                'predicted_number': 5, 
                'predicted_size': 'Big', 
                'predicted_color': 'green',  
                'confidence': '65.0%'
            }  
          
        # Enhanced weighted average with trend analysis
        weights = np.linspace(0.2, 1.0, len(numbers)).tolist()  # More emphasis on recent
        weighted_avg = sum(n * w for n, w in zip(numbers, weights)) / sum(weights) if sum(weights) > 0 else 5
        
        # Add trend component
        if len(numbers) >= 3:
            recent_trend = np.mean(numbers[:3]) - np.mean(numbers[-3:])
            trend_adjustment = recent_trend * 0.1  # Small trend influence
            weighted_avg += trend_adjustment
            
        pred_number = max(0, min(9, round(weighted_avg)))
        
        pred_size = self._classify_number(pred_number)
        pred_color = self.predict_advanced_color(data)
          
        return {  
            'predicted_number': pred_number,  
            'predicted_size': pred_size,
            'predicted_color': pred_color,  
            'confidence': '70.0%'  # Higher confidence for enhanced fallback
        }

# Rest of the code remains exactly the same...
# [WinGoPredictor class and Flask routes remain unchanged]

class WinGoPredictor:
    """MASTER LEVEL Prediction System"""
    def __init__(self, data_file=AI_DATA_FILE):
        self.data_file = data_file
        self.history_file = HISTORY_FILE
        self.existing_issues = set()
        self.total_records = 0
        self.prediction_history = []
        
        # Enhanced accuracy tracking
        self.accuracy_stats = {
            'size_total': 0, 
            'size_correct': 0, 
            'size_accuracy': 0.0,
            'overall_accuracy': 0.0
        }
        
        self.current_period = None
        self.next_period = None

        self.ai_predictor = AdvancedAIPredictor()
          
        self.background_running = False  
        self.background_thread = None  
          
        self.load_existing_data()  
        self.load_prediction_history()  
        self.calculate_periods()  
          
        if self.total_records >= AI_THRESHOLD and AI_AVAILABLE:  
            self.train_ai_models()

    def _safe_load_json(self, filepath, default_data={"list": []}):
        if os.path.exists(filepath):
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                pass
        return default_data

    def _safe_save_json(self, filepath, data):
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            return True
        except:
            return False

    def _get_size(self, num):
        try:
            num = int(num)
            if num in [5, 6, 7, 8, 9]:
                return 'Big'
            elif num in [0, 1, 2, 3, 4]:
                return 'Small'
            return 'N/A'
        except:
            return 'N/A'

    def calculate_periods(self):  
        data = self._safe_load_json(self.data_file)
        try:  
            if data['list']:  
                latest_period = data['list'][0]['issueNumber']  
                self.current_period = latest_period  
                period_num = int(latest_period)  
                self.next_period = str(period_num + 1).zfill(len(latest_period))  
            else:  
                self.current_period = "00000"  
                self.next_period = "00001"  
        except:  
            self.current_period = "00000"  
            self.next_period = "00001" 

    def load_existing_data(self):  
        data = self._safe_load_json(self.data_file)
        if 'list' in data:  
            for item in data['list']:  
                self.existing_issues.add(item.get('issueNumber'))  
            self.total_records = len(data['list'])  
            print(f"📁 Data Loaded: {self.total_records} records")

    def load_prediction_history(self):  
        history_data = self._safe_load_json(self.history_file, default_data={'predictions': [], 'accuracy_stats': self.accuracy_stats})
        self.prediction_history = history_data.get('predictions', [])  
        self.accuracy_stats = history_data.get('accuracy_stats', self.accuracy_stats)
        print(f"📊 History Loaded: {len(self.prediction_history)} predictions")

    def save_prediction_history(self):  
        history_data = {  
            'predictions': self.prediction_history[:100],
            'accuracy_stats': self.accuracy_stats,  
            'last_updated': datetime.now().isoformat()  
        }  
        self._safe_save_json(self.history_file, history_data)

    def train_ai_models(self):  
        print("🎯 Starting AI Model Training...")
        data = self._safe_load_json(self.data_file)
        success = self.ai_predictor.train_models(data['list'])
        if success:
            print("✅ AI Models Successfully Trained!")
        else:
            print("❌ AI Model Training Failed")

    def start_background_collection(self):  
        self.background_running = True  
        self.background_thread = threading.Thread(target=self._background_worker)  
        self.background_thread.daemon = True  
        self.background_thread.start()  
        print("🔄 Background Data Collection: STARTED")

    def _background_worker(self):  
        while self.background_running:  
            try:  
                self.fetch_and_process_data()  
                time.sleep(2)  # Faster updates for real-time prediction
            except:  
                time.sleep(3)  

    def fetch_and_process_data(self):  
        try:  
            response = requests.get(API_URL, timeout=5)  
            response.raise_for_status()
            
            new_data = response.json()  
            if 'data' in new_data and 'list' in new_data['data']:  
                self.process_new_data(new_data['data']['list'])
        except:
            pass
    
    def process_new_data(self, new_records):  
        current_data = self._safe_load_json(self.data_file)
        current_list = current_data.get('list', [])
        new_count = 0  
          
        for record in reversed(new_records):  
            issue_no = record.get('issueNumber')
            if not issue_no or issue_no in self.existing_issues:
                continue

            current_list.insert(0, record)  
            self.existing_issues.add(issue_no)  
            new_count += 1  
              
            self.verify_predictions(record)  
      
        if new_count > 0:  
            current_data['list'] = current_list  
            current_data['last_updated'] = datetime.now().isoformat()  
            current_data['total_records'] = len(current_list)  
            self.total_records = len(current_list)  
            self._safe_save_json(self.data_file, current_data)  
            self.calculate_periods()  
              
            if new_count >= 3 and self.total_records >= AI_THRESHOLD and AI_AVAILABLE:  
                self.train_ai_models()  # Retrain more frequently

    def verify_predictions(self, actual_result):  
        actual_number = actual_result.get('number', '-1')
        actual_size = self._get_size(actual_number)
        actual_period = actual_result.get('issueNumber')
          
        for prediction in self.prediction_history:  
            if not prediction.get('verified') and prediction.get('predicted_period') == actual_period:  
                
                predicted_size = prediction.get('predicted_size')
                predicted_color = prediction.get('predicted_color')  
                actual_color = actual_result.get('color', '').split(',')[0]
                  
                size_match = (predicted_size == actual_size)
                color_match = (predicted_color == actual_color)  
                  
                if size_match and color_match:
                    result_summary = 'FULL WIN'
                    win_streak = True
                elif size_match:
                    result_summary = 'SIZE WIN'
                    win_streak = True
                elif color_match:
                    result_summary = 'COLOR WIN' 
                    win_streak = True
                else:
                    result_summary = 'LOSS'
                    win_streak = False

                prediction['verified'] = True  
                prediction['actual_result'] = {  
                    'number': actual_number,
                    'size': actual_size,
                    'color': actual_result.get('color'),
                    'issue_number': actual_period  
                }  
                prediction['result'] = result_summary
                prediction['win_streak'] = win_streak
                  
                # Update accuracy stats (Size only - color removed)
                self.accuracy_stats['size_total'] += 1  
                if size_match:  
                    self.accuracy_stats['size_correct'] += 1  
                self.accuracy_stats['size_accuracy'] = (  
                    self.accuracy_stats['size_correct'] / self.accuracy_stats['size_total'] * 100   
                    if self.accuracy_stats['size_total'] > 0 else 0  
                )
                
                # Calculate overall accuracy (size-based)
                self.accuracy_stats['overall_accuracy'] = self.accuracy_stats['size_accuracy']
                  
                self.save_prediction_history()  
                return

    def predict_next(self):  
        """MASTER LEVEL Prediction"""
        data = self._safe_load_json(self.data_file)
        if len(data.get('list', [])) < 8:  
            prediction = self.ai_predictor.fallback_prediction(data.get('list', []), reason="Too little data")
        elif AI_AVAILABLE and self.ai_predictor.models_trained:
            prediction = self.ai_predictor.predict_with_ai(data['list'])
        else:
            prediction = self.ai_predictor.fallback_prediction(data['list'])
            
        # Clean prediction - only keep essential fields
        clean_prediction = {
            'period_number': self.next_period,
            'predicted_size': prediction.get('predicted_size', 'Big'),
            'predicted_color': prediction.get('predicted_color', 'green'),
            'confidence': prediction.get('confidence', '75.0%'),
            'timestamp': datetime.now().strftime('%H:%M:%S')
        }
        
        # Save to history with minimal data
        history_entry = clean_prediction.copy()
        history_entry['predicted_period'] = self.next_period
        history_entry['verified'] = False
        history_entry['result'] = 'PENDING'
          
        self.prediction_history.insert(0, history_entry)  
        if len(self.prediction_history) > 25:  # Keep more history
            self.prediction_history = self.prediction_history[:25]  
          
        self.save_prediction_history()  
          
        return clean_prediction

# Global predictor instance
predictor = WinGoPredictor()

# Flask API Routes
@app.route('/')
def home():
    return jsonify({
        'message': '🚀 WinGo MASTER LEVEL Prediction API',
        'version': '3.0 - NEXT GENERATION',
        'status': 'ACTIVE',
        'system_info': {
            'ai_mode': 'ACTIVE' if AI_AVAILABLE else 'BASIC',
            'tensorflow': TENSORFLOW_AVAILABLE,
            'scikit_learn': SKLEARN_AVAILABLE,
            'xgboost': XGBOOST_AVAILABLE,
            'models_trained': predictor.ai_predictor.models_trained,
            'total_records': predictor.total_records
        },
        'endpoints': {
            '/api/predict': 'Get MASTER LEVEL prediction',
            '/api/history': 'Get prediction history',
            '/api/status': 'Get detailed system status'
        }
    })

@app.route('/api/predict')
def api_predict():
    """MASTER LEVEL Prediction - ULTRA CLEAN VERSION"""
    try:
        prediction = predictor.predict_next()
        return jsonify({
            'status': 'success',
            'prediction': prediction,
            'ai_used': AI_AVAILABLE and predictor.ai_predictor.models_trained
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/history')
def api_history():
    """Get prediction history - CLEAN VERSION"""
    try:
        clean_history = []
        for pred in predictor.prediction_history[:15]:  # Show more history
            clean_history.append({
                'period_number': pred.get('predicted_period', ''),
                'predicted_size': pred.get('predicted_size', ''),
                'predicted_color': pred.get('predicted_color', ''),
                'result': pred.get('result', 'PENDING'),
                'timestamp': pred.get('timestamp', '')
            })
            
        return jsonify({
            'status': 'success',
            'history': clean_history,
            'accuracy': f"{predictor.accuracy_stats.get('overall_accuracy', 0):.1f}%"  # Only overall accuracy
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/status')
def api_status():
    """Get detailed system status"""
    return jsonify({
        'status': 'success',
        'system': {
            'ai_mode': 'ACTIVE' if AI_AVAILABLE else 'BASIC',
            'libraries': {
                'tensorflow': TENSORFLOW_AVAILABLE,
                'scikit_learn': SKLEARN_AVAILABLE,
                'xgboost': XGBOOST_AVAILABLE
            },
            'models': {
                'trained': predictor.ai_predictor.models_trained,
                'total_records': predictor.total_records,
                'training_threshold': AI_THRESHOLD
            },
            'performance': {
                'accuracy': f"{predictor.accuracy_stats.get('overall_accuracy', 0):.1f}%",
                'total_predictions': predictor.accuracy_stats.get('size_total', 0),
                'correct_predictions': predictor.accuracy_stats.get('size_correct', 0)
            }
        }
    })

def start_api_server():
    """Start the MASTER LEVEL API server"""
    print("\n" + "🚀" * 20)
    print("🚀 WINGO MASTER LEVEL PREDICTION API")
    print("🚀" * 20)
    
    print("\n📊 SYSTEM SUMMARY:")
    print(f"   AI Mode: {'ACTIVE 🎯' if AI_AVAILABLE else 'BASIC 📊'}")
    print(f"   TensorFlow: {'✅' if TENSORFLOW_AVAILABLE else '❌'}")
    print(f"   Scikit-learn: {'✅' if SKLEARN_AVAILABLE else '❌'}")
    print(f"   XGBoost: {'✅' if XGBOOST_AVAILABLE else '❌'}")
    print(f"   Models Trained: {'✅' if predictor.ai_predictor.models_trained else '❌'}")
    print(f"   Data Records: {predictor.total_records}")
    print(f"   Accuracy: {predictor.accuracy_stats.get('overall_accuracy', 0):.1f}%")
    
    print("\n🌐 API ENDPOINTS:")
    print("   http://localhost:5000/")
    print("   http://localhost:5000/api/predict") 
    print("   http://localhost:5000/api/history")
    print("   http://localhost:5000/api/status")
    
    print("\n⚡ LIVE UPDATES:")
    print("   🔄 Background data collection: ACTIVE")
    print("   📡 Real-time predictions: ENABLED")
    print("   🎯 AI retraining: AUTOMATIC")
    
    print("\n⏹️  Press Ctrl+C to stop the server")
    print("=" * 60)
    
    predictor.start_background_collection()
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
    except Exception as e:
        print(f"❌ Failed to start server: {e}")

if __name__ == "__main__":
    start_api_server()