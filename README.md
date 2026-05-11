# 🍽️ Aspect-Based Sentiment Analysis (ABSA) for Restaurant Reviews

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-Machine_Learning-F7931E.svg?logo=scikit-learn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-NLP-339933.svg?logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success.svg)

## 📌 Project Overview
Traditional sentiment analysis models often fall short in real-world scenarios by classifying an entire review as a binary "Positive" or "Negative." However, customer feedback is highly nuanced. A diner might praise the food while simultaneously criticizing the service (e.g., *"The steak was amazing, but the waiter was rude"*). 

This project implements an **Aspect-Based Sentiment Analysis (ABSA)** pipeline using Natural Language Processing (NLP) and Machine Learning. By extracting and evaluating sentiments tied to *specific aspects* within a sentence, this model provides highly granular, actionable business insights.

## 🎯 Key Objectives
1. **Advanced Text Preprocessing:** Clean and normalize raw review data using the Natural Language Toolkit (`NLTK`), including regex cleaning, stopword removal, and lemmatization.
2. **Contextual Feature Engineering:** Implement a custom "ABSA Trick" by concatenating the target aspect with the review text to force the algorithm to apply contextual weight to the aspect in question.
3. **Predictive Modeling:** Train and evaluate a TF-IDF vectorized Multinomial Naive Bayes classifier.
4. **Real-World Inference:** Build a scalable, custom prediction engine to evaluate unseen, multi-aspect sentences in real-time.

## 🛠️ Methodology & Technical Execution

### 1. Data Processing
The project utilizes the `Restaurants_Train_v2.csv` dataset, filtered specifically for explicit `positive` and `negative` polarities to establish a strong binary baseline. 
* **Noise Reduction:** URLs, special characters, and numbers were stripped using Regex.
* **Normalization:** Applied `WordNetLemmatizer` to reduce vocabulary complexity and standardized the text to lowercase.

### 2. Feature Engineering (The "ABSA Trick")
To pivot from standard sentiment analysis to *Aspect-Based* analysis without complex deep learning architectures, a custom feature transformation was applied:
* `Model Input = [Aspect Term] + " " + [Cleaned Sentence]`
* This approach artificially boosts the Term Frequency (TF) of the target aspect, guiding the Naive Bayes model to associate the surrounding sentiment words directly with that specific aspect.

### 3. Machine Learning Pipeline
* **Vectorization:** `TfidfVectorizer` (Term Frequency-Inverse Document Frequency) restricted to the top 5,000 features, utilizing both unigrams and bigrams `(1, 2)` to capture short descriptive phrases (e.g., "not good").
* **Algorithm:** `MultinomialNB(alpha=1.0)` was selected for its proven efficiency and baseline reliability in high-dimensional text classification tasks.

## 📊 Results & Performance
The model achieved robust predictive capabilities, allowing it to correctly identify opposing sentiments within the exact same sentence. 

* **Overall Accuracy:** `~81.5%`
* **Exploratory Data Analysis (EDA):** Custom `Seaborn` visualizations revealed that general "food" and "service" were the most frequently discussed aspects, validating the need for granular aspect tracking.

**Live Inference Example:**
> **Review:** *"The steak was absolutely delicious and perfectly cooked, but the waiter was incredibly rude to us."*
* **Aspect:** `steak`  ➔ **Prediction:** `POSITIVE`
* **Aspect:** `waiter` ➔ **Prediction:** `NEGATIVE`

## 💻 Tech Stack
* **Language:** Python 3.x
* **Core Data/ML:** Pandas, NumPy, Scikit-Learn
* **NLP:** NLTK (Regex, WordNet, Stopwords)
* **Data Visualization:** Seaborn, Matplotlib

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone [https://github.com/yourusername/Aspect-Based-Sentiment-Analysis.git](https://github.com/yourusername/Aspect-Based-Sentiment-Analysis.git)
cd Aspect-Based-Sentiment-Analysis
