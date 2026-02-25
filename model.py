import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier

# ===============================
# 1️⃣ Load Dataset
# ===============================
data = pd.read_csv('clean_fakejobs.csv')

# Split dataset into features and labels
X = data['text']
y = data['fraudulent']

# Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ===============================
# 2️⃣ Vectorization
# ===============================
vect = CountVectorizer(stop_words='english', max_features=5000)
vect.fit(X_train)

X_train_dtm = vect.transform(X_train)
X_test_dtm = vect.transform(X_test)

# ===============================
# 3️⃣ Define Models
# ===============================
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Naive Bayes': MultinomialNB(),
    'SVM': LinearSVC(),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}

# ===============================
# 4️⃣ Train and Evaluate
# ===============================
accuracies = {}

for name, model in models.items():
    model.fit(X_train_dtm, y_train)
    y_pred = model.predict(X_test_dtm)
    acc = accuracy_score(y_test, y_pred)
    accuracies[name] = round(acc * 100, 2)
    print(f"✅ {name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))
    print('-' * 60)

# ===============================
# 5️⃣ Ensemble Voting Classifier
# ===============================
ensemble = VotingClassifier(
    estimators=[
        ('lr', models['Logistic Regression']),
        ('nb', models['Naive Bayes']),
        ('rf', models['Random Forest'])
    ],
    voting='hard'
)

ensemble.fit(X_train_dtm, y_train)
y_pred_ensemble = ensemble.predict(X_test_dtm)
ensemble_acc = accuracy_score(y_test, y_pred_ensemble)
accuracies['Ensemble Voting'] = round(ensemble_acc * 100, 2)

print(f"🌟 Ensemble Voting Classifier Accuracy: {ensemble_acc:.4f}")
print(classification_report(y_test, y_pred_ensemble))
print('-' * 60)

# ===============================
# 6️⃣ Save the Best Model
# ===============================
best_model_name = max(accuracies, key=accuracies.get)
print(f"🏆 Best Model: {best_model_name} with Accuracy = {accuracies[best_model_name]}%")

best_model = models[best_model_name] if best_model_name != 'Ensemble Voting' else ensemble
pickle.dump(best_model, open('model.pkl', 'wb'))
pickle.dump(vect, open('vectorizer.pkl', 'wb'))

# ===============================
# 7️⃣ Plot Accuracy Graph
# ===============================
plt.figure(figsize=(10, 6))
plt.barh(list(accuracies.keys()), list(accuracies.values()), color='teal')
plt.xlabel('Accuracy (%)')
plt.title('Model Accuracy Comparison')
plt.grid(axis='x', linestyle='--', alpha=0.7)
for i, v in enumerate(accuracies.values()):
    plt.text(v + 0.5, i, str(v), color='black', va='center', fontweight='bold')
plt.tight_layout()
plt.savefig('model_accuracy.png', dpi=300)
plt.show()
