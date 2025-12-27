# 🌸 YOUR FIRST AI/ML MODEL - SONIKA'S MASTERPIECE 🌸
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("🎀 STEP 1: Loading flower data...")
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['flower_type'] = iris.target
print("✅ Data loaded! Shape:", df.shape)
print("\nFirst 5 flowers:")
print(df.head())

print("\n🎯 STEP 2: Splitting data for training...")
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)
print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")

print("\n🤖 STEP 3: Training YOUR AI model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("✅ Model trained!")

print("\n✨ STEP 4: Testing accuracy...")
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"🎀 SONIKA'S AI ACCURACY: {accuracy:.2%} 🎀")
print("\n🎉 YOU BUILT YOUR FIRST AI/ML MODEL!")
