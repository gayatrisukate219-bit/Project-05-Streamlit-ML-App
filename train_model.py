from pathlib import Path
import joblib
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

iris = load_iris()
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(iris.data, iris.target)

artifact = {
    "model": model,
    "feature_names": list(iris.feature_names),
    "target_names": list(iris.target_names),
    "feature_ranges": {
        name: [float(iris.data[:, i].min()), float(iris.data[:, i].max())]
        for i, name in enumerate(iris.feature_names)
    },
    "feature_defaults": {
        name: float(iris.data[:, i].mean())
        for i, name in enumerate(iris.feature_names)
    }
}
joblib.dump(artifact, Path(__file__).with_name("iris_decision_tree.joblib"))
print("Saved iris_decision_tree.joblib")
