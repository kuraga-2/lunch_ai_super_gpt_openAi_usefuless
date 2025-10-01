import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier

data = pd.DataFrame({
    "неделя": [f"неделя {i+1}" for i in range(12)],
    "обед дома": [5, 3, 4, 2, 6, 1, 5, 3, 4, 2, 6, 1],
    "обед в кафе": [2, 4, 3, 5, 1, 6, 2, 4, 3, 5, 1, 6],
    "продуктивность": [
        "продуктивная", "непродуктивная", "продуктивная", "непродуктивная",
        "продуктивная", "непродуктивная", "продуктивная", "непродуктивная",
        "продуктивная", "непродуктивная", "продуктивная", "непродуктивная"
    ]
})
print("Таблица данных:\n", data)

encoder = OneHotEncoder(sparse_output=False)
encoded_week = encoder.fit_transform(data[["неделя"]])
encoded_week_df = pd.DataFrame(encoded_week, columns=encoder.get_feature_names_out(["неделя"]))

X = pd.concat([encoded_week_df, data[["обед дома", "обед в кафе"]]], axis=1)
y = data["продуктивность"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

print("\nТочность KNN:", accuracy_score(y_test, knn_pred))

cm_knn = confusion_matrix(y_test, knn_pred, labels=knn.classes_)
disp_knn = ConfusionMatrixDisplay(confusion_matrix=cm_knn, display_labels=knn.classes_)
disp_knn.plot(cmap="Blues")
plt.title("Confusion Matrix - KNN")
plt.show()

tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X_train, y_train)
tree_pred = tree.predict(X_test)

print("Точность Decision Tree:", accuracy_score(y_test, tree_pred))

cm_tree = confusion_matrix(y_test, tree_pred, labels=tree.classes_)
disp_tree = ConfusionMatrixDisplay(confusion_matrix=cm_tree, display_labels=tree.classes_)
disp_tree.plot(cmap="Oranges")
plt.title("Confusion Matrix - Decision Tree")
plt.show()

print("\nПривет, чемпион! Эта нейросеть обучена оценивать продуктивность твоей недели по количеству обедов дома и в кафе")

lunch_home_input = int(input("Чемпион, сколько раз ты обедал дома на этой неделе? \n"))
lunch_cafe_input = int(input("А сколько раз ты обедал в кафе? \n"))

new_data = pd.DataFrame({col: [0] for col in X.columns})

new_data["обед дома"] = lunch_home_input
new_data["обед в кафе"] = lunch_cafe_input
pred_knn = knn.predict(new_data)[0]
pred_tree = tree.predict(new_data)[0]

print("Результаты:")
print(f"KNN считает, что неделя будет: {pred_knn}")
print(f"Decision Tree считает, что неделя была: {pred_tree}")
if pred_knn == "непродуктивная" and pred_tree == "непродуктивная":
    print("Попробуй увеличить количество обедов дома — это может повысить твою продуктивность! У тебя все получится, чемпион!")
elif pred_knn == "непродуктивная" or pred_tree == "непродуктивная":
    print("Модели не пришли к согласию между собой :(")
else:
    print("Отлично! Обе модели считают неделю продуктивной. Продолжай в том же духе и сохраняй режим, чемпион!")

