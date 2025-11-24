"""
Module that represents solver of ID3 Decision Tree Algorithm.

Compatible with given frame of solver in solver.py file.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import lab3_tree  # Twój DecisionTree
import solver


class Lab3Solver(solver.Solver):
    """Solver dla ID3 Decision Tree."""

    def __init__(self, max_depth=None):
        self.max_depth = max_depth

    def get_parameters(self):
        return {'max_depth': self.max_depth}

    def solve(self, problem=None, *args, **kwargs):
        # 1. Wczytaj dane
        df = pd.read_csv('cardio_train.csv', sep=';')
        df['age'] = (df['age'] / 365).astype(int)

        # 2. Dyskretyzacja zmiennych ciągłych
        # continuous_cols = ["age", "weight", "height", "ap_hi", "ap_lo"]
        # for col in continuous_cols:
        #     df[col + '_bin'] = pd.qcut(df[col], q=4, labels=False, duplicates="drop")
        # df = df.drop(columns=continuous_cols)
        # Ręczna dyskretyzacja
        # Wiek w latach
        df['age'] = (df['age'] / 365).astype(int)  # jeśli w danych w dniach
        df['age_bin'] = pd.cut(
            df['age'],
            bins=[0, 30, 45, 60, 80, 120],
            labels=False
        )

        # Waga w kg
        df['weight_bin'] = pd.cut(df['weight'],
                                bins=[0, 60, 75, 90, 200],
                                labels=False)

        # Wzrost w cm
        df['height_bin'] = pd.cut(df['height'],
                                bins=[0, 160, 170, 180, 220],
                                labels=False)

        # Ciśnienie skurczowe
        df['ap_hi_bin'] = pd.cut(df['ap_hi'],
                                bins=[0, 120, 130, 140, 250],
                                labels=False)

        # Ciśnienie rozkurczowe
        df['ap_lo_bin'] = pd.cut(df['ap_lo'],
                                bins=[0, 80, 85, 90, 150],
                                labels=False)

        # Usuwamy oryginalne kolumny
        df = df.drop(columns=['age', 'weight', 'height', 'ap_hi', 'ap_lo'])
    

        # 3. Oddziel X i y
        X = df.drop(columns=['cardio', 'id'])
        y = df['cardio']

        # 4. Podział na train/val/test
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )

        # 5. Stwórz i naucz drzewo
        tree = lab3_tree.DecisionTree()
        tree.fit(X_train, y_train, max_depth=self.max_depth)

        # 6. Predykcja
        y_val_pred = tree.predict(X_val)
        y_test_pred = tree.predict(X_test)

        # 7. Ocena
        val_acc = accuracy_score(y_val, y_val_pred)
        test_acc = accuracy_score(y_test, y_test_pred)

        print(f"Validation Accuracy: {val_acc:.4f}")
        print(f"Test Accuracy:       {test_acc:.4f}")

        # 8. Zwróć drzewo i wyniki
        return {
            'tree': tree,
            'val_acc': val_acc,
            'test_acc': test_acc
        }


solver_instance = Lab3Solver(max_depth=8)
results = solver_instance.solve()
print(results.keys())
