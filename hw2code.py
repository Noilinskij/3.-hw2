import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    sorted_indices = np.argsort(feature_vector)
    X_sorted = feature_vector[sorted_indices]
    y_sorted = target_vector[sorted_indices]
    
    N = len(y_sorted)
    
    unique_X, unique_indices = np.unique(X_sorted, return_index=True)
    
    is_change = np.concatenate(([True], X_sorted[1:] != X_sorted[:-1]))
    unique_X_split = X_sorted[is_change]
    
    # Если все значения константны или их мало для сплита, возвращаем пустые массивы
    if len(unique_X_split) <= 1:
        return np.array([]), np.array([]), None, None

    thresholds = (unique_X_split[:-1] + unique_X_split[1:]) / 2.0
    
    
    N1_total = np.sum(y_sorted == 1)
    N0_total = N - N1_total
    
    
    c1 = np.cumsum(y_sorted == 1)
    c0 = np.cumsum(y_sorted == 0)

    split_indices = np.where(is_change)[0][:-1]
    
    N_l = split_indices + 1
    N1_l = c1[split_indices]
    N0_l = c0[split_indices]
    
    N_r = N - N_l
    N1_r = N1_total - N1_l
    N0_r = N0_total - N0_l
    
    p1_l = N1_l / N_l
    p0_l = N0_l / N_l
    H_l = 1 - p1_l**2 - p0_l**2
    
    p1_r = N1_r / N_r
    p0_r = N0_r / N_r
    H_r = 1 - p1_r**2 - p0_r**2
    
    ginis = - (N_l / N) * H_l - (N_r / N) * H_r
    
    gini_best = np.max(ginis)
    
    best_index = np.argmax(ginis)
    threshold_best = thresholds[best_index]
    
    return thresholds, ginis, threshold_best, gini_best


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node):
        # метки одинаковые для остановки
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        # с 0
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    if key in clicks:
                        current_click = clicks[key]
                    else:
                        current_click = 0
                    #  наоборот
                    ratio[key] = current_click / current_count
                    # x[0]
                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: x[1])))
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array(list(map(lambda x: categories_map[x], sub_X[:, feature])))
            else:
                raise ValueError

            if len(feature_vector) == 3:
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y)
            if gini is None:
                continue
            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                # c
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            # само значение
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"])
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"])

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        f = node["feature_split"]
        if "threshold" in node:
            return self._predict_node(x,
                                      node["left_child"] if x[f] < node["threshold"] else node["right_child"])
        else:
            cats_left = set(node["categories_split"])
            return self._predict_node(x, 
                                      node["left_child"] if x[f] in cats_left else node["right_child"])
    

    def fit(self, X, y):
        self._fit_node(X, y, self._tree)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
    
    def get_params(self, deep=True):
        return {"feature_types": self._feature_types}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, f"_{key}", value)
        return self

