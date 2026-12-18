import pandas as pd
import numpy as np
import json

from collections import defaultdict, Counter
from core.Config import ensure_predictions_dir_exists
import core.Config as Config
from algorithms.wce.WrapCandleEngine import parse_token, token_direction, is_similar_history

#==================================
# NGramPredictor
#==================================

class NGramPredictor:

    # ----------------------------------
    # Ініціалізація
    # ----------------------------------

    def __init__(self, data: pd.DataFrame, prediction_road: int = None):
        self.data = data
        self.prediction_road = prediction_road if prediction_road is not None else Config.NGRAM_ROAD
        

    # ----------------------------------
    # Метод для отримання колонки з даними
    # ----------------------------------

    
    def _get_column(self, column_name: str):
        """Метод для отримання колонки з даними column_name: назва колонки"""

        if column_name in self.data.columns:
            return self.data[column_name].dropna().values
        
        return np.array([])
    
    # ----------------------------------
    # Метод для збору тріграми та передбачення наступного токена
    # ----------------------------------
    
    
    def _collect_trigrams(self, column_name: str = None, data: list = None, num_tokens: int = 3):
        """Метод для збору тріграми з колонки column_name: назва колонки data: список даних для збору тріграми (якщо не вказано, буде використана колонка column_name)"""

        column_data = data if data is not None else self._get_column(column_name)

        trigrams = defaultdict(list)
        pattern_popularity = Counter()

        for i in range(len(column_data) - num_tokens - self.prediction_road + 1):
            history = tuple(column_data[i : i + num_tokens])
            if self.prediction_road == 1:
                next_items = column_data[i + num_tokens]
            else:
                next_items = tuple(column_data[i + num_tokens : i + num_tokens + self.prediction_road])

            trigrams[history].append(next_items)
            pattern_popularity[history] += 1

        return trigrams, pattern_popularity
    
    # ----------------------------------
    # Метод для передбачення наступного токена на основі історії
    # ----------------------------------

    
    def _predict_next_token(self, history: tuple, trigrams: dict, top: int = 1) -> str:
        """Метод для передбачення наступного токена на основі історії history: кортеж з num_tokens токенів trigrams: словарь з тріграмами top: кількість найбільш ймовірних токенів для повернення"""

        next_tokens = trigrams.get(history, [])
         
        if not next_tokens:
            return None

        # РАХУЄМО НАПРЯМКИ, А НЕ ТОЧНІ ТОКЕНИ (план 1.3.10).
        # Сигнал будується лише з літери (B / S / D). Раніше most_common рахував
        # точні токени ('B511', 'S455'…), яких десятки тисяч, — і сигнал міг іти
        # проти більшості: продовження B511, B511, S455, S466, S533 давали 'B511'
        # (2 рази) -> BUY, хоча S було 3 з 5. Тепер рахується саме напрям:
        # для road=1 — літера, для road>1 — кортеж літер
        direction_counts = Counter(self._direction_of(item) for item in next_tokens)
        return direction_counts.most_common(top)

    @staticmethod
    def _direction_of(item):
        "Напрям продовження: 'B'/'S'/'D'/'N' для одного токена, кортеж літер — для дороги"
        if isinstance(item, (tuple, list)):
            return tuple(token_direction(parse_token(t)) if not str(t).startswith('N') else 'N' for t in item)
        parsed = parse_token(item)
        return token_direction(parsed) if isinstance(parsed, tuple) else 'N'
    
    # ----------------------------------
    # Метод для кластеризації патернів на основі схожості
    # ----------------------------------

    
    def _cluster_similar_histories(self, exact_trigrams: dict, exact_popularity: Counter, tolerance: int = 1) -> tuple:
        """Зливає схожі патерни в один 'базовий' патерн (Швидка версія)."""

        cluster_trigrams = defaultdict(list)
        cluster_popularity = Counter()

        parsed_cache = {history: tuple(parse_token(t) for t in history) for history in exact_popularity.keys()}

        clusters_by_direction = defaultdict(list)

        sorted_histories = sorted(exact_popularity.items(), key=lambda x: x[1], reverse=True)

        for history, count in sorted_histories:
            parsed_hist = parsed_cache[history]
            
            dir_signature = tuple(token_direction(pt) for pt in parsed_hist)

            found_cluster = None
            
            for base_history in clusters_by_direction[dir_signature]:
                base_parsed = parsed_cache[base_history]

                if is_similar_history(parsed_hist, base_parsed, tolerance):
                    found_cluster = base_history
                    break

            if found_cluster:
                cluster_trigrams[found_cluster].extend(exact_trigrams[history])
                cluster_popularity[found_cluster] += count
            else:
                cluster_trigrams[history] = exact_trigrams[history]
                cluster_popularity[history] += count
                clusters_by_direction[dir_signature].append(history)

        return cluster_trigrams, cluster_popularity

    # ----------------------------------
    # Метод для сортування патернів за популярністю
    # ----------------------------------

    
    def _sort(self, predictions: dict):
        """Сортує патерни. Параметри: predictions - словарь з патернами від більш популярного до менш популярного"""

        # Спершу за lift (план 1.3.11), за рівного — за кількістю появ
        stats = getattr(self, "stats", {}) or {}

        def sort_key(item):
            history, prediction = item
            st = stats.get(history)
            count = prediction[0][1] if prediction and prediction[0] else 0
            return (st["lift"] if st else 0.0, count)

        sorted_predictions = dict(sorted(predictions.items(), key=sort_key, reverse=True))

        return sorted_predictions
    
    # ----------------------------------
    # Метод для аналізу даних та передбачення наступного токена
    # ----------------------------------

    
    def _analysis(self, column_name: str = None, data: list = None, num_tokens: int = None, top: int = None, min_occurrences: int = None, use_fuzzy_logic: bool = True, tolerance: int = None) -> dict:
        """Метод для аналізу даних та передбачення наступного токена column_name: назва колонки data: список даних для аналізу (якщо не вказано, буде використана колонка column_name) num_tokens: кількість токенів в історії top: кількість найбільш ймовірних токенів для повернення, min_occurrences: мінімальна кількість появ патерну для його включення в передбачення use_fuzzy_logic: чи використовувати нечітку логіку для злиття схожих патернів"""

        # Значення за замовчуванням — з Config (план 1.3.15)
        num_tokens = num_tokens if num_tokens is not None else Config.NGRAM_LENGTH
        top = top if top is not None else Config.NGRAM_TOP
        min_occurrences = min_occurrences if min_occurrences is not None else Config.NGRAM_MIN_OCCURRENCES
        tolerance = tolerance if tolerance is not None else Config.NGRAM_TOLERANCE

        trigrams, pattern_popularity = self._collect_trigrams(column_name=column_name, data=data, num_tokens=num_tokens)
        
        if use_fuzzy_logic:
            # Раніше тут стояло tolerance=1 незалежно від того, що передав аналізатор
            trigrams, pattern_popularity = self._cluster_similar_histories(trigrams, pattern_popularity, tolerance=tolerance)

        # ІМОВІРНІСТЬ І LIFT (план 1.3.11).
        # Популярність ще не означає передбачуваність: якщо загалом 52% свічок
        # зелені, патерн, після якого 53% зелених, нічого не дає. Тому для
        # кожного патерну зберігається:
        #   p    — імовірність найчастішого напрямку після патерну;
        #   base — базова частота цього напрямку по всьому ряду;
        #   lift — p / base (≈ 1 — шум, ≫ 1 — справжня структура).
        # Відбір і сортування — за lift, а не за сирою кількістю.
        all_next = [self._direction_of(item) for items in trigrams.values() for item in items]
        base_counts = Counter(all_next)
        base_total = sum(base_counts.values()) or 1
        self.base_rates = {d: c / base_total for d, c in base_counts.items()}

        predictions = {}
        self.stats = {}
        for history in trigrams.keys():

            if pattern_popularity[history] >= min_occurrences:
                predictions[history] = self._predict_next_token(history, trigrams, top=top)
                self.stats[history] = self._pattern_stats(trigrams[history])

        self.predictions = self._sort(predictions)
        return self.predictions

    def _pattern_stats(self, next_items: list) -> dict:
        "Статистика продовжень патерну: кількість, імовірності напрямків, найчастіший напрям, p, base, lift"
        counts = Counter(self._direction_of(item) for item in next_items)
        total = sum(counts.values())
        top_dir, top_count = counts.most_common(1)[0]
        p = top_count / total if total else 0.0
        base = self.base_rates.get(top_dir, 0.0)
        return {
            "total": total,
            "probabilities": {self._key(d): round(c / total, 4) for d, c in counts.items()},
            "top": self._key(top_dir),
            "p": round(p, 4),
            "base": round(base, 4),
            "lift": round(p / base, 4) if base > 0 else 0.0,
        }

    @staticmethod
    def _key(direction) -> str:
        "Напрям як рядок для JSON: 'B' або 'B,S' для дороги"
        return ",".join(direction) if isinstance(direction, tuple) else str(direction)
    
    # ----------------------------------
    # Метод для збереження результатів аналізу у файл
    # ----------------------------------

    
    def save_predictions_to_file(self, filename: str = None, fname: str = None, meta: dict = None):
        """Метод для збереження результатів аналізу у файл predictions: словарь з історіями та їх передбаченнями filename: назва файлу для збереження результатів"""

        if not hasattr(self, "predictions"):
            print("Немає результатів для збереження. Виконайте спочатку метод _analysis.")
            return

        if fname is None:
            fname = f"predictions_road_{self.prediction_road}.json"

        if filename is None:
            filename = ensure_predictions_dir_exists() + f"/{fname}"

        json_ready_predictions = {
            str(list(history)): predicted_token 
            for history, predicted_token in self.predictions.items()
        }
        json_ready_stats = {
            str(list(history)): st
            for history, st in (getattr(self, "stats", {}) or {}).items()
            if history in self.predictions
        }

        # Формат 2 (план 1.3.13): разом із прогнозами — для чого вони створені
        # (meta) і статистика патернів (p, base, lift — план 1.3.11)
        content = {
            "meta": meta or {},
            "predictions": json_ready_predictions,
            "stats": json_ready_stats,
        }

        with open(filename, "w", encoding='utf-8') as f:
            json.dump(content, f, indent=4, ensure_ascii=False)