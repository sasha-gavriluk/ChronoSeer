import numpy as np
import pandas as pd
from algorithms.wce.WrapCandleEngine import WCE

class PatternDetector:
    """
    Клас для виявлення класичних свічкових патернів.

    Детектор визначає ФОРМУ свічок (план 1.3.25). Деякі патерни за формою однакові:
    Hammer = Hanging Man, Inverted Hammer = Shooting Star — різниця лише в контексті
    (після падіння чи після росту). Контекст враховує система, а не детектор.
    """

    #------------------------------
    # Constants (Можна змінювати)
    #------------------------------

    # Тіло «зірки» в Morning / Evening Star — не більше цієї частки тіла першої свічки
    STAR_BODY_RATIO = 0.3

    #------------------------------
    # Ініціалізація класу
    #------------------------------

    def __init__(self, data: pd.DataFrame, processed_data: pd.DataFrame , pattern_params=None):
        self.data = data
        self.processed_data = processed_data
        self.pattern_params = pattern_params if pattern_params is not None else []

    #------------------------------
    # Виявлення Hammer
    #------------------------------

    
    def detect_hammer(self):
        "Виявляє патерн Hammer (Молот)"
        body = np.abs(self.data['close'] - self.data['open'])
        # Нижня тінь = мінімум тіла − low (план 1.3.23). Раніше було навпаки
        # (low − мінімум тіла) — число завжди ≤ 0, і молот не спрацьовував ніколи
        shadow_lower = np.minimum(self.data['close'], self.data['open']) - self.data['low']
        shadow_upper = self.data['high'] - np.maximum(self.data['close'], self.data['open'])
        condition = (shadow_lower >= 2 * body) & (shadow_upper <= body)
        self.processed_data['Hammer'] = condition.astype(int)

    #------------------------------
    # Виявлення Inverted Hammer
    #------------------------------

    
    def detect_inverted_hammer(self):
        "Виявляє патерн Inverted Hammer (Перевернутий молот)"
        open_ = self.data['open']
        high = self.data['high']
        low = self.data['low']
        close = self.data['close']

        body = abs(close - open_)
        upper_shadow = high - np.maximum(close, open_)
        lower_shadow = np.minimum(close, open_) - low

        # Форма без вимоги кольору (план 1.3.25): раніше потрібна була червона
        # свічка, хоча інші патерни-форми колір не перевіряють; результат — int,
        # як в усіх інших патернів (було bool)
        condition = (
            (upper_shadow > 2 * body) &
            (lower_shadow < body * 0.5)
        )

        self.processed_data['Inverted_Hammer'] = condition.astype(int)

    #------------------------------
    # Виявлення Shooting Star
    #------------------------------

    
    def detect_shooting_star(self):
        "Виявляє патерн Shooting Star (Зірка, що падає)"
        body = np.abs(self.data['close'] - self.data['open'])
        shadow_upper = self.data['high'] - np.maximum(self.data['close'], self.data['open'])
        shadow_lower = np.minimum(self.data['close'], self.data['open']) - self.data['low']
        condition = (shadow_upper >= 2 * body) & (shadow_lower <= body)
        self.processed_data['Shooting_Star'] = condition.astype(int)

    #------------------------------
    # Виявлення Engulfing
    #------------------------------

    
    def detect_engulfing(self):
        "Виявляє патерн Engulfing (Поглинання)"
        prev_close = self.data['close'].shift(1)
        prev_open = self.data['open'].shift(1)
        current_close = self.data['close']
        current_open = self.data['open']

        bullish = ((current_close > current_open) & (prev_close < prev_open) &
                   (current_close >= prev_open) & (current_open <= prev_close))
        bearish = ((current_close < current_open) & (prev_close > prev_open) &
                   (current_close <= prev_open) & (current_open >= prev_close))

        self.processed_data['Engulfing'] = np.where(bullish, 1, np.where(bearish, -1, 0))

    #------------------------------
    # Виявлення Morning Star
    #------------------------------

    
    def detect_morning_star(self):
        "Виявляє патерн Morning Star (Ранкова зірка)"
        prev2_close = self.data['close'].shift(2)
        prev2_open = self.data['open'].shift(2)
        prev1_close = self.data['close'].shift(1)
        prev1_open = self.data['open'].shift(1)
        current_close = self.data['close']
        current_open = self.data['open']

        # «Зірка» — мале тіло середньої свічки (план 1.3.25). Без цієї умови
        # патерн був просто «дві червоні й одна зелена»
        star_small = (prev1_close - prev1_open).abs() <= self.STAR_BODY_RATIO * (prev2_close - prev2_open).abs()

        condition = ((prev2_close < prev2_open) &
                     (prev1_close < prev1_open) &
                     star_small &
                     (current_close > current_open) &
                     (current_close > prev2_open))

        self.processed_data['Morning_Star'] = condition.astype(int)

    #------------------------------
    # Виявлення Evening Star
    #------------------------------

    
    def detect_evening_star(self):
        "Виявляє патерн Evening Star (Вечірня зірка)"
        prev2_close = self.data['close'].shift(2)
        prev2_open = self.data['open'].shift(2)
        prev1_close = self.data['close'].shift(1)
        prev1_open = self.data['open'].shift(1)
        current_close = self.data['close']
        current_open = self.data['open']

        # «Зірка» — мале тіло середньої свічки (план 1.3.25)
        star_small = (prev1_close - prev1_open).abs() <= self.STAR_BODY_RATIO * (prev2_close - prev2_open).abs()

        condition = ((prev2_close > prev2_open) &
                     (prev1_close > prev1_open) &
                     star_small &
                     (current_close < current_open) &
                     (current_close < prev2_open))

        self.processed_data['Evening_Star'] = condition.astype(int)

    #------------------------------
    # Виявлення Piercing Pattern
    #------------------------------

    
    def detect_piercing_pattern(self, require_gap: bool = False):
        """
        Виявляє Piercing Pattern (Просвіт у хмарах).

        :param require_gap: класична умова — свічка відкривається НИЖЧЕ закриття попередньої.
                            На ринку 24/7 (крипта) відкриття майже завжди дорівнює попередньому
                            закриттю, тож за замовчуванням умова вимкнена (план 1.3.24)
        """
        prev_close = self.data['close'].shift(1)
        prev_open = self.data['open'].shift(1)
        current_close = self.data['close']
        current_open = self.data['open']

        condition = ((prev_close < prev_open) &
                     (current_close > current_open) &
                     (current_close > (prev_close + prev_open)/2))
        if require_gap:
            condition = condition & (current_open < prev_close)
        else:
            # Без гепу: відкриття не вище закриття попередньої
            condition = condition & (current_open <= prev_close)

        self.processed_data['Piercing_Pattern'] = condition.astype(int)

    #------------------------------
    # Виявлення Dark Cloud Cover
    #------------------------------

    
    def detect_dark_cloud_cover(self, require_gap: bool = False):
        """
        Виявляє Dark Cloud Cover (Завіса з темних хмар).

        :param require_gap: класична умова — свічка відкривається ВИЩЕ закриття попередньої.
                            Для ринку 24/7 за замовчуванням вимкнена (план 1.3.24)
        """
        prev_close = self.data['close'].shift(1)
        prev_open = self.data['open'].shift(1)
        current_close = self.data['close']
        current_open = self.data['open']

        condition = ((prev_close > prev_open) &
                     (current_close < current_open) &
                     (current_close < (prev_close + prev_open)/2))
        if require_gap:
            condition = condition & (current_open > prev_close)
        else:
            # Без гепу: відкриття не нижче закриття попередньої
            condition = condition & (current_open >= prev_close)

        self.processed_data['Dark_Cloud_Cover'] = condition.astype(int)

    #------------------------------
    # Виявлення Three White Soldiers
    #------------------------------

    
    def detect_three_white_soldiers(self):
        "Виявляє Three White Soldiers (Три білі солдати)"
        close = self.data['close']
        open_ = self.data['open']

        condition = ((close > open_) &
                     (close.shift(1) > open_.shift(1)) &
                     (close.shift(2) > open_.shift(2)) &
                     (close > close.shift(1)) &
                     (close.shift(1) > close.shift(2)))

        self.processed_data['Three_White_Soldiers'] = condition.astype(int)

    #------------------------------
    # Виявлення Three Black Crows
    #------------------------------

    
    def detect_three_black_crows(self):
        "Виявляє Three Black Crows (Три чорні ворони)"
        close = self.data['close']
        open_ = self.data['open']

        condition = ((close < open_) &
                     (close.shift(1) < open_.shift(1)) &
                     (close.shift(2) < open_.shift(2)) &
                     (close < close.shift(1)) &
                     (close.shift(1) < close.shift(2)))

        self.processed_data['Three_Black_Crows'] = condition.astype(int)

    #------------------------------
    # Виявлення Hanging Man
    #------------------------------

    
    def detect_hanging_man(self):
        "Виявляє Hanging Man (Шибеник)"
        body = np.abs(self.data['close'] - self.data['open'])
        # Нижня тінь = мінімум тіла − low (план 1.3.23, та сама помилка, що в молоті)
        shadow_lower = np.minimum(self.data['close'], self.data['open']) - self.data['low']
        shadow_upper = self.data['high'] - np.maximum(self.data['close'], self.data['open'])

        condition = (shadow_lower >= 2 * body) & (shadow_upper <= body) & (body / (self.data['high'] - self.data['low']) >= 0.3)

        self.processed_data['Hanging_Man'] = condition.astype(int)

    #------------------------------
    # Оркестратор
    #------------------------------

    def _get_pattern_methods(self) -> dict:
        "Словник доступних свічкових патернів: {назва в параметрах: метод класу}"
        return {
            'Hammer': self.detect_hammer,
            'Inverted_Hammer': self.detect_inverted_hammer,
            'Shooting_Star': self.detect_shooting_star,
            'Engulfing': self.detect_engulfing,
            'Morning_Star': self.detect_morning_star,
            'Evening_Star': self.detect_evening_star,
            'Piercing_Pattern': self.detect_piercing_pattern,
            'Dark_Cloud_Cover': self.detect_dark_cloud_cover,
            'Three_White_Soldiers': self.detect_three_white_soldiers,
            'Three_Black_Crows': self.detect_three_black_crows,
            'Hanging_Man': self.detect_hanging_man,
        }

    def process_data(self, pattern_params=None) -> dict:
        """
        Обчислює лише ті свічкові патерни, які явно передані в параметрах, із захистом кожного пункту.

        Формат елементів у списку pattern_params:
          - {'name': 'Piercing_Pattern', 'parameters': {'require_gap': True}}
          - або коротко рядком: 'Hammer' (параметри за замовчуванням)
          - або 'all' / ['all'] — порахувати всі доступні патерни за замовчуванням

        :return: {
            'data': self.processed_data,
            'added_columns': [назви порахованих колонок],
            'succeeded': кількість успішно виконаних пунктів,
            'facts': [...],
            'error': [{'pattern': назва, 'message': причина}, ...]
        }
        """
        pattern_methods = self._get_pattern_methods()
        items = pattern_params if pattern_params is not None else self.pattern_params

        facts = []
        errors = []
        added_columns = []
        succeeded = 0

        if items == 'all' or items == ['all']:
            items = [{'name': name, 'parameters': {}} for name in pattern_methods]

        if not items:
            errors.append({
                'pattern': None,
                'message': 'не передано список патернів для розрахунку',
            })
            return {
                'data': self.processed_data,
                'added_columns': added_columns,
                'succeeded': succeeded,
                'facts': facts,
                'error': errors,
            }

        if not isinstance(items, (list, tuple)):
            errors.append({
                'pattern': None,
                'message': 'параметр patterns має бути списком',
            })
            return {
                'data': self.processed_data,
                'added_columns': added_columns,
                'succeeded': succeeded,
                'facts': facts,
                'error': errors,
            }

        for item in items:
            if isinstance(item, str):
                name, params = item, {}
            elif isinstance(item, dict):
                name = item.get('name')
                params = item.get('parameters') if item.get('parameters') is not None else {}
            else:
                errors.append({
                    'pattern': str(item),
                    'message': 'елемент списку має бути словником або рядком',
                })
                continue

            if not name or name not in pattern_methods:
                errors.append({
                    'pattern': name,
                    'message': f"патерн '{name}' не підтримується",
                })
                continue

            if not isinstance(params, dict):
                errors.append({
                    'pattern': name,
                    'message': 'поле parameters має бути словником',
                })
                continue

            cols_before = {c: self.processed_data[c].copy() for c in self.processed_data.columns}
            try:
                pattern_methods[name](**params)
                succeeded += 1
                for col in self.processed_data.columns:
                    if (col not in cols_before or not self.processed_data[col].equals(cols_before[col])) and col not in added_columns:
                        added_columns.append(col)
            except KeyError as e:
                self._rollback_columns(cols_before)
                missing_col = e.args[0] if e.args else str(e)
                errors.append({
                    'pattern': name,
                    'message': f'немає колонки {missing_col}',
                })
            except TypeError as e:
                self._rollback_columns(cols_before)
                errors.append({
                    'pattern': name,
                    'message': f'невірні параметри: {e}',
                })
            except Exception as e:
                self._rollback_columns(cols_before)
                errors.append({
                    'pattern': name,
                    'message': str(e),
                })

        return {
            'data': self.processed_data,
            'added_columns': added_columns,
            'succeeded': succeeded,
            'facts': facts,
            'error': errors,
        }

    def _rollback_columns(self, cols_before: dict):
        "Відкочує частково записані колонки, якщо метод упав посеред розрахунку"
        for col in list(self.processed_data.columns):
            if col not in cols_before:
                self.processed_data.drop(columns=[col], inplace=True)
            else:
                self.processed_data[col] = cols_before[col]
