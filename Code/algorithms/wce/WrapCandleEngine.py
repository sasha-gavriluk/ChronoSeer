import pandas as pd
import numpy as np

class WCE: # Wrap Candle Engine

    #------------------------------
    # Методи розрахунку розкиду (план 1.3.1)
    #------------------------------
    #
    # 'mean'   — як було завжди: центр = середнє вікна,
    #            розкид = середнє абсолютне відхилення від середнього.
    # 'median' — справжня MAD: центр = медіана вікна,
    #            розкид = медіана абсолютних відхилень від медіани.
    #            Стійка до свічок-шпильок: одна шпилька не роздуває
    #            центр і розкид на всі наступні period свічок.
    #
    # Токени двох методів РІЗНІ — змішувати їх в одному ряді не можна.
    #------------------------------

    DEVIATION_METHODS = ('mean', 'median')

    def __init__(self, df: pd.DataFrame, period: int, deviation_method: str = 'mean'):
        if deviation_method not in self.DEVIATION_METHODS:
            raise ValueError(f"deviation_method має бути одним із {self.DEVIATION_METHODS}, а не '{deviation_method}'")
        self.data = df
        self.period = period
        self.deviation_method = deviation_method
        self.equalsloatings_size_percent = 0.1

    #------------------------------
    # Внутрішній метод для обчислення MAD (Median Absolute Deviation)
    #------------------------------

    def _get_numpy_mad(self, x):
        "Обчислення MAD для масиву x"
        mean_val = np.mean(x)
        return np.mean(np.abs(x - mean_val))

    #------------------------------
    # Векторний розрахунок центру й розкиду у ковзному вікні (план 1.3.3)
    #------------------------------
    #
    # Раніше кожна з чотирьох цифр рахувалась через rolling().apply(python-функція):
    # Python викликався окремо для КОЖНОЇ свічки, 4 рази на токен. Тут усі вікна
    # береться одним numpy-масивом (sliding_window_view) і рахуються разом —
    # результат той самий, швидкість у десятки разів вища.
    #------------------------------

    @staticmethod
    def _rolling_center_spread(values, period: int, method: str = 'mean'):
        """
        Центр і розкид у вікні з `period` останніх значень, включно з поточним.

        :param method: 'mean' — середнє / середнє абс. відхилення;
                       'median' — медіана / медіана абс. відхилень (MAD)
        :return: (center, spread) — масиви довжини len(values); перші period-1 — NaN
        """
        x = np.asarray(values, dtype=float)
        n = len(x)
        center = np.full(n, np.nan)
        spread = np.full(n, np.nan)
        if period <= 0 or n < period:
            return center, spread

        windows = np.lib.stride_tricks.sliding_window_view(x, period)
        if method == 'median':
            w_center = np.median(windows, axis=1)
            w_spread = np.median(np.abs(windows - w_center[:, None]), axis=1)
        else:
            w_center = windows.mean(axis=1)
            w_spread = np.abs(windows - w_center[:, None]).mean(axis=1)

        center[period - 1:] = w_center
        spread[period - 1:] = w_spread
        return center, spread

    def _deviation_digit(self, size, period: int) -> list:
        "Цифра 1..9 відхилення значення від центру вікна: 5 + (значення − центр) / розкид"
        size = pd.Series(size).reset_index(drop=True)
        center, spread = self._rolling_center_spread(size.values, period, self.deviation_method)

        with np.errstate(divide='ignore', invalid='ignore'):
            raw_score = 5 + np.where(spread != 0, (size.values - center) / spread, 0)

        # ПРОГРІВ (план 1.3.2). Раніше тут стояло fillna(0) → clip(1, 9), і кожна
        # свічка з неповним вікном отримувала цифру 1 — фальшиві токени «1111»
        # на початку кожного ряду (аномалія |1−5|×4 = 16 і хибний сигнал).
        # Тепер неповне вікно лишається NaN, і get_combined_sequence_v2
        # ставить на цю свічку N0000, як і задумано
        deviation = pd.Series(raw_score).round().clip(1, 9)
        return deviation.tolist()

    #------------------------------
    # Буквенний-численний символ. Перший
    #------------------------------

    #------------------------------
    # Метод перетворення даних в B (Buy), S (Sell), D (Dodji) (Варіант 2)
    #------------------------------

    
    def _transform_to_bsd_v2(self, custom_period=None): 
        "Параметри: custom_period - необов'язковий параметр для вказівки власного періоду замість стандартного"

        last_body_size = (self.data['close'] - self.data['open']).abs()
        last_total_size = self.data['high'] - self.data['low']

        is_dodj = last_body_size <= (self.equalsloatings_size_percent * last_total_size)
        is_bullish = self.data['close'] > self.data['open']
        is_bearish = self.data['close'] < self.data['open']

        conditions = [is_dodj, is_bullish, is_bearish]
        choices = ['D', 'B', 'S']

        bsd_sequence = np.select(conditions, choices, default='N')
        return bsd_sequence.tolist()
    
    #------------------------------
    # Буквенний-численний символ. Другий
    #------------------------------

    #------------------------------
    # Метод перетворення середнього відхилення тіла січки від вікна (Варіант 2)
    #------------------------------

    
    def _transform_body_deviation_v2(self, custom_period=None):
        "Параметри: custom_period - необов'язковий параметр для вказівки власного періоду замість стандартного"
        period = custom_period if custom_period is not None else self.period

        body_size = (self.data['close'] - self.data['open']).abs()
        return self._deviation_digit(body_size, period)
    
    #------------------------------
    # Буквенний-численний символ. Третій 
    #------------------------------

    #------------------------------
    # Метод перетворення середнього відхилення тіні свічки від вікна (Варіант 2)
    #------------------------------

    
    def _transform_shadow_deviation_v2(self, custom_period=None):
        "Параметри: custom_period - необов'язковий параметр для вказівки власного періоду замість стандартного"
        period = custom_period if custom_period is not None else self.period

        body_size = (self.data['close'] - self.data['open']).abs()
        total_size = self.data['high'] - self.data['low']
        shadow_size = total_size - body_size

        return self._deviation_digit(shadow_size, period)
    
    #------------------------------
    # Буквенний-численний символ. Четвертий
    #------------------------------

    #------------------------------
    # Метод перетворення різниці маштабу ціни свічки від вікна (Варіант 2)
    #------------------------------ 

    
    def _transform_price_scale_deviation_v2(self, custom_period=None):
        "Параметри: custom_period - необов'язковий параметр для вказівки власного періоду замість стандартного"
        period = custom_period if custom_period is not None else self.period

        price_scale = self.data['high'] - self.data['low']

        return self._deviation_digit(price_scale, period)
    
    #------------------------------
    # Буквенний-численний символ. П'ятий (Об'єм)
    #------------------------------

    #------------------------------
    # Метод перетворення середнього відхилення об'єму свічки від вікна (Варіант 2)
    #------------------------------ 

    
    def _transform_volume_deviation_v2(self, custom_period=None):
        "Параметри: custom_period - необов'язковий параметр для вказівки власного періоду замість стандартного"
        period = custom_period if custom_period is not None else self.period

        vol_col = 'volume' if 'volume' in self.data.columns else 'tick_volume'
        if vol_col in self.data.columns:
            volume_size = self.data[vol_col]
        else:
            # Fallback якщо об'єму немає — повертаємо 5 (норма)
            return [5] * len(self.data)

        return self._deviation_digit(volume_size, period)
    
    #------------------------------
    # Метод поєднання всіх символів в один рядок
    #------------------------------

    
    def get_combined_sequence_v2(self):
        "Параметри: немає. Використовує стандартний період, але можна викликати внутрішні методи з власним періодом для отримання окремих послідовностей"
        bsd_sequence = self._transform_to_bsd_v2()
        body_deviation_sequence = self._transform_body_deviation_v2()
        shadow_deviation_sequence = self._transform_shadow_deviation_v2()
        price_scale_deviation_sequence = self._transform_price_scale_deviation_v2()
        volume_deviation_sequence = self._transform_volume_deviation_v2()

        combined_sequence = []
        for i in range(len(bsd_sequence)):
            # Перевіряємо, чи є NaN хоча б в одному розрахунку відхилення
            if pd.isna(body_deviation_sequence[i]) or pd.isna(shadow_deviation_sequence[i]) or pd.isna(price_scale_deviation_sequence[i]) or pd.isna(volume_deviation_sequence[i]):
                combined_sequence.append("N0000") # Явний маркер відсутності даних
            else:
                # Якщо дані є, збираємо токен (перетворюючи цифри на int)
                combined_symbol = f"{bsd_sequence[i]}{int(body_deviation_sequence[i])}{int(shadow_deviation_sequence[i])}{int(price_scale_deviation_sequence[i])}{int(volume_deviation_sequence[i])}"
                combined_sequence.append(combined_symbol)

        return combined_sequence

#==============================
# Розбір і порівняння токенів WCE — єдине місце (план 1.3.4)
#==============================
#
# Раніше той самий розбір був написаний у 4 місцях (NGramPredictor,
# NGramAnalyzer, обидва детектори аномалій), а порівняння «схожі з допуском» —
# у 3 (NGramPredictor, NGramAnalyzer, AlgorithmProcessor). Копії вже почали
# розходитись. Тепер усі викликають ці функції.
#==============================

def parse_token(token):
    """
    'B6545' -> ('B', 6, 5, 4, 5); 'B655' -> ('B', 6, 5, 5) (старий формат без об'єму).

    Токен без даних ('N0000', 'nan', коротший за 4 символи) повертається
    рядком як є — так його відрізняють від повноцінного токена.
    """
    t = str(token)
    if "N" in t or len(t) < 4:
        return t
    try:
        if len(t) >= 5:
            return (t[0], int(t[1]), int(t[2]), int(t[3]), int(t[4]))
        return (t[0], int(t[1]), int(t[2]), int(t[3]))
    except ValueError:
        return t


def token_direction(parsed):
    "Напрям розібраного токена: 'B' / 'S' / 'D', для токена без даних — сам рядок"
    return parsed[0] if isinstance(parsed, tuple) else parsed


def token_anomaly(parsed) -> int:
    "Сума відхилень цифр від норми 5: |тіло−5| + |тінь−5| + |розмах−5| + |об'єм−5|. Без даних — 0"
    if not isinstance(parsed, tuple):
        return 0
    digits = list(parsed[1:5])
    if len(digits) == 3:
        digits.append(5)  # старий формат без об'єму — об'єм вважається нормою
    return sum(abs(d - 5) for d in digits)


def is_similar(pt1, pt2, tolerance: int = 1) -> bool:
    """
    Чи схожі два РОЗІБРАНІ токени: той самий напрям і кожна цифра відрізняється
    не більше ніж на tolerance. П'ята цифра (об'єм) порівнюється, якщо є в обох.
    Токени без даних схожі лише тоді, коли збігаються дослівно.
    """
    if type(pt1) != type(pt2):
        return False
    if not isinstance(pt1, tuple):
        return pt1 == pt2
    if pt1[0] != pt2[0]:
        return False
    for i in (1, 2, 3):
        if abs(pt1[i] - pt2[i]) > tolerance:
            return False
    if len(pt1) > 4 and len(pt2) > 4 and abs(pt1[4] - pt2[4]) > tolerance:
        return False
    return True


def is_similar_history(history1, history2, tolerance: int = 1) -> bool:
    "Чи схожі дві послідовності розібраних токенів однакової довжини"
    if len(history1) != len(history2):
        return False
    return all(is_similar(a, b, tolerance) for a, b in zip(history1, history2))
