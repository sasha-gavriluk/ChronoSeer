import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from algorithms.wce.WrapCandleEngine import WCE
import core.Config as Config

class AlgorithmProcessor:
    """
    Клас для алгоритмічної обробки та розрахунку рівнів і структур.

    ОДНА ПРИЧИННА ВЕРСІЯ (план 1.3.26). Раніше було два класи: цей (з підгляданням
    у майбутнє) і BacktestAlgorithmProcessor (частково виправлений). Жива торгівля
    й бектест мусять виконувати ОДИН і той самий код — інакше бектест нічого не
    каже про живу торгівлю. Усе, що тут рахується, проходить тест обрізання
    (tests/LookaheadTest.py, план 1.3.35).
    """

    #------------------------------
    # Ініціалізація
    #------------------------------

    def __init__(self, data: pd.DataFrame, processed_data: pd.DataFrame, algorithm_params=None, fractal_window=2):
        self.data = data
        self.processed_data = processed_data
        self.algorithm_params = algorithm_params if algorithm_params is not None else []
        self.fractal_window = fractal_window

    #------------------------------
    # Справжні фрактали з затримкою підтвердження (план 1.3.28)
    #------------------------------
    #
    # Фрактал — екстремум, вищий (нижчий) за `window` свічок З ОБОХ БОКІВ.
    # Тому він стає ВІДОМИМ лише через `window` свічок після самого екстремуму.
    # Результат записується на свічку ПІДТВЕРДЖЕННЯ (k + window), а ціна — ціна
    # екстремуму (свічка k). Так нічого не відомо раніше, ніж у живій торгівлі.
    #
    # Раніше: базова версія дивилась у майбутнє (shift(-1), shift(-2)), а
    # «бектестова» рахувала high == максимум останніх w+1 свічок — це не фрактал,
    # а «новий локальний максимум» (38% свічок, на тренді — кожна).
    #------------------------------

    @staticmethod
    def _confirmed_swings(highs, lows, window: int) -> tuple:
        """
        :return: (high_confirmed, low_confirmed, high_price, low_price) — масиви довжини n.
                 high_confirmed[i] = True: на свічці i підтвердився фрактал-максимум
                 свічки i − window з ціною high_price[i]
        """
        h = np.asarray(highs, dtype=float)
        l = np.asarray(lows, dtype=float)
        n = len(h)
        high_conf = np.zeros(n, dtype=bool)
        low_conf = np.zeros(n, dtype=bool)
        high_price = np.full(n, np.nan)
        low_price = np.full(n, np.nan)
        w = int(window)
        if w < 1 or n < 2 * w + 1:
            return high_conf, low_conf, high_price, low_price

        win = np.lib.stride_tricks.sliding_window_view(h, 2 * w + 1)
        center = win[:, w]
        others = np.delete(win, w, axis=1)
        is_high = center > others.max(axis=1)

        win_l = np.lib.stride_tricks.sliding_window_view(l, 2 * w + 1)
        center_l = win_l[:, w]
        others_l = np.delete(win_l, w, axis=1)
        is_low = center_l < others_l.min(axis=1)

        # Вікно j охоплює свічки j..j+2w, екстремум — j+w, підтвердження — j+2w
        confirm_idx = np.arange(2 * w, n)
        high_conf[confirm_idx] = is_high
        low_conf[confirm_idx] = is_low
        high_price[confirm_idx[is_high]] = center[is_high]
        low_price[confirm_idx[is_low]] = center_l[is_low]
        return high_conf, low_conf, high_price, low_price

    #------------------------------
    # NGram Прогнози (AI)
    #------------------------------

    
    def add_ngram_predictions(self, wce_column=None, ngram_length=3, prediction_road=1, train_data: pd.DataFrame = None):
        """
        Метод для генерування сигналів на основі NGramAnalyzer.

        :param train_data: НАВЧАЛЬНИЙ відрізок із колонкою wce_column (план 1.3.14).
                           Без нього сигнали не рахуються: раніше аналізатор вчився на
                           тих самих даних, на яких потім давав сигнали
        """
        wce_column = wce_column or f"WCE_{Config.DOWNLOAD_WCE_PERIOD}"
        if train_data is None:
            print("add_ngram_predictions: не передано train_data — навчання на тих самих даних вимкнено (план 1.3.14)")
            return
        from algorithms.ngram.NGramAnalyzer import NGramAnalyzer
        from algorithms.wce.WrapCandleEngine import WCE
        
        if wce_column not in self.processed_data.columns and wce_column not in self.data.columns:
            period_str = wce_column.split('_')[-1]
            period = int(period_str) if period_str.isdigit() else int(Config.DOWNLOAD_WCE_PERIOD)
            wce = WCE(self.data, period=period)
            self.processed_data[wce_column] = wce.get_combined_sequence_v2()
            
        wce_series = self.processed_data[wce_column] if wce_column in self.processed_data.columns else self.data[wce_column]
        
        try:
            analyzer = NGramAnalyzer(db_manager=None, table_name=None, ngram_length=ngram_length, prediction_road=prediction_road, data_df=train_data, wce_column_name=wce_column)
        except Exception as e:
            print(f"Помилка ініціалізації NGramAnalyzer: {e}. Переконайтесь, що файл прогнозів існує.")
            return

        # Сигнал — через сам аналізатор (контракт check_signal, план 1.3.32).
        # Раніше тут була копія його логіки, яка ще й інакше трактувала прогноз
        # на кілька токенів (брала лише перший токен замість консенсусу дороги)
        signal_map = {'BUY': 1, 'SELL': -1}
        signals = []
        for token in wce_series:
            if not isinstance(token, str):
                signals.append(0)
                continue
            window = pd.DataFrame({wce_column: [token]})
            signals.append(signal_map.get(analyzer.check_signal(window), 0))
            
        self.processed_data[f'NGRAM_ROAD_{prediction_road}'] = signals

    #------------------------------
    # WCE Anomaly Detector
    #------------------------------
    
    
    def add_wce_anomaly(self, wce_column=None, peak_threshold=6, norm_threshold=3):
        "Відстежує аномалії WCE токенів (ефект розтягнутої гумки)"
        wce_column = wce_column or f"WCE_{Config.DOWNLOAD_WCE_PERIOD}"
        from algorithms.wce.WrapCandleEngine import WCE
        from algorithms.wce.WCEAnomalyDetector import WCEAnomalyDetector
        
        if wce_column not in self.processed_data.columns and wce_column not in self.data.columns:
            period_str = wce_column.split('_')[-1]
            period = int(period_str) if period_str.isdigit() else int(Config.DOWNLOAD_WCE_PERIOD)
            wce = WCE(self.data, period=period)
            self.processed_data[wce_column] = wce.get_combined_sequence_v2()
            
        data_to_use = self.processed_data if wce_column in self.processed_data.columns else self.data
        
        detector = WCEAnomalyDetector(data_to_use, wce_column, peak_threshold, norm_threshold)
        signals = detector.calculate()
        
        col_name = f'WCE_ANOMALY_{peak_threshold}_{norm_threshold}'
        self.processed_data[col_name] = signals
        
    
    def add_wce_trend_exhaustion(self, wce_column=None, peak_threshold=15, norm_threshold=3):
        "Відстежує кумулятивні аномалії WCE токенів (параболічне виснаження)"
        wce_column = wce_column or f"WCE_{Config.DOWNLOAD_WCE_PERIOD}"
        from algorithms.wce.WrapCandleEngine import WCE
        from algorithms.wce.WCEAnomalyDetector import WCETrendExhaustionDetector
        
        if wce_column not in self.processed_data.columns and wce_column not in self.data.columns:
            period_str = wce_column.split('_')[-1]
            period = int(period_str) if period_str.isdigit() else int(Config.DOWNLOAD_WCE_PERIOD)
            wce = WCE(self.data, period=period)
            self.processed_data[wce_column] = wce.get_combined_sequence_v2()
            
        data_to_use = self.processed_data if wce_column in self.processed_data.columns else self.data
        
        detector = WCETrendExhaustionDetector(data_to_use, wce_column, peak_threshold, norm_threshold)
        signals = detector.calculate()
        
        col_name = f'WCE_TREND_EXHAUSTION_{peak_threshold}_{norm_threshold}'
        self.processed_data[col_name] = signals

    #------------------------------
    # Розрахунок levels
    #------------------------------

    #------------------------------
    # Рівні лише з даних до поточної свічки (план 1.3.27)
    #------------------------------
    #
    # Раніше всі рівні за ВСЮ історію (піки, фрактали, півоти всіх свічок,
    # Фібоначчі з ОСТАННІХ 100 свічок набору) зливались в один список, і
    # Near_Resistance для КОЖНОЇ свічки рахувався з нього: свічка 2021 року
    # «знала» рівні 2026-го. Тест обрізання це підтверджував.
    #
    # Тепер на кожній свічці t:
    #   - накопичені рівні — фрактали й піки, ПІДТВЕРДЖЕНІ не пізніше t
    #     (старіння: лише LEVELS_MEMORY останніх підтверджених);
    #   - тимчасові рівні — півоти попередньої свічки й Фібоначчі з LEVELS_FIBO_LOOKBACK
    #     свічок до t включно;
    #   - кластери з допуском LEVELS_MERGE_TOLERANCE; значущий — куди злилось щонайменше
    #     LEVELS_MIN_METHODS сирих рівнів.
    #------------------------------

    LEVELS_MERGE_TOLERANCE = 0.005   # що вважати одним рівнем (0.5%)
    LEVELS_NEAR_TOLERANCE = 0.0005   # «ціна біля рівня» (0.05%)
    LEVELS_MIN_METHODS = 2           # скільки сирих рівнів має злитись у значущий
    LEVELS_MEMORY = 300              # скільки останніх підтверджених рівнів пам'ятати
    LEVELS_FIBO_LOOKBACK = 100       # вікно для Фібоначчі
    FIBO_RATIOS = (0.236, 0.382, 0.5, 0.618, 0.786)

    @staticmethod
    def _significant_clusters(levels: np.ndarray, tolerance: float, min_count: int) -> np.ndarray:
        "Кластеризація відсортованих рівнів (як _cluster_levels) і відбір кластерів розміром >= min_count"
        if levels.size == 0:
            return levels
        levels = np.sort(levels)
        result = []
        k = 0
        n = levels.size
        while k < n:
            base = levels[k]
            limit = base + abs(base) * tolerance if base != 0 else base + tolerance
            m = k
            while m < n and levels[m] <= limit:
                m += 1
            if m - k >= min_count:
                result.append(levels[k:m].mean())
            k = m
        return np.asarray(result)

    
    def calculate_levels(self):
        "Розрахунок ключових рівнів (підтримка/опір) лише з того, що відомо на кожній свічці"
        highs = self.data['high'].values.astype(float)
        lows = self.data['low'].values.astype(float)
        closes = self.data['close'].values.astype(float)
        n = len(closes)

        # Джерела накопичених рівнів — підтверджені фрактали й піки (1.3.28)
        fh, fl, fh_p, fl_p = self._confirmed_swings(highs, lows, self.fractal_window)
        ph, pl, ph_p, pl_p = self._confirmed_swings(highs, lows, 5)
        self.processed_data['Fractal_High'] = fh
        self.processed_data['Fractal_Low'] = fl
        self.processed_data['Peak_High'] = ph
        self.processed_data['Peak_Low'] = pl

        # Півоти попередньої свічки
        prev_h = np.r_[np.nan, highs[:-1]]
        prev_l = np.r_[np.nan, lows[:-1]]
        prev_c = np.r_[np.nan, closes[:-1]]
        pivot = (prev_h + prev_l + prev_c) / 3
        r1, s1 = 2 * pivot - prev_l, 2 * pivot - prev_h
        r2, s2 = pivot + (prev_h - prev_l), pivot - (prev_h - prev_l)

        # Фібоначчі з вікна до t включно
        look = self.LEVELS_FIBO_LOOKBACK
        roll_high = pd.Series(highs).rolling(look, min_periods=1).max().values
        roll_low = pd.Series(lows).rolling(look, min_periods=1).min().values

        res_memory, sup_memory = [], []
        near_res = np.zeros(n, dtype=bool)
        near_sup = np.zeros(n, dtype=bool)
        nearest_res = np.full(n, np.nan)
        nearest_sup = np.full(n, np.nan)
        tol_merge, tol_near, min_count = self.LEVELS_MERGE_TOLERANCE, self.LEVELS_NEAR_TOLERANCE, self.LEVELS_MIN_METHODS

        for t in range(n):
            if fh[t]: res_memory.append(fh_p[t])
            if ph[t]: res_memory.append(ph_p[t])
            if fl[t]: sup_memory.append(fl_p[t])
            if pl[t]: sup_memory.append(pl_p[t])
            if len(res_memory) > self.LEVELS_MEMORY: res_memory = res_memory[-self.LEVELS_MEMORY:]
            if len(sup_memory) > self.LEVELS_MEMORY: sup_memory = sup_memory[-self.LEVELS_MEMORY:]

            diff = roll_high[t] - roll_low[t]
            fibo_res = [roll_high[t] - diff * r for r in self.FIBO_RATIOS]
            fibo_sup = [roll_low[t] + diff * r for r in self.FIBO_RATIOS]

            temp_res = [x for x in (r1[t], r2[t]) if not np.isnan(x)] + fibo_res
            temp_sup = [x for x in (s1[t], s2[t]) if not np.isnan(x)] + fibo_sup

            sig_res = self._significant_clusters(np.asarray(res_memory + temp_res, dtype=float), tol_merge, min_count)
            sig_sup = self._significant_clusters(np.asarray(sup_memory + temp_sup, dtype=float), tol_merge, min_count)

            price = closes[t]
            if sig_res.size:
                near_res[t] = bool((np.abs((price - sig_res) / sig_res) <= tol_near).any())
                above = sig_res[sig_res > price]
                nearest_res[t] = above.min() if above.size else np.nan
            if sig_sup.size:
                near_sup[t] = bool((np.abs((price - sig_sup) / sig_sup) <= tol_near).any())
                below = sig_sup[sig_sup < price]
                nearest_sup[t] = below.max() if below.size else np.nan

        # Рівні на останній свічці — для зовнішнього використання (як раніше)
        self.significant_resistances = pd.Index(sig_res if n else [])
        self.significant_supports = pd.Index(sig_sup if n else [])

        self.processed_data['Near_Resistance'] = near_res
        self.processed_data['Near_Support'] = near_sup
        self.processed_data['Nearest_Resistance_Price'] = nearest_res
        self.processed_data['Nearest_Support_Price'] = nearest_sup

    #------------------------------
    # Внутрішні методи обробки рівнів
    #------------------------------

    def _is_near_level(self, price, levels, tolerance=0.0005):
        "Перевірка чи ціна знаходиться близько до рівня"
        return any(abs((price - level) / level) <= tolerance for level in levels)

    def _find_peaks_levels(self, prominence=1, distance=5):
        """
        Рівні з ширших екстремумів: фрактал з вікном `distance` з обох боків.
        Рівень відомий з моменту підтвердження (план 1.3.28). Раніше —
        scipy.find_peaks по всьому ряду, тобто з майбутнім.

        Також пише колонки Peak_High / Peak_Low (на свічці підтвердження).
        :return: (опори, підтримки) — Series цін з індексом свічки підтвердження
        """
        hc, lc, hp, lp = self._confirmed_swings(self.data['high'].values, self.data['low'].values, distance)
        index = self.data.index
        self.processed_data['Peak_High'] = hc
        self.processed_data['Peak_Low'] = lc
        return pd.Series(hp[hc], index=index[hc]), pd.Series(lp[lc], index=index[lc])

    def _find_fractal_levels(self):
        """
        Рівні з фракталів (вікно self.fractal_window з обох боків), відомі з моменту
        підтвердження (план 1.3.28). Раніше — shift(-1), shift(-2), тобто з майбутнім.

        Також пише колонки Fractal_High / Fractal_Low (на свічці підтвердження).
        :return: (опори, підтримки) — Series цін з індексом свічки підтвердження
        """
        hc, lc, hp, lp = self._confirmed_swings(self.data['high'].values, self.data['low'].values, self.fractal_window)
        index = self.data.index
        self.processed_data['Fractal_High'] = hc
        self.processed_data['Fractal_Low'] = lc
        return pd.Series(hp[hc], index=index[hc]), pd.Series(lp[lc], index=index[lc])

    # Залишаємо публічними, оскільки вони можуть викликатись з BacktestAlgorithmProcessor
    def calculate_pivot_points(self):
        "Розрахунок Pivot Points"
        high = self.data['high'].shift(1)
        low = self.data['low'].shift(1)
        close = self.data['close'].shift(1)

        pivot = (high + low + close) / 3
        resistance1 = (2 * pivot) - low
        support1 = (2 * pivot) - high
        resistance2 = pivot + (high - low)
        support2 = pivot - (high - low)

        resistance_levels = pd.concat([resistance1, resistance2]).dropna()
        support_levels = pd.concat([support1, support2]).dropna()

        return resistance_levels, support_levels

    # calculate_fibonacci_levels прибрано (план 1.3.26): брав Фібоначчі з ОСТАННІХ 100 свічок
    # усього набору — тобто з майбутнього для будь-якої ранішої свічки. Причинний
    # Фібоначчі (з вікна до кожної свічки) — у calculate_levels.

    def _combine_levels(self, resistance_levels_list, support_levels_list, clustering_tolerance=0.005):
        """
        Об'єднання та кластеризація рівнів.

        :return: (кластери опору, кластери підтримки, розміри опору, розміри підтримки)
                 Розміри потрібні для _find_significant_levels — без них відібрати
                 значущі рівні неможливо.
        """
        all_resistances = pd.concat(resistance_levels_list)
        all_supports = pd.concat(support_levels_list)

        resistance_clusters, resistance_counts = self._cluster_levels(
            all_resistances, clustering_tolerance, return_counts=True)
        support_clusters, support_counts = self._cluster_levels(
            all_supports, clustering_tolerance, return_counts=True)

        return resistance_clusters, support_clusters, resistance_counts, support_counts

    def _cluster_levels(self, levels, tolerance, return_counts=False):
        """
        Кластеризація близьких рівнів.

        :param return_counts: True — повернути ще й РОЗМІР кожного кластера, тобто
                              скільки сирих рівнів у нього злилось. Саме цей розмір
                              і означає «рівень підтверджений кількома методами»;
                              без нього відібрати значущі рівні неможливо.
        """
        levels = levels.dropna().sort_values().reset_index(drop=True)
        clustered_levels = []
        counts = []

        while not levels.empty:
            level = levels.iloc[0]
            if level == 0:
                close_levels = levels[np.abs(levels - level) <= tolerance]
            else:
                close_levels = levels[np.abs((levels - level) / level) <= tolerance]
            clustered_level = close_levels.mean()
            clustered_levels.append(clustered_level)
            counts.append(len(close_levels))
            levels = levels.drop(close_levels.index).reset_index(drop=True)

        if return_counts:
            return pd.Series(clustered_levels), pd.Series(counts)
        return pd.Series(clustered_levels)

    def _find_significant_levels(self, resistance_clusters, support_clusters, methods_count,
                                 resistance_counts=None, support_counts=None):
        """
        Фільтрація найбільш значущих рівнів: лишаємо ті, у які злилось щонайменше
        methods_count сирих рівнів (тобто рівень підтвердили кілька методів).

        :param resistance_counts: розміри кластерів опору з _cluster_levels(return_counts=True)
        :param support_counts: те саме для підтримок
        """
        def pick(clusters, sizes):
            clusters = pd.Series(clusters).reset_index(drop=True)
            if clusters.empty:
                return pd.Index([])
            if sizes is None:
                # Запасний шлях, якщо розміри не передали: рахуємо повтори однакових
                # значень. Після усереднення в _cluster_levels кожне значення унікальне,
                # тож цей шлях нічого не відбере — див. журнал змін унизу файлу.
                sizes = clusters.map(clusters.value_counts())
            sizes = pd.Series(sizes).reset_index(drop=True)
            return pd.Index(clusters[sizes.values >= methods_count])

        return (pick(resistance_clusters, resistance_counts),
                pick(support_clusters, support_counts))
    
    #------------------------------
    # Виявлення Market Structure
    #------------------------------

    
    def detect_market_structure(self, swing_window=None):
        """
        Структура ринку (HH / HL / LH / LL), BOS, CHoCH і зняття ліквідності — без підглядання.

        ЩО ЗМІНИЛОСЬ (план 1.3.29):
          - максимум порівнюється з ПОПЕРЕДНІМ МАКСИМУМОМ, мінімум — з попереднім
            мінімумом (раніше базова версія порівнювала закриття з останньою точкою
            БУДЬ-ЯКОГО типу: на випадковому ряді 226 HH проти 69 LH);
          - мітки Market_Structure_Point / Market_Structure_Type / Highs_Lows пишуться
            на свічку ПІДТВЕРДЖЕННЯ свінгу (екстремум + swing_window свічок), а не на
            свічку екстремуму — раніше правило, що читало ці колонки, бачило свінг
            на swing_window свічок раніше, ніж він стає відомим;
          - BOS / CHoCH / Sweep рахуються тут же, на кожній свічці лише з уже
            підтверджених свінгів (логіка з колишнього BacktestAlgorithmProcessor).
        Колонка Swing_Price — ціна підтвердженого свінгу на свічці підтвердження.

        :param swing_window: свічок з кожного боку екстремуму. None — self.fractal_window
        """
        w = int(swing_window or self.fractal_window)
        highs = self.data['high'].values.astype(float)
        lows = self.data['low'].values.astype(float)
        closes = self.data['close'].values.astype(float)
        n = len(highs)

        high_conf, low_conf, high_price, low_price = self._confirmed_swings(highs, lows, w)

        ms_point = [None] * n
        ms_type = [None] * n
        swing_price = np.full(n, np.nan)
        hl_flags = np.zeros(n, dtype=int)
        bos = np.zeros(n, dtype=bool)
        choch = np.zeros(n, dtype=bool)
        sweep_high = np.zeros(n, dtype=bool)
        sweep_low = np.zeros(n, dtype=bool)

        active_swing_high = np.nan
        active_swing_low = np.nan
        prev_peak = np.nan
        prev_valley = np.nan
        trend_dir = None

        for i in range(n):
            # 1. Свінги, що підтвердились на цій свічці (відомі лише з цієї миті)
            if high_conf[i]:
                peak = high_price[i]
                ms_point[i] = 'swing_high'
                swing_price[i] = peak
                if np.isnan(prev_peak) or peak != prev_peak:
                    if np.isnan(prev_peak) or peak > prev_peak:
                        ms_type[i] = 'HH'
                        hl_flags[i] = 1
                    else:
                        ms_type[i] = 'LH'
                        hl_flags[i] = -1
                    prev_peak = peak
                active_swing_high = peak

            if low_conf[i]:
                valley = low_price[i]
                ms_point[i] = 'swing_low'
                swing_price[i] = valley
                if np.isnan(prev_valley) or valley != prev_valley:
                    if np.isnan(prev_valley) or valley < prev_valley:
                        ms_type[i] = 'LL'
                        hl_flags[i] = -1
                    else:
                        ms_type[i] = 'HL'
                        hl_flags[i] = 1
                    prev_valley = valley
                active_swing_low = valley

            curr_high, curr_low, curr_close = highs[i], lows[i], closes[i]

            # 2. Зняття ліквідності: прокол свінгу тінню з закриттям назад
            if not np.isnan(active_swing_high) and curr_high > active_swing_high and curr_close <= active_swing_high:
                sweep_high[i] = True
            if not np.isnan(active_swing_low) and curr_low < active_swing_low and curr_close >= active_swing_low:
                sweep_low[i] = True

            # 3. Пробій структури закриттям: у бік тренду — BOS, проти тренду — CHoCH
            if not np.isnan(active_swing_high) and curr_close > active_swing_high:
                if trend_dir == 'downtrend':
                    choch[i] = True
                else:
                    bos[i] = True
                trend_dir = 'uptrend'
                active_swing_high = np.nan

            if not np.isnan(active_swing_low) and curr_close < active_swing_low:
                if trend_dir == 'uptrend':
                    choch[i] = True
                else:
                    bos[i] = True
                trend_dir = 'downtrend'
                active_swing_low = np.nan

        self.processed_data['Market_Structure_Point'] = ms_point
        self.processed_data['Market_Structure_Type'] = ms_type
        self.processed_data['Swing_Price'] = swing_price
        self.processed_data['Highs_Lows'] = hl_flags
        self.processed_data['BOS'] = bos
        self.processed_data['CHoCH'] = choch
        self.processed_data['Sweep_High'] = sweep_high
        self.processed_data['Sweep_Low'] = sweep_low

    #------------------------------
    # Виявлення BOS та CHoCH
    #------------------------------

    
    def detect_bos_choch(self):
        """
        BOS і CHoCH рахуються в detect_market_structure — разом зі свінгами, на кожній
        свічці лише з уже підтверджених (план 1.3.30). Якщо структуру ще не порахували —
        рахуємо її тут.

        Раніше тут була окрема версія, де BOS не спрацьовував НІКОЛИ: last_hh оновлювався
        ДО перевірки «ціна > last_hh», тож умова завжди була хибна.
        """
        if 'BOS' not in self.processed_data.columns or 'CHoCH' not in self.processed_data.columns:
            self.detect_market_structure()

    #------------------------------
    # Виявлення Liquidity Sweep
    #------------------------------

    
    def detect_liquidity_sweep(self, swing_window=None, tolerance=0.0005):
        """
        Зняття ліквідності рахується в detect_market_structure: прокол підтвердженого свінгу
        тінню з закриттям назад (план 1.3.30). Якщо структуру ще не порахували — рахуємо тут.

        Раніше тут була окрема версія, що не спрацьовувала НІКОЛИ (вікно містило саму
        свічку, а вона не може бути більшою за максимум, що включає її) і ще й дивилась
        на swing_window свічок уперед.
        """
        if 'Sweep_High' not in self.processed_data.columns or 'Sweep_Low' not in self.processed_data.columns:
            self.detect_market_structure(swing_window)

    #------------------------------
    # Виявлення Order Blocks
    #------------------------------

    
    def detect_order_blocks(self, body_threshold=0.5, min_body_size=0.0001, max_lifetime=20, min_gap_ratio=0.0001):
        """
        Виявлення Order Blocks (остання протилежна свічка перед імпульсом).

        Параметри тепер працюють (план 1.3.31; раніше body_threshold і min_body_size
        не використовувались, а поріг гепу був зашитий як 0.0001):
        :param body_threshold: імпульсна свічка — тіло >= body_threshold × її розмах
        :param min_body_size: свічка ордер-блоку — тіло / ціна >= min_body_size
        :param max_lifetime: скільки свічок ордер-блок активний
        :param min_gap_ratio: мінімальний геп імпульсу (як у FVG), частка ціни

        Цикл лишається: активні блоки й їх «відпрацювання» — послідовний стан.
        """
        open_ = self.data['open'].values
        close = self.data['close'].values
        high = self.data['high'].values
        low = self.data['low'].values
        
        n = len(self.data)
        ob_up_signals = np.zeros(n, dtype=bool)
        ob_down_signals = np.zeros(n, dtype=bool)
        
        active_bullish_obs = []
        active_bearish_obs = []
        
        last_bearish_idx = -1
        last_bullish_idx = -1
        
        for i in range(2, n):
            curr_open = open_[i]
            curr_close = close[i]
            curr_high = high[i]
            curr_low = low[i]
            
            active_bullish_obs = [ob for ob in active_bullish_obs if i - ob[2] <= max_lifetime]
            active_bearish_obs = [ob for ob in active_bearish_obs if i - ob[2] <= max_lifetime]
            
            if curr_close < curr_open:
                last_bearish_idx = i
            elif curr_close > curr_open:
                last_bullish_idx = i
                
            mitigated_bullish_idx = []
            for idx, ob in enumerate(active_bullish_obs):
                ob_high, ob_low, _ = ob
                if curr_low <= ob_high:
                    ob_up_signals[i] = True
                    mitigated_bullish_idx.append(idx)
                    
            for idx in reversed(mitigated_bullish_idx):
                active_bullish_obs.pop(idx)
                
            mitigated_bearish_idx = []
            for idx, ob in enumerate(active_bearish_obs):
                ob_high, ob_low, _ = ob
                if curr_high >= ob_low:
                    ob_down_signals[i] = True
                    mitigated_bearish_idx.append(idx)
                    
            for idx in reversed(mitigated_bearish_idx):
                active_bearish_obs.pop(idx)
                
            prev_high = high[i-2]
            prev_low = low[i-2]
            
            gap_up = curr_low > prev_high
            gap_down = curr_high < prev_low
            price = curr_close

            curr_range = curr_high - curr_low
            impulse = curr_range > 0 and abs(curr_close - curr_open) >= body_threshold * curr_range

            def big_enough(idx):
                return abs(close[idx] - open_[idx]) / close[idx] >= min_body_size if close[idx] else False

            if impulse and gap_up and (curr_low - prev_high) / price > min_gap_ratio:
                if last_bearish_idx != -1 and last_bearish_idx < i and big_enough(last_bearish_idx):
                    active_bullish_obs.append((high[last_bearish_idx], low[last_bearish_idx], i))
            elif impulse and gap_down and (prev_low - curr_high) / price > min_gap_ratio:
                if last_bullish_idx != -1 and last_bullish_idx < i and big_enough(last_bullish_idx):
                    active_bearish_obs.append((high[last_bullish_idx], low[last_bullish_idx], i))

        self.processed_data['Bullish_OB'] = ob_up_signals
        self.processed_data['Bearish_OB'] = ob_down_signals

    #------------------------------
    # Виявлення Fair Value Gaps
    #------------------------------

    
    def detect_fair_value_gaps(self, min_gap_ratio=0.0001):
        """
        Виявляє Fair Value Gaps (імбаланси) між трьома свічками.

        Векторно (план 1.3.31): умова для кожної свічки рахується одразу для всього ряду.
        Свічка i порівнюється з i−2 — лише минуле, без підглядання.
        """
        high = self.data['high']
        low = self.data['low']
        close = self.data['close']

        prev_high = high.shift(2)
        prev_low = low.shift(2)

        up_gap = (low - prev_high) / close
        down_gap = (prev_low - high) / close

        fvg_up = (low > prev_high) & (up_gap > min_gap_ratio)
        fvg_down = ~fvg_up & (high < prev_low) & (down_gap > min_gap_ratio)

        self.processed_data['FVG_Up'] = fvg_up.fillna(False).astype(bool).values
        self.processed_data['FVG_Down'] = fvg_down.fillna(False).astype(bool).values

    #------------------------------
    # Оркестратор
    #------------------------------

    def _get_algo_methods(self) -> dict:
        "Словник доступних алгоритмів SMC / структури / WCE / NGram: {назва в параметрах: метод класу}"
        return {
            'Levels': self.calculate_levels,
            'Market_Structure': self.detect_market_structure,
            'BOS_CHoCH': self.detect_bos_choch,
            'Liquidity_Sweep': self.detect_liquidity_sweep,
            'Order_Blocks': self.detect_order_blocks,
            'Fair_Value_Gaps': self.detect_fair_value_gaps,
            'WCE_Anomaly': self.add_wce_anomaly,
            'WCE_Trend_Exhaustion': self.add_wce_trend_exhaustion,
            'NGram_Predictions': self.add_ngram_predictions,
        }

    def process_data(self, algorithm_params=None) -> dict:
        """
        Обчислює лише ті алгоритми, які явно передані в параметрах, із захистом кожного пункту.

        Формат елементів у списку algorithm_params:
          - {'name': 'Order_Blocks', 'parameters': {'max_lifetime': 30}}
          - або коротко рядком: 'Market_Structure' (параметри за замовчуванням)
          - або 'all' / ['all'] — порахувати всі базові алгоритми за замовчуванням (окрім NGram_Predictions, що потребує train_data)

        :return: {
            'data': self.processed_data,
            'added_columns': [назви порахованих колонок],
            'succeeded': кількість успішно виконаних пунктів,
            'facts': [...],
            'error': [{'algorithm': назва, 'message': причина}, ...]
        }
        """
        algo_methods = self._get_algo_methods()
        items = algorithm_params if algorithm_params is not None else self.algorithm_params

        facts = []
        errors = []
        added_columns = []
        succeeded = 0

        if items == 'all' or items == ['all']:
            items = [{'name': name, 'parameters': {}} for name in algo_methods if name != 'NGram_Predictions']

        if not items:
            errors.append({
                'algorithm': None,
                'message': 'не передано список алгоритмів для розрахунку',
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
                'algorithm': None,
                'message': 'параметр smc має бути списком',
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
                    'algorithm': str(item),
                    'message': 'елемент списку має бути словником або рядком',
                })
                continue

            if not name or name not in algo_methods:
                errors.append({
                    'algorithm': name,
                    'message': f"алгоритм '{name}' не підтримується",
                })
                continue

            if not isinstance(params, dict):
                errors.append({
                    'algorithm': name,
                    'message': 'поле parameters має бути словником',
                })
                continue

            cols_before = {c: self.processed_data[c].copy() for c in self.processed_data.columns}
            try:
                algo_methods[name](**params)
                succeeded += 1
                for col in self.processed_data.columns:
                    if (col not in cols_before or not self.processed_data[col].equals(cols_before[col])) and col not in added_columns:
                        added_columns.append(col)
            except KeyError as e:
                self._rollback_columns(cols_before)
                missing_col = e.args[0] if e.args else str(e)
                errors.append({
                    'algorithm': name,
                    'message': f'немає колонки {missing_col}',
                })
            except TypeError as e:
                self._rollback_columns(cols_before)
                errors.append({
                    'algorithm': name,
                    'message': f'невірні параметри: {e}',
                })
            except Exception as e:
                self._rollback_columns(cols_before)
                errors.append({
                    'algorithm': name,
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
