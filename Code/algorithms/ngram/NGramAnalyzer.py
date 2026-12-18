import os
import ast
import json
import hashlib
import pandas as pd
from collections import defaultdict

from algorithms.SignalProvider import Analyzer
from algorithms.ngram.NGramPredictor import NGramPredictor
from algorithms.wce.WrapCandleEngine import parse_token, token_direction, is_similar_history
from core.Config import ensure_predictions_dir_exists
import core.Config as Config
from core.Logger import get_logger

log = get_logger(__name__)

#==================================
# NGram Analyzer
#==================================

class NGramAnalyzer(Analyzer):

    #------------------------------
    # Ініціалізація
    #------------------------------

    def __init__(self, 
                 db_manager,
                 table_name: str,
                 ngram_length: int = None, 
                 top: int = None,
                 min_occurrences: int = None,
                 tolerance: int = None,
                 top_patterns: int = None,
                 force_update: bool = False,
                 prediction_road: int = None,
                 data_df: pd.DataFrame = None,
                 wce_column_name: str = "WCE"):
        """
        Параметри:
        db_manager: DataBaseManager
        table_name: назва таблиці з даними (де є колонка 'WCE')
        ngram_length: кількість токенів, що утворюють патерн (довжина історії N-gram)
        top: кількість топ прогнозів для кожного патерну
        min_occurrences: мінімальна кількість збігів патерну
        tolerance: допуск для кластеризації
        top_patterns: скільки найпопулярніших патернів залишити для аналізу (None - всі)
        force_update: чи перегенерувати файл прогнозів примусово
        prediction_road: розмір дороги прогнозування (кількість токенів у майбутнє)
        """
        
        # Вікно розміром 1, оскільки ми самі збираємо історію токенів по одному
        super().__init__(window_size=1)
        
        self.db_manager = db_manager
        self.table_name = table_name
        # None — значення з Config (план 1.3.15)
        self.ngram_length = ngram_length if ngram_length is not None else Config.NGRAM_LENGTH
        self.top = top if top is not None else Config.NGRAM_TOP
        self.min_occurrences = min_occurrences if min_occurrences is not None else Config.NGRAM_MIN_OCCURRENCES
        self.tolerance = tolerance if tolerance is not None else Config.NGRAM_TOLERANCE
        self.top_patterns = top_patterns
        self.force_update = force_update
        self.prediction_road = prediction_road if prediction_road is not None else Config.NGRAM_ROAD
        self.data_df = data_df
        self.wce_column_name = wce_column_name
        
        self.history = []
        self.stats = {}
        
        # Завантажуємо або генеруємо прогнози
        self.predictions = self._load_or_generate_predictions()
        
        # Застосовуємо ліміт на кількість патернів, якщо вказано
        if self.top_patterns is not None and self.top_patterns > 0:
            log.info("Обмеження прогнозів до топових %s патернів.", self.top_patterns)
            self.predictions = dict(list(self.predictions.items())[:self.top_patterns])
        
        # Парсимо прогнози для швидкого пошуку (за принципом _cluster_similar_histories)
        self.parsed_predictions = {}
        self.signature_index = defaultdict(list)
        self.valid_prefixes = set() # Для швидкого відкидання невалідних послідовностей
        self._build_search_index()

    #------------------------------
    # Завантаження або генерація
    #------------------------------

    # Версія формату файлу прогнозів. Змінилась логіка (напрямки замість
    # точних токенів, lift) — старі файли без meta перегенеровуються
    PREDICTIONS_FORMAT = 2

    def _expected_meta(self, df: pd.DataFrame) -> dict:
        """
        Для чого створюються прогнози (план 1.3.13): актив/таблиця, колонка,
        усі параметри й діапазон даних. Якщо у файлі інше — вчимося заново.
        """
        tokens = df[self.wce_column_name].astype(str)
        data_hash = hashlib.md5("|".join(tokens.tolist()).encode("utf-8")).hexdigest()
        ts = df['timestamp'] if 'timestamp' in df.columns else None
        return {
            "format": self.PREDICTIONS_FORMAT,
            "table": self.table_name,
            "wce_column": self.wce_column_name,
            "ngram_length": self.ngram_length,
            "top": self.top,
            "min_occurrences": self.min_occurrences,
            "tolerance": self.tolerance,
            "prediction_road": self.prediction_road,
            "rows": int(len(df)),
            "start_ts": int(ts.iloc[0]) if ts is not None and len(ts) else None,
            "end_ts": int(ts.iloc[-1]) if ts is not None and len(ts) else None,
            "data_hash": data_hash,
        }

    def _load_or_generate_predictions(self) -> dict:
        """
        Завантажує прогнози з файлу, якщо вони створені САМЕ для цих даних і параметрів,
        інакше генерує заново. Повертає словник прогнозів.

        Раніше файл звався лише predictions_road_X.json — і прогнози BTC 15m мовчки
        підвантажувались для ETH 1h, з ngram_length=3 для ngram_length=4 тощо.
        Тепер у назві й усередині файлу — ключ даних і параметрів (meta).
        """
        # НАВЧАННЯ ЛИШЕ НА НАВЧАЛЬНОМУ ВІДРІЗКУ (план 1.3.14).
        # Раніше без data_df аналізатор сам брав УСЮ таблицю з бази — і бектест
        # тієї ж таблиці перевіряв патерни на даних, де їх і знайшли (іспит, де
        # відповіді бачили заздалегідь). Запасного варіанту більше немає:
        # навчальні дані (train-частину WFV) передає той, хто запускає
        if self.data_df is None:
            raise ValueError("NGramAnalyzer: передайте data_df — лише навчальний відрізок (train). "
                             "Навчання на всій таблиці вимкнено (план 1.3.14).")
        df = self.data_df
            
        if self.wce_column_name not in df.columns:
            raise ValueError(f"Колонка '{self.wce_column_name}' відсутня в таблиці/даних")

        meta = self._expected_meta(df)
        key = hashlib.md5(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        pred_dir = ensure_predictions_dir_exists()
        pred_file = os.path.join(pred_dir, f"predictions_road_{self.prediction_road}_{key}.json")
        
        if os.path.exists(pred_file) and not self.force_update:
            try:
                with open(pred_file, "r", encoding='utf-8') as f:
                    content = json.load(f)
                if isinstance(content, dict) and content.get("meta") == meta:
                    log.info("Завантаження існуючих прогнозів з %s", pred_file)
                    self.stats = content.get("stats", {})
                    return content.get("predictions", {})
                log.info("Прогнози у %s створені для інших даних/параметрів — перегенерація", pred_file)
            except Exception as e:
                log.warning("Помилка читання %s: %s. Перегенерація прогнозів...", pred_file, e)
                
        # Генерація прогнозів
        log.info("Генерація нових прогнозів NGram (колонка %s, рядків %s)...", self.wce_column_name, len(df))
            
        predictor = NGramPredictor(df, prediction_road=self.prediction_road)
        predictor._analysis(column_name=self.wce_column_name, num_tokens=self.ngram_length, top=self.top, min_occurrences=self.min_occurrences, use_fuzzy_logic=True, tolerance=self.tolerance)
        predictor.save_predictions_to_file(filename=pred_file, meta=meta)
        
        with open(pred_file, "r", encoding='utf-8') as f:
            content = json.load(f)
        self.stats = content.get("stats", {})
        return content.get("predictions", {})

    #------------------------------
    # Підготовка індексу для швидкого пошуку
    #------------------------------

    def _parse_token(self, t: str):
        """Перетворює рядок 'B555' на кортеж ('B', 5, 5, 5), або 'B5555' на ('B', 5, 5, 5, 5). Див. WrapCandleEngine.parse_token"""
        return parse_token(t)

    def _build_search_index(self):
        """Будує індекс за напрямками (dir_signature) для швидкого пошуку."""
        for key_str, pred in self.predictions.items():
            # key_str is something like "['B555', 'S555', 'B123']" or "B555 S555 B123"
            try:
                if key_str.startswith('[') or key_str.startswith('('):
                    hist_list = ast.literal_eval(key_str)
                else:
                    hist_list = key_str.split()
            except Exception:
                hist_list = key_str.split()
                
            parsed_hist = tuple(self._parse_token(t) for t in hist_list)
            dir_signature = tuple(token_direction(pt) for pt in parsed_hist)
            
            self.parsed_predictions[parsed_hist] = pred
            self.signature_index[dir_signature].append(parsed_hist)
            
            # Додаємо всі префікси цієї сигнатури у множину для швидкого фільтрування
            for i in range(1, len(dir_signature) + 1):
                self.valid_prefixes.add(dir_signature[:i])

    #------------------------------
    # Метод генерації сигналів
    #------------------------------

    def check_signal(self, window: pd.DataFrame) -> str:
        """
        Отримує через callback свічку (window розміром 1) і збирає дані.
        Повертає 'BUY', 'SELL', 'CLOSE' або None.
        """
        
        token = window[self.wce_column_name].iloc[0]
        self.history.append(token)
        
        # Зберігаємо лише останні ngram_length токенів
        if len(self.history) > self.ngram_length:
            self.history.pop(0)
            
        parsed_hist = tuple(self._parse_token(t) for t in self.history)
        dir_signature = tuple(token_direction(pt) for pt in parsed_hist)
        
        # Оптимізація: перевіряємо, чи є поточна історія (префікс) взагалі перспективною
        if dir_signature not in self.valid_prefixes:
            # Замість агресивного скидання історії просто повертаємо None,
            # дозволяючи вікну "ковзати" і накопичувати нові токени (наприклад, після D-токенів)
            return None
            
        if len(self.history) < self.ngram_length:
            return None
            
        # Якщо ми тут, значить довжина історії = ngram_length і dir_signature знайдено в valid_prefixes (і в signature_index)
            
        # Детальна перевірка з використанням tolerance
        found_prediction = None
        for base_parsed in self.signature_index[dir_signature]:
            if is_similar_history(parsed_hist, base_parsed, self.tolerance):
                found_prediction = self.parsed_predictions[base_parsed]
                break
                
        # 3. Якщо патерн знайдено, інтерпретуємо сигнал
        if found_prediction and len(found_prediction) > 0:
            predicted_token = found_prediction[0][0]
            
            # Логіка консенсусу для "дороги" прогнозів
            if isinstance(predicted_token, (list, tuple)):
                if not predicted_token:
                    return None
                
                b_count = sum(1 for t in predicted_token if t.startswith('B'))
                s_count = sum(1 for t in predicted_token if t.startswith('S'))
                
                # Якщо є суперечливі сигнали (і BUY, і SELL у прогнозі) -> пропускаємо
                if b_count > 0 and s_count > 0:
                    return None
                
                # Якщо є хоча б один B (і немає S) -> BUY
                # (чим більше B, тим сильніший сигнал, але для бектестера повертаємо просто 'BUY')
                if b_count > 0:
                    return 'BUY'
                
                # Якщо є хоча б один S (і немає B) -> SELL
                if s_count > 0:
                    return 'SELL'
                
                # Всі токени нейтральні
                return None
            
            else:
                # Звичайна логіка для одного токена (road=1)
                if predicted_token.startswith('B'):
                    return 'BUY'
                elif predicted_token.startswith('S'):
                    return 'SELL'
                
        return None
