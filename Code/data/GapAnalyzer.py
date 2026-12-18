import os
import re
import json
import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from core.Logger import get_logger

log = get_logger(__name__)

#==============================
# Аналізатор прогалин
#==============================
#
# Задача модуля — КАЛЕНДАРНА логіка: чи прогалина в даних «очікувана»
# (ринок був закритий: вихідні, свята), чи справжня (дані загубились).
# Пошук самих прогалин у базі — у DataBaseManager.get_time_gaps (план 1.5.18).
#
# ЩО ЗМІНИЛОСЬ (план 1.5.D):
#   1. Крипта більше не плутається з форексом. Раніше шаблон шукав у назві
#      USD/EUR/... і BTCUSDT, ETHUSDT, SOLUSDC ставали «форексом». За
#      замовчуванням тепер не Forex, а автовизначення ринку.
#   2. Прогалина «очікувана» лише тоді, коли ВЕСЬ пропущений відрізок лежить
#      усередині часу закриття ринку. Раніше вистачало зачепити хоч одну
#      годину вихідних — збій із четверга по вівторок ховався повністю.
#   3. Час закриття враховує літній час: форекс закривається у п'ятницю
#      о 17:00 за Нью-Йорком і відкривається в неділю о 17:00 за Нью-Йорком
#      (21:00 UTC влітку, 22:00 UTC взимку).
#==============================


class GapAnalyzer:
    "Відрізняє очікувані прогалини (ринок закритий) від справжніх (дані загубились)"

    #------------------------------
    # Constants (Можна змінювати)
    #------------------------------

    NEW_YORK = ZoneInfo("America/New_York")
    FOREX_CLOSE_WEEKDAY = 4      # п'ятниця
    FOREX_OPEN_WEEKDAY = 6       # неділя
    FOREX_SESSION_HOUR = 17      # 17:00 за Нью-Йорком — і закриття, і відкриття

    # Валюти й метали форексу (ISO-коди)
    FIAT = {'EUR', 'GBP', 'USD', 'JPY', 'CHF', 'CAD', 'AUD', 'NZD', 'SEK', 'NOK',
            'DKK', 'PLN', 'HUF', 'CZK', 'TRY', 'ZAR', 'MXN', 'SGD', 'HKD', 'CNH'}
    METALS = {'XAU', 'XAG', 'XPT', 'XPD'}

    # Індекси, що торгуються лише в будні
    INDEX_PATTERN = re.compile(r'^(SPX|NAS|US30|US500|US100|GER|DE40|UK100)')

    # Котирувальні валюти крипти — за ними крипта визначається напевно
    CRYPTO_QUOTES = ('USDT', 'USDC', 'BUSD', 'FDUSD', 'TUSD', 'DAI')

    #------------------------------
    # Ініціалізація класу
    #------------------------------

    def __init__(self):
        self.holidays = {}
        self._load_holidays()

    def _load_holidays(self):
        "Завантажує календар свят з market_holidays.json"
        from core.PathManager import PathManager
        config_path = PathManager.get_holidays_path()
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    self.holidays = json.load(f)
            except Exception as e:
                log.warning("Помилка завантаження календаря свят: %s", e)

    #------------------------------
    # Визначення ринку
    #------------------------------

    def detect_market_type(self, name: str) -> str:
        "Повертає 'Crypto', 'Forex' або 'Stocks' за назвою активу / таблиці"
        raw = (name or '').upper()

        # Назва таблиці: 'BTCUSDT_15m', 'binance_BTCUSDT_15m', 'EURUSD_1h' — беремо символ
        parts = [p for p in re.split(r'[_/:\-]', raw) if p]
        if raw.startswith('X:') or any(p.endswith(self.CRYPTO_QUOTES) for p in parts):
            return 'Crypto'
        if raw.startswith('C:'):
            return 'Forex'

        for p in parts:
            if len(p) == 6 and p.isalpha():
                base, quote = p[:3], p[3:]
                if (base in self.FIAT or base in self.METALS) and quote in self.FIAT:
                    return 'Forex'
            if self.INDEX_PATTERN.match(p):
                return 'Forex'

        # Крипта з котируванням не в стейблкоїні (ETHBTC, SOLETH) — 6+ літер, не фіат
        for p in parts:
            if p.isalpha() and len(p) >= 6 and p[-3:] in ('BTC', 'ETH', 'BNB'):
                return 'Crypto'

        return 'Stocks'

    #------------------------------
    # Чи прогалина очікувана
    #------------------------------

    def is_expected_gap(self, gap_start_ms: int, gap_end_ms: int,
                        asset_name: str, timeframe_ms: int, market_type: str = None) -> bool:
        """
        True, якщо ВЕСЬ пропущений відрізок припадає на час, коли ринок закритий.

        :param gap_start_ms: час останньої свічки ПЕРЕД прогалиною
        :param gap_end_ms: час першої свічки ПІСЛЯ прогалини
        :param market_type: 'Crypto' / 'Forex' / 'Stocks'. None — визначити за назвою
        """
        if market_type is None:
            market_type = self.detect_market_type(asset_name)

        # Крипта торгується 24/7 — будь-яка прогалина справжня
        if market_type == 'Crypto':
            return False

        # Пропущений відрізок: від кінця останньої свічки до початку наступної
        missing_from = int(gap_start_ms) + int(timeframe_ms)
        missing_to = int(gap_end_ms)
        if missing_to <= missing_from:
            return True

        step_ms = min(int(timeframe_ms), 3600 * 1000)
        t = missing_from
        while t < missing_to:
            if not self._is_market_closed(t, market_type):
                return False
            t += step_ms
        return True

    def _is_market_closed(self, ts_ms: int, market_type: str) -> bool:
        "Чи закритий ринок у цю мить: вихідні форексу або свято з календаря"
        moment_utc = datetime.datetime.fromtimestamp(ts_ms / 1000.0, tz=datetime.timezone.utc)
        if self._covers_holiday(moment_utc):
            return True
        return self._in_forex_weekend(moment_utc)

    def _in_forex_weekend(self, moment_utc: datetime.datetime) -> bool:
        "Від п'ятниці 17:00 до неділі 17:00 за Нью-Йорком (з урахуванням літнього часу)"
        ny = moment_utc.astimezone(self.NEW_YORK)
        wd, hour = ny.weekday(), ny.hour
        if wd == self.FOREX_CLOSE_WEEKDAY and hour >= self.FOREX_SESSION_HOUR:
            return True
        if wd == 5:  # субота
            return True
        if wd == self.FOREX_OPEN_WEEKDAY and hour < self.FOREX_SESSION_HOUR:
            return True
        return False

    def _covers_holiday(self, moment_utc: datetime.datetime) -> bool:
        "Чи є дата в збереженому календарі свят"
        date_str = moment_utc.strftime('%Y-%m-%d')
        for _, dates in (self.holidays or {}).items():
            if isinstance(dates, (list, dict)) and date_str in dates:
                return True
        return False

    #------------------------------
    # Фільтр списку прогалин
    #------------------------------

    def filter_real_gaps(self, gaps: list, asset_name: str,
                         timeframe_ms: int, market_type: str = None) -> list:
        "Повертає тільки справжні прогалини (не вихідні й не свята)"
        return [
            g for g in (gaps or [])
            if not self.is_expected_gap(
                g['gap_start'], g['gap_end'], asset_name, timeframe_ms, market_type
            )
        ]
