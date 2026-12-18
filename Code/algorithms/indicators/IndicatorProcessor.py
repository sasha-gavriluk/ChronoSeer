import numpy as np
import pandas as pd
from algorithms.wce.WrapCandleEngine import WCE
import core.Config as Config

class IndicatorProcessor:
    "Процесор для пакетного обчислення індикаторів"

    #------------------------------
    # Ініціалізація класу
    #------------------------------

    def __init__(self, data: pd.DataFrame, processed_data: pd.DataFrame, indicators_params=None):
        self.data = data
        self.processed_data = processed_data
        self.indicators_params = indicators_params if indicators_params is not None else []

    #------------------------------
    # Внутрішній метод для генерації унікального імені колонки
    #------------------------------

    def _get_unique_column_name(self, base_name: str) -> str:
        """
        Назва колонки ПЕРЕДБАЧУВАНА (план 1.3.19): вона складається з назви індикатора
        й усіх його параметрів, тож однакові параметри = та сама колонка, і повторний
        розрахунок її перезаписує. Раніше додавались суфікси _1, _2 — і правило, що
        шукало SMA_20, не знало, яку з SMA_20 / SMA_20_1 брати.
        """
        return base_name

    @staticmethod
    def _num(value) -> str:
        "Число для назви колонки: 2.0 -> '2', 0.07 -> '0_07'"
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return str(value).replace('.', '_')

    @staticmethod
    def _col(column: str) -> str:
        "Суфікс вхідної колонки: для 'close' (за замовчуванням) — порожній"
        return '' if column == 'close' else f'_{column}'

    #------------------------------
    # Прості ковзні середні (SMA, EMA)
    #------------------------------

    
    def add_sma(self, period=20):
        "Метод для розрахунку SMA"
        column = self._get_unique_column_name(f'SMA_{period}')
        self.processed_data[column] = self.data['close'].rolling(window=period).mean()

    
    def add_ema(self, period=20):
        "Метод для розрахунку EMA"
        column = self._get_unique_column_name(f'EMA_{period}')
        self.processed_data[column] = self.data['close'].ewm(span=period, adjust=False).mean()

    #------------------------------
    # Перетини ковзних середніх
    #------------------------------

    
    def add_sma_cross(self, period_short=10, period_long=50, column='close'):
        "Метод для визначення перетину двох SMA (швидкої та повільної)"
        sma_short = self.data[column].rolling(window=period_short).mean()
        sma_long = self.data[column].rolling(window=period_long).mean()
        cross = (sma_short > sma_long).astype(int) - (sma_short < sma_long).astype(int)
        cross_column = self._get_unique_column_name(f"SMA_Cross_{period_short}_{period_long}{self._col(column)}")
        self.processed_data[cross_column] = cross

    
    def add_ema_cross(self, period_short=10, period_long=50, column='close'):
        "Метод для визначення перетину двох EMA (швидкої та повільної)"
        ema_short = self.data[column].ewm(span=period_short, adjust=False).mean()
        ema_long = self.data[column].ewm(span=period_long, adjust=False).mean()
        cross = (ema_short > ema_long).astype(int) - (ema_short < ema_long).astype(int)
        cross_column = self._get_unique_column_name(f"EMA_Cross_{period_short}_{period_long}{self._col(column)}")
        self.processed_data[cross_column] = cross

    #------------------------------
    # Осцилятори (RSI)
    #------------------------------

    
    def add_rsi(self, period=14, column='close', method='simple'):
        """
        Метод для додавання індикатора RSI (Relative Strength Index).

        :param method: 'simple' — просте ковзне середнє приростів (як було, колонка RSI_{period});
                       'wilder' — згладжування Вайлдера, як на біржі / TradingView
                       (колонка RSI_{period}_wilder). План 1.3.18
        """
        if method not in ('simple', 'wilder'):
            raise ValueError(f"RSI: method має бути 'simple' або 'wilder', а не '{method}'")
        delta = self.data[column].diff()
        gain = (delta.where(delta > 0, 0)).fillna(0)
        loss = (-delta.where(delta < 0, 0)).fillna(0)
        if method == 'wilder':
            avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
            avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
        else:
            avg_gain = gain.rolling(window=period).mean()
            avg_loss = loss.rolling(window=period).mean()
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        suffix = '_wilder' if method == 'wilder' else ''
        col_name = self._get_unique_column_name(f'RSI_{period}{suffix}{self._col(column)}')
        self.processed_data[col_name] = rsi

    #------------------------------
    # MACD
    #------------------------------

    
    def add_macd(self, fast_period=12, slow_period=26, signal_period=9, column='close'):
        "Метод для додавання індикатора MACD (Moving Average Convergence Divergence)"
        short_ema = self.data[column].ewm(span=fast_period, adjust=False).mean()
        long_ema = self.data[column].ewm(span=slow_period, adjust=False).mean()
        macd = short_ema - long_ema
        signal = macd.ewm(span=signal_period, adjust=False).mean()
        macd_hist = macd - signal

        macd_column = self._get_unique_column_name(f'MACD_{fast_period}_{slow_period}_{signal_period}{self._col(column)}')
        signal_column = self._get_unique_column_name(f'MACD_Signal_{fast_period}_{slow_period}_{signal_period}{self._col(column)}')
        hist_column = self._get_unique_column_name(f'MACD_Hist_{fast_period}_{slow_period}_{signal_period}{self._col(column)}')

        self.processed_data[macd_column] = macd
        self.processed_data[signal_column] = signal
        self.processed_data[hist_column] = macd_hist

    #------------------------------
    # Смуги Боллінджера
    #------------------------------

    
    def add_bollinger_bands(self, period=20, std_multiplier=2, column='close'):
        "Метод для розрахунку та додавання смуг Боллінджера (Bollinger Bands)"
        sma = self.data[column].rolling(window=period).mean()
        std = self.data[column].rolling(window=period).std()
        upper_band = sma + (std_multiplier * std)
        lower_band = sma - (std_multiplier * std)

        std_multiplier_str = self._num(std_multiplier)
        upper_band_column = self._get_unique_column_name(f'Bollinger_Upper_{period}_{std_multiplier_str}{self._col(column)}')
        lower_band_column = self._get_unique_column_name(f'Bollinger_Lower_{period}_{std_multiplier_str}{self._col(column)}')
        middle_band_column = self._get_unique_column_name(f'Bollinger_Middle_{period}{self._col(column)}')

        self.processed_data[upper_band_column] = upper_band
        self.processed_data[lower_band_column] = lower_band
        self.processed_data[middle_band_column] = sma

    #------------------------------
    # Стохастик (Stochastic)
    #------------------------------

    
    def add_stochastic(self, k_period=14, d_period=3, column='close'):
        "Метод для додавання індикатора Stochastic Oscillator"
        high = self.data['high']
        low = self.data['low']
        close = self.data[column]

        lowest_low = low.rolling(window=k_period).min()
        highest_high = high.rolling(window=k_period).max()

        stochastic_k = 100 * ((close - lowest_low) / (highest_high - lowest_low))
        stochastic_d = stochastic_k.rolling(window=d_period).mean()

        k_column = self._get_unique_column_name(f'Stochastic_K_{k_period}{self._col(column)}')
        d_column = self._get_unique_column_name(f'Stochastic_D_{k_period}_{d_period}{self._col(column)}')

        self.processed_data[k_column] = stochastic_k
        self.processed_data[d_column] = stochastic_d

    #------------------------------
    # Сила тренду (ADX)
    #------------------------------

    
    def add_adx(self, period=14):
        "Метод для розрахунку індикатора сили тренду ADX"
        high = self.data['high']
        low = self.data['low']
        close = self.data['close']

        # СТАНДАРТНА ФОРМУЛА ВАЙЛДЕРА (план 1.3.17).
        # На кожній свічці діє або +DM, або −DM — той рух, що більший.
        # Раніше обидва бралися одночасно, без порівняння, а ATR рахувався
        # простим середнім, тоді як DM — експоненційним. Тепер усе згладжується
        # одним методом Вайлдера (alpha = 1 / period)
        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        alpha = 1 / period
        atr = true_range.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
        plus_di = 100 * plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr
        minus_di = 100 * minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr

        dx = ((plus_di - minus_di).abs() / (plus_di + minus_di)) * 100
        adx = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

        col_name = self._get_unique_column_name(f'ADX_{period}')
        self.processed_data[col_name] = adx

    #------------------------------
    # Волатильність (ATR)
    #------------------------------

    
    def add_atr(self, period=14):
        "Метод для розрахунку істинного діапазону волатильності ATR"
        high = self.data['high']
        low = self.data['low']
        close = self.data['close']

        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        atr = true_range.rolling(window=period).mean()
        col_name = self._get_unique_column_name(f'ATR_{period}')
        self.processed_data[col_name] = atr  

    #------------------------------
    # Williams %R
    #------------------------------

    
    def add_williamsr(self, period=14):
        "Метод для розрахунку індикатора Williams %R"
        high = self.data['high']
        low = self.data['low']
        close = self.data['close']

        highest_high = high.rolling(window=period).max()
        lowest_low = low.rolling(window=period).min()

        williams_r = -100 * (highest_high - close) / (highest_high - lowest_low)
        col_name = self._get_unique_column_name(f'WilliamsR_{period}')
        self.processed_data[col_name] = williams_r

    #------------------------------
    # CCI (Commodity Channel Index)
    #------------------------------

    
    def add_cci(self, period=20):
        "Метод для розрахунку індикатора CCI"
        tp = (self.data['high'] + self.data['low'] + self.data['close']) / 3
        sma_tp = tp.rolling(window=period).mean()
        # Середнє абсолютне відхилення — векторно, тією самою функцією, що й WCE
        # (план 1.3.21; раніше rolling().apply(python) — Python на кожну свічку)
        _, spread = WCE._rolling_center_spread(tp.values, period, 'mean')
        mean_dev = pd.Series(spread, index=tp.index)
        cci = (tp - sma_tp) / (0.015 * mean_dev)
        col_name = self._get_unique_column_name(f'CCI_{period}')
        self.processed_data[col_name] = cci

    #------------------------------
    # Канали Кельтнера (Keltner Channel)
    #------------------------------

    
    def add_keltner_channel(self, period=20, multiplier=2):
        "Метод для розрахунку каналів Кельтнера без використання ATR (на базі середнього діапазону)"
        typical_price = (self.data['high'] + self.data['low'] + self.data['close']) / 3
        middle_band = typical_price.ewm(span=period, adjust=False).mean()

        high_low_range = self.data['high'] - self.data['low']
        average_range = high_low_range.rolling(window=period).mean()

        upper_band = middle_band + (multiplier * average_range)
        lower_band = middle_band - (multiplier * average_range)

        middle_column = self._get_unique_column_name(f'Keltner_Middle_{period}')
        upper_column = self._get_unique_column_name(f'Keltner_Upper_{period}_{self._num(multiplier)}')
        lower_column = self._get_unique_column_name(f'Keltner_Lower_{period}_{self._num(multiplier)}')

        self.processed_data[middle_column] = middle_band
        self.processed_data[upper_column] = upper_band
        self.processed_data[lower_column] = lower_band

    #------------------------------
    # Об'єм
    #------------------------------

    
    def add_volume_avg(self, period=20):
        "Метод для розрахунку ковзної середньої об'єму"
        col_name = self._get_unique_column_name(f'Volume_Avg_{period}')
        self.processed_data[col_name] = self.data['volume'].rolling(window=period).mean()

    #------------------------------
    # Wrap Candle Engine (WCE)
    #------------------------------

    
    def add_wce(self, period=None, method=None):
        """
        Метод для перетворення свічок у токени WCE (напр. B5555, S2343).

        Період і метод за замовчуванням — ті самі, що й при завантаженні свічок
        (Config.DOWNLOAD_WCE_PERIOD / DOWNLOAD_WCE_METHOD, план 1.3.20 + 1.3.7):
        раніше тут був період 10, а в IndicatorDecorator — 20, тобто два різні WCE.
        Колонка: WCE_{period}, для методу 'median' — WCE_{period}_median.
        """
        period = int(period if period is not None else Config.DOWNLOAD_WCE_PERIOD)
        method = method or Config.DOWNLOAD_WCE_METHOD
        wce = WCE(self.data, period=period, deviation_method=method)
        suffix = '' if method == 'mean' else f'_{method}'
        col_name = self._get_unique_column_name(f'WCE_{period}{suffix}')
        self.processed_data[col_name] = wce.get_combined_sequence_v2()

    #------------------------------
    # Кластеризація ринку (Market States Linear)
    #------------------------------

    
    def add_market_state_linear(self, period=20, atr_period=14, slope_atr_threshold=0.07, vol_threshold=1.5):
        "Метод лінійної кластеризації станів ринку (1: uptrend, -1: downtrend, 0: flat, 3: volatility)"
        close_prices = self.data['close']

        x = np.arange(period)
        x_mean = x.mean()
        x_diff = x - x_mean
        x_diff_sq_sum = (x_diff ** 2).sum()
        
        if x_diff_sq_sum == 0:
            x_diff_sq_sum = 1e-10

        # Нахил лінійної регресії у вікні — векторно (план 1.3.21):
        # slope = Σ (x − x̄)(y − ȳ) / Σ (x − x̄)² = Σ (x − x̄)·y / Σ (x − x̄)²,
        # бо Σ (x − x̄) = 0. Усі вікна — одним numpy-масивом
        values = close_prices.to_numpy(dtype=float)
        slope_values = np.full(len(values), np.nan)
        if len(values) >= period:
            windows = np.lib.stride_tricks.sliding_window_view(values, period)
            slope_values[period - 1:] = windows @ x_diff / x_diff_sq_sum
        slope = pd.Series(slope_values, index=close_prices.index)

        sma = close_prices.rolling(window=period).mean()
        std_dev = close_prices.rolling(window=period).std()
        normalized_volatility = (std_dev / sma) * 100

        long_period = period * 4
        avg_volatility = normalized_volatility.rolling(window=long_period).mean()
        volatility_ratio = normalized_volatility / avg_volatility

        atr_col = f'ATR_{atr_period}'
        if atr_col in self.processed_data.columns:
            atr = self.processed_data[atr_col]
        else:
            tr1 = self.data['high'] - self.data['low']
            tr2 = (self.data['high'] - close_prices.shift()).abs()
            tr3 = (self.data['low'] - close_prices.shift()).abs()
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = tr.rolling(window=atr_period).mean()

        states = pd.Series(0, index=self.data.index)

        vol_condition = volatility_ratio > vol_threshold
        uptrend_condition = (slope > atr * slope_atr_threshold) & (~vol_condition)
        downtrend_condition = (slope < -atr * slope_atr_threshold) & (~vol_condition)

        states.loc[uptrend_condition] = 1
        states.loc[downtrend_condition] = -1
        states.loc[vol_condition] = 3

        column_slope = self._get_unique_column_name(f'Market_Slope_{period}_{atr_period}')
        column_vol = self._get_unique_column_name(f'Market_VolRatio_{period}')
        column_state = self._get_unique_column_name(f'Market_State_Linear_{period}_{atr_period}_{self._num(slope_atr_threshold)}_{self._num(vol_threshold)}')

        slope_atr_ratio = slope / atr
        
        self.processed_data[column_slope] = slope_atr_ratio
        self.processed_data[column_vol] = volatility_ratio
        self.processed_data[column_state] = states

    #------------------------------
    # Оркестратор
    #------------------------------

    def _get_indicator_methods(self) -> dict:
        "Словник доступних індикаторів: {назва в параметрах: метод класу}"
        return {
            'SMA': self.add_sma,
            'EMA': self.add_ema,
            'SMA_Cross': self.add_sma_cross,
            'EMA_Cross': self.add_ema_cross,
            'RSI': self.add_rsi,
            'MACD': self.add_macd,
            'Bollinger_Bands': self.add_bollinger_bands,
            'Stochastic': self.add_stochastic,
            'WilliamsR': self.add_williamsr,
            'CCI': self.add_cci,
            'ADX': self.add_adx,
            'ATR': self.add_atr,
            'Keltner_Channel': self.add_keltner_channel,
            'Volume_Avg': self.add_volume_avg,
            'Market_State_Linear': self.add_market_state_linear,
            'WCE': self.add_wce,
        }

    def process_data(self, indicators_params=None) -> dict:
        """
        Обчислює лише ті індикатори, які явно передані в параметрах, із захистом кожного пункту.

        Формат елементів у списку indicators_params:
          - {'name': 'RSI', 'parameters': {'period': 14}}
          - або коротко рядком: 'RSI' (параметри за замовчуванням)
          - або 'all' / ['all'] — порахувати всі доступні індикатори за замовчуванням

        :return: {
            'data': self.processed_data,
            'added_columns': [назви порахованих колонок],
            'succeeded': кількість успішно виконаних пунктів,
            'facts': [...],
            'error': [{'indicator': назва, 'message': причина}, ...]
        }
        """
        indicator_methods = self._get_indicator_methods()
        items = indicators_params if indicators_params is not None else self.indicators_params

        facts = []
        errors = []
        added_columns = []
        succeeded = 0

        if items == 'all' or items == ['all']:
            items = [{'name': name, 'parameters': {}} for name in indicator_methods]

        if not items:
            errors.append({
                'indicator': None,
                'message': 'не передано список індикаторів для розрахунку',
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
                'indicator': None,
                'message': 'параметр indicators має бути списком',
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
                    'indicator': str(item),
                    'message': 'елемент списку має бути словником або рядком',
                })
                continue

            if not name or name not in indicator_methods:
                errors.append({
                    'indicator': name,
                    'message': f"індикатор '{name}' не підтримується",
                })
                continue

            if not isinstance(params, dict):
                errors.append({
                    'indicator': name,
                    'message': 'поле parameters має бути словником',
                })
                continue

            cols_before = {c: self.processed_data[c].copy() for c in self.processed_data.columns}
            try:
                indicator_methods[name](**params)
                succeeded += 1
                for col in self.processed_data.columns:
                    if (col not in cols_before or not self.processed_data[col].equals(cols_before[col])) and col not in added_columns:
                        added_columns.append(col)
            except KeyError as e:
                self._rollback_columns(cols_before)
                missing_col = e.args[0] if e.args else str(e)
                errors.append({
                    'indicator': name,
                    'message': f'немає колонки {missing_col}',
                })
            except TypeError as e:
                self._rollback_columns(cols_before)
                errors.append({
                    'indicator': name,
                    'message': f'невірні параметри: {e}',
                })
            except Exception as e:
                self._rollback_columns(cols_before)
                errors.append({
                    'indicator': name,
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
