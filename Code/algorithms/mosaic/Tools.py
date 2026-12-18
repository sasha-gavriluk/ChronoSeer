import io
import contextlib
import warnings
import numpy as np
import pandas as pd

#==============================
# Готові інструменти в мові мозаїки
#==============================
#
# Індикатори, свічкові патерни й SMC — цеглинки формул, як o h l c v:
#   RSI_14 < 30      c > SMA_20      Engulfing = 1      BOS = 1      ago(CHoCH = 1) >= 10
#
# Стовпець рахує код проєкту (IndicatorProcessor, PatternDetector, AlgorithmProcessor)
# з параметрами за замовчуванням — на тих свічках, які дали формулі: справжніх або перемішаних.
# Тому сито порівнює інструмент на справжньому ринку з ним самим на перемішаному, як і кожен патерн.
# Усі інструменти пройшли тест обрізання (core/LookaheadTest.py).
#
# SIGNALS — як сигнали читає теханаліз: RSI нижче 30, ціна над SMA, бичаче поглинання, злам структури.
# У мозаїку сигнал іде лише через сито (Genesis.tools), як і будь-який патерн.
#
# Текстові стовпці (тип структури HH / HL / LH / LL) стають окремими: Structure_HH = 1.
# WCE не взято: напрям вичерпано (23.09.2026).
#==============================

# Стовпці інструментів: {назва: (модуль, клас, метод)}
_METHODS = {
    ('algorithms.indicators.IndicatorProcessor', 'IndicatorProcessor'): {
        'add_sma': ['SMA_20'],
        'add_ema': ['EMA_20'],
        'add_sma_cross': ['SMA_Cross_10_50'],
        'add_ema_cross': ['EMA_Cross_10_50'],
        'add_rsi': ['RSI_14'],
        'add_macd': ['MACD_12_26_9', 'MACD_Signal_12_26_9', 'MACD_Hist_12_26_9'],
        'add_bollinger_bands': ['Bollinger_Upper_20_2', 'Bollinger_Lower_20_2', 'Bollinger_Middle_20'],
        'add_stochastic': ['Stochastic_K_14', 'Stochastic_D_14_3'],
        'add_adx': ['ADX_14'],
        'add_atr': ['ATR_14'],
        'add_williamsr': ['WilliamsR_14'],
        'add_cci': ['CCI_20'],
        'add_keltner_channel': ['Keltner_Middle_20', 'Keltner_Upper_20_2', 'Keltner_Lower_20_2'],
        'add_volume_avg': ['Volume_Avg_20'],
        'add_market_state_linear': ['Market_Slope_20_14', 'Market_VolRatio_20', 'Market_State_Linear_20_14_0_07_1_5'],
    },
    ('algorithms.patterns.PatternDetector', 'PatternDetector'): {
        'detect_hammer': ['Hammer'],
        'detect_inverted_hammer': ['Inverted_Hammer'],
        'detect_shooting_star': ['Shooting_Star'],
        'detect_engulfing': ['Engulfing'],
        'detect_morning_star': ['Morning_Star'],
        'detect_evening_star': ['Evening_Star'],
        'detect_piercing_pattern': ['Piercing_Pattern'],
        'detect_dark_cloud_cover': ['Dark_Cloud_Cover'],
        'detect_three_white_soldiers': ['Three_White_Soldiers'],
        'detect_three_black_crows': ['Three_Black_Crows'],
        'detect_hanging_man': ['Hanging_Man'],
    },
    ('algorithms.smc.AlgorithmProcessor', 'AlgorithmProcessor'): {
        'calculate_levels': ['Fractal_High', 'Fractal_Low', 'Peak_High', 'Peak_Low', 'Near_Resistance', 'Near_Support',
                             'Nearest_Resistance_Price', 'Nearest_Support_Price'],
        'detect_market_structure': ['Swing_Price', 'Highs_Lows', 'BOS', 'CHoCH', 'Sweep_High', 'Sweep_Low',
                                    'Structure_HH', 'Structure_HL', 'Structure_LH', 'Structure_LL'],
        'detect_order_blocks': ['Bullish_OB', 'Bearish_OB'],
        'detect_fair_value_gaps': ['FVG_Up', 'FVG_Down'],
    },
}

COLUMNS = {column: (module, cls, method)
           for (module, cls), methods in _METHODS.items() for method, columns in methods.items() for column in columns}

# Текстовий стовпець інструмента -> окремі стовпці так / ні: {стовпець: {значення: назва}}
_TEXT = {'Market_Structure_Type': {'HH': 'Structure_HH', 'HL': 'Structure_HL', 'LH': 'Structure_LH', 'LL': 'Structure_LL'}}

# Сигнали теханалізу — кандидати в мозаїку
SIGNALS = [
    # Індикатори
    'c > SMA_20', 'c > EMA_20',
    'SMA_Cross_10_50 = 1', 'SMA_Cross_10_50 = -1', 'EMA_Cross_10_50 = 1', 'EMA_Cross_10_50 = -1',
    'RSI_14 < 30', 'RSI_14 > 70',
    'MACD_12_26_9 > 0', 'MACD_Hist_12_26_9 > 0',
    'c > Bollinger_Upper_20_2', 'c < Bollinger_Lower_20_2',
    'Stochastic_K_14 < 20', 'Stochastic_K_14 > 80',
    'ADX_14 > 25',
    'WilliamsR_14 < -80', 'WilliamsR_14 > -20',
    'CCI_20 > 100', 'CCI_20 < -100',
    'c > Keltner_Upper_20_2', 'c < Keltner_Lower_20_2',
    'v > Volume_Avg_20',
    'Market_State_Linear_20_14_0_07_1_5 = 1', 'Market_State_Linear_20_14_0_07_1_5 = -1',
    'Market_State_Linear_20_14_0_07_1_5 = 3',
    # Свічкові патерни
    'Hammer = 1', 'Inverted_Hammer = 1', 'Shooting_Star = 1', 'Engulfing = 1', 'Engulfing = -1',
    'Morning_Star = 1', 'Evening_Star = 1', 'Piercing_Pattern = 1', 'Dark_Cloud_Cover = 1',
    'Three_White_Soldiers = 1', 'Three_Black_Crows = 1', 'Hanging_Man = 1',
    # SMC і рівні
    'BOS = 1', 'CHoCH = 1', 'Sweep_High = 1', 'Sweep_Low = 1',
    'Structure_HH = 1', 'Structure_HL = 1', 'Structure_LH = 1', 'Structure_LL = 1',
    'Bullish_OB = 1', 'Bearish_OB = 1', 'FVG_Up = 1', 'FVG_Down = 1',
    'Near_Resistance = 1', 'Near_Support = 1', 'Fractal_High = 1', 'Fractal_Low = 1',
]


def has(name: str) -> bool:
    "Чи це стовпець готового інструмента"
    return name in COLUMNS


def column(candles, name: str, cache: dict = None) -> np.ndarray:
    """
    Стовпець інструмента на свічках (NaN — невідомо: інструменту бракує історії).
    Метод рахується один раз на свічки: усі його стовпці лягають у cache під ключем 'інструмент: метод'
    """
    module, cls, method = COLUMNS[name]
    key = f'інструмент: {method}'
    table = cache.get(key) if cache is not None else None
    if table is None:
        table = _slow(candles, module, cls, method) if method in SLOW else _compute(candles, module, cls, method)
        if cache is not None:
            cache[key] = table
    return table[name]


# Повільні методи (цикл по кожній свічці): результат пам'ятається на тих самих масивах свічок між викликами.
# Сито питає ті самі свічки багато разів без спільного cache (суд, новизна, по активах)
SLOW = ('calculate_levels',)
_memo = {}      # {(id масиву закриттів, метод): (масив закриттів, стовпці)} — масив тримається, щоб id не перейшов іншому


def _slow(candles, module: str, cls: str, method: str) -> dict:
    close = candles['close']
    if not isinstance(close, np.ndarray):
        return _compute(candles, module, cls, method)
    hit = _memo.get((id(close), method))
    if hit is None or hit[0] is not close:
        hit = _memo[(id(close), method)] = (close, _compute(candles, module, cls, method))
    return hit[1]


def _compute(candles, module: str, cls: str, method: str) -> dict:
    "Усі стовпці одного методу інструмента: {назва: масив float}"
    import importlib
    processor = getattr(importlib.import_module(module), cls)
    data = pd.DataFrame({k: np.asarray(candles[k], dtype=float) for k in ('open', 'high', 'low', 'close', 'volume')})
    processed = data.copy()
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        getattr(processor(data, processed), method)()
    out = {}
    for name in processed.columns.difference(data.columns):
        values = processed[name]
        if name in _TEXT:
            for text, new in _TEXT[name].items():
                out[new] = (values == text).to_numpy(dtype=float)
        elif not (pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)):
            continue
        else:
            out[name] = values.to_numpy(dtype=float)
    missing = [c for c, (_m, _c, m) in COLUMNS.items() if m == method and c not in out]
    if missing:
        raise ValueError(f'{cls}.{method} не дав стовпців {missing}')
    return out
