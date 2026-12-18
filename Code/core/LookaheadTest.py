import io
import sys
import contextlib
import warnings

import numpy as np
import pandas as pd

#==============================
# Тест обрізання — перевірка на підглядання в майбутнє (план 1.3.35)
#==============================
#
# ПРИНЦИП. Інструмент рахується двічі:
#   1. на всіх свічках;
#   2. на тих самих свічках, обрізаних у точці t.
# Чесний інструмент для свічок до t дає ОДНАКОВІ значення в обох випадках:
# майбутні свічки ні на що не впливають. Значення відрізняються —
# інструмент бачив майбутнє.
#
# ПРАВИЛО: інструмент, що не пройшов тест, у систему не допускається.
# Тест обов'язковий для кожного нового інструмента — у тому числі для
# тих, що створюватиме сама система.
#
# ЗАПУСК (з папки Code):
#   python -m core.LookaheadTest
# Код виходу 0 — усі чесні, 1 — хтось підглядає.
#==============================


class LookaheadTest:
    "Перевіряє інструменти на підглядання в майбутнє тестом обрізання"

    #------------------------------
    # Constants (Можна змінювати)
    #------------------------------

    BARS = 800
    CUTS = (300, 450, 600)
    SEED = 7
    FLOAT_TOLERANCE = 1e-9

    #------------------------------
    # Тестові дані
    #------------------------------

    @classmethod
    def make_candles(cls, bars: int = None, seed: int = None) -> pd.DataFrame:
        "Синтетичні свічки (випадкове блукання) — без справжніх закономірностей"
        bars = bars or cls.BARS
        rng = np.random.default_rng(cls.SEED if seed is None else seed)
        close = 100 + rng.normal(0, 1, bars).cumsum()
        open_ = np.r_[close[0], close[:-1]]
        return pd.DataFrame({
            'timestamp': (np.arange(bars) * 60_000).astype('int64'),
            'open': open_,
            'close': close,
            'high': np.maximum(open_, close) + rng.exponential(0.5, bars),
            'low': np.minimum(open_, close) - rng.exponential(0.5, bars),
            'volume': rng.uniform(1, 5, bars),
        })

    #------------------------------
    # Порівняння колонок
    #------------------------------

    @classmethod
    def _column_differs(cls, a: pd.Series, b: pd.Series) -> bool:
        "Чи відрізняються дві колонки. Числа — з допуском, рядки й прапорці — точно"
        a = a.reset_index(drop=True)
        b = b.reset_index(drop=True)
        both_nan = a.isna() & b.isna()
        numeric = (pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)
                   and not pd.api.types.is_bool_dtype(a) and not pd.api.types.is_bool_dtype(b))
        if numeric:
            close = np.isclose(a.astype(float), b.astype(float),
                               rtol=0, atol=cls.FLOAT_TOLERANCE, equal_nan=True)
            return bool((~close & ~both_nan).any())
        return bool((~((a == b) | both_nan)).any())

    #------------------------------
    # Перевірка одного інструмента
    #------------------------------

    @classmethod
    def check(cls, compute, data: pd.DataFrame = None, cuts=None) -> dict:
        """
        Тест обрізання для одного інструмента.

        :param compute: функція data -> DataFrame з колонками, які дає інструмент
        :param data: свічки (None — синтетичні)
        :param cuts: точки обрізання (None — CUTS)
        :return: {'honest': bool, 'columns': [колонки, що підглядають], 'error': текст або None}
        """
        data = cls.make_candles() if data is None else data
        cuts = cuts or cls.CUTS
        try:
            full = compute(data)
            if full is None or len(full.columns) == 0:
                return {'honest': False, 'columns': [], 'error': 'інструмент нічого не повернув'}
            leaking = set()
            for t in cuts:
                part = compute(data.iloc[:t].copy())
                for col in full.columns:
                    if part is not None and col in part.columns:
                        if cls._column_differs(full[col].iloc[:t], part[col]):
                            leaking.add(col)
            return {'honest': not leaking, 'columns': sorted(leaking), 'error': None}
        except Exception as e:
            return {'honest': False, 'columns': [], 'error': f'{type(e).__name__}: {e}'}

    #------------------------------
    # Інструменти проєкту, що перевіряються
    #------------------------------

    @staticmethod
    def processor_method(processor_class, method_name: str, **kwargs):
        "compute-функція для методу процесора (IndicatorProcessor, PatternDetector, AlgorithmProcessor…)"
        def compute(data: pd.DataFrame) -> pd.DataFrame:
            processed = data.copy()
            obj = processor_class(data, processed)
            with contextlib.redirect_stdout(io.StringIO()):
                getattr(obj, method_name)(**kwargs)
            return processed.drop(columns=[c for c in data.columns])
        return compute

    @classmethod
    def project_tools(cls) -> dict:
        "Усі інструменти проєкту: {назва: compute-функція}"
        from algorithms.indicators.IndicatorProcessor import IndicatorProcessor
        from algorithms.patterns.PatternDetector import PatternDetector
        from algorithms.smc.AlgorithmProcessor import AlgorithmProcessor

        tools = {}
        for m in ['add_sma', 'add_ema', 'add_sma_cross', 'add_ema_cross', 'add_rsi', 'add_macd',
                  'add_bollinger_bands', 'add_stochastic', 'add_adx', 'add_atr', 'add_williamsr',
                  'add_cci', 'add_keltner_channel', 'add_volume_avg', 'add_wce', 'add_market_state_linear']:
            tools[f'IndicatorProcessor.{m}'] = cls.processor_method(IndicatorProcessor, m)
        for m in ['detect_hammer', 'detect_inverted_hammer', 'detect_shooting_star', 'detect_engulfing',
                  'detect_morning_star', 'detect_evening_star', 'detect_piercing_pattern',
                  'detect_dark_cloud_cover', 'detect_three_white_soldiers', 'detect_three_black_crows',
                  'detect_hanging_man']:
            tools[f'PatternDetector.{m}'] = cls.processor_method(PatternDetector, m)
        for m in ['calculate_levels', 'detect_market_structure', 'detect_order_blocks', 'detect_fair_value_gaps']:
            tools[f'AlgorithmProcessor.{m}'] = cls.processor_method(AlgorithmProcessor, m)
        return tools

    #------------------------------
    # Запуск для всіх
    #------------------------------

    @classmethod
    def run_all(cls, tools: dict = None, verbose: bool = True) -> dict:
        "Перевіряє всі інструменти. Повертає {назва: результат check}"
        warnings.filterwarnings('ignore')
        tools = tools if tools is not None else cls.project_tools()
        data = cls.make_candles()
        results = {}
        for name, compute in tools.items():
            res = cls.check(compute, data)
            results[name] = res
            if verbose:
                if res['error']:
                    verdict = f"ПОМИЛКА   {res['error']}"
                elif res['honest']:
                    verdict = "чесний"
                else:
                    verdict = f"ПІДГЛЯДАЄ {', '.join(res['columns'])}"
                print(f"{name:48s} {verdict}")
        if verbose:
            bad = [n for n, r in results.items() if not r['honest']]
            print(f"\nЧесних: {len(results) - len(bad)} з {len(results)}")
        return results


if __name__ == '__main__':
    outcome = LookaheadTest.run_all()
    sys.exit(0 if all(r['honest'] for r in outcome.values()) else 1)
