import pandas as pd
import numpy as np

from algorithms.wce.WrapCandleEngine import parse_token, token_anomaly, token_direction

#==============================
# Детектори аномалій WCE
#==============================
#
# ВИМІР ОКРЕМО ВІД ПРАВИЛА (план 1.3.5).
#
# Кожен детектор має дві частини:
#   1. anomaly_score() — ВИМІР: ряд чисел «наскільки свічка (серія) аномальна».
#      Це інструмент для системи: число без жодного рішення.
#   2. calculate() — ГОТОВЕ ПРАВИЛО: автомат станів, що з виміру робить
#      сигнал 1 (BUY) / -1 (SELL) / 0. Це «бонус» — система може ним
#      скористатись, а може й ні.
#
# Розбір токенів — лише через WrapCandleEngine.parse_token (план 1.3.4).
# Цикли розбору прибрано; автомат станів лишився циклом, бо він за природою
# послідовний: стан на свічці залежить від стану на попередній (план 1.3.6).
#==============================


def _tokens_to_arrays(series: pd.Series) -> tuple:
    "Токени -> (аномальність кожної свічки, напрям кожної свічки: 'B'/'S'/'D'/'N')"
    parsed = [parse_token(t) for t in series.astype(str)]
    anomalies = np.fromiter((token_anomaly(p) for p in parsed), dtype=int, count=len(parsed))
    types = np.array([token_direction(p) if isinstance(p, tuple) else 'N' for p in parsed])
    return anomalies, types


def _peak_state_machine(values: np.ndarray, types: np.ndarray, peak_threshold: float,
                        norm_threshold: float, break_on_type_change: bool) -> np.ndarray:
    """
    Спільний автомат станів обох детекторів.

    Вхід: значення зростало й досягло піку >= peak_threshold, у першу мить зниження
    (або зміни напрямку, якщо break_on_type_change) — сигнал проти напрямку пікової
    свічки: пік на S -> 1 (BUY), пік на B -> -1 (SELL).
    Вихід: значення впало до <= norm_threshold -> 0.
    """
    signals = np.zeros(len(values), dtype=int)
    current_state = 0
    current_peak = 0
    peak_ttype = 'N'

    for i in range(1, len(values)):
        value = values[i]
        prev_value = values[i - 1]
        ttype = types[i]

        if current_state == 0:
            if value > prev_value:
                if value >= peak_threshold and current_peak < peak_threshold:
                    peak_ttype = ttype
                current_peak = value
            elif value < prev_value or (break_on_type_change and ttype != types[i - 1]):
                if current_peak >= peak_threshold:
                    if peak_ttype == 'S':
                        current_state = 1
                    elif peak_ttype == 'B':
                        current_state = -1
                else:
                    current_peak = value
                    peak_ttype = 'N'

        elif current_state != 0:
            if value <= norm_threshold:
                current_state = 0
                current_peak = 0
                peak_ttype = 'N'

        signals[i] = current_state

    return signals


class WCEAnomalyDetector:
    "Алгоритм для відстеження 'ефекту розтягнутої гумки' (аномалії) на базі WCE. Рівень аномальності: |body - 5| + |shadow - 5| + |scale - 5| + |volume - 5|"

    #------------------------------
    # Ініціалізація класу
    #------------------------------

    def __init__(self, df: pd.DataFrame, wce_col: str, peak_threshold: int = 6, norm_threshold: int = 3):
        self.df = df
        self.wce_col = wce_col
        self.peak_threshold = peak_threshold
        self.norm_threshold = norm_threshold

    #------------------------------
    # Вимір: аномальність кожної свічки
    #------------------------------

    
    def anomaly_score(self) -> pd.Series:
        "Аномальність кожної свічки: сума відхилень цифр токена від 5. Без даних — 0"
        if self.wce_col not in self.df.columns:
            return pd.Series(0, index=self.df.index)
        anomalies, _ = _tokens_to_arrays(self.df[self.wce_col])
        return pd.Series(anomalies, index=self.df.index)

    #------------------------------
    # Правило: сигнал на розвороті аномалії
    #------------------------------

    
    def calculate(self) -> pd.Series:
        "Вхід (Сигнал): Аномальність зростала і досягла піку >= peak_threshold. У перший момент зниження аномальності генерується сигнал: 1 (BUY), якщо аномалія була на S-токені, -1 (SELL), якщо аномалія була на B-токені. Вихід (Зняття сигналу): Аномальність падає до <= norm_threshold (сигнал стає 0)."

        if self.wce_col not in self.df.columns:
            return pd.Series(0, index=self.df.index)

        anomalies, token_types = _tokens_to_arrays(self.df[self.wce_col])
        signals = _peak_state_machine(anomalies, token_types, self.peak_threshold,
                                      self.norm_threshold, break_on_type_change=False)
        return pd.Series(signals, index=self.df.index)


class WCETrendExhaustionDetector:
    "Алгоритм для відстеження 'параболічного виснаження' на базі WCE. Накопичує аномальність поспіль йдучих свічок одного напрямку, якщо їхня аномальність > norm_threshold."

    #------------------------------
    # Ініціалізація класу
    #------------------------------

    def __init__(self, df: pd.DataFrame, wce_col: str, peak_threshold: int = 15, norm_threshold: int = 3):
        self.df = df
        self.wce_col = wce_col
        self.peak_threshold = peak_threshold
        self.norm_threshold = norm_threshold

    #------------------------------
    # Вимір: накопичена аномальність серії
    #------------------------------

    def _cumulative(self) -> tuple:
        """
        Накопичена аномальність серій свічок одного напрямку з аномальністю > norm_threshold.

        Векторно: свічка продовжує серію, якщо вона й попередня аномальні
        й того самого напрямку; кожна серія — окрема група, у групі — накопичена сума.
        """
        anomalies, types = _tokens_to_arrays(self.df[self.wce_col])
        hot = anomalies > self.norm_threshold
        continues = np.zeros(len(anomalies), dtype=bool)
        if len(anomalies) > 1:
            continues[1:] = hot[1:] & hot[:-1] & (types[1:] == types[:-1])
        run_id = np.cumsum(~continues)
        cumulative = pd.Series(anomalies).groupby(run_id).cumsum().to_numpy()
        return cumulative, types

    
    def anomaly_score(self) -> pd.Series:
        "Накопичена аномальність серії на кожній свічці. Без даних — 0"
        if self.wce_col not in self.df.columns:
            return pd.Series(0, index=self.df.index)
        cumulative, _ = self._cumulative()
        return pd.Series(cumulative, index=self.df.index)

    #------------------------------
    # Правило: сигнал на виснаженні серії
    #------------------------------

    
    def calculate(self) -> pd.Series:
        "Вхід (Сигнал): Кумулятивна аномальність досягла піку >= peak_threshold. У перший момент переривання серії генерується сигнал: 1 (BUY) для S-токенів, -1 (SELL) для B-токенів. Вихід: Кумулятивна аномальність падає до <= norm_threshold."

        if self.wce_col not in self.df.columns:
            return pd.Series(0, index=self.df.index)

        cumulative, token_types = self._cumulative()
        signals = _peak_state_machine(cumulative, token_types, self.peak_threshold,
                                      self.norm_threshold, break_on_type_change=True)
        return pd.Series(signals, index=self.df.index)
