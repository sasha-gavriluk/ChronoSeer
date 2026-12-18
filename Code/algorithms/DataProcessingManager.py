import pandas as pd
from algorithms.patterns.PatternDetector import PatternDetector
from algorithms.indicators.IndicatorProcessor import IndicatorProcessor
from algorithms.smc.AlgorithmProcessor import AlgorithmProcessor

# План 1.3.34: прибрано додавання шляху до видаленого AI_Lab у sys.path
# і зайві імпорти (WCE, numpy, AlgorithmProcessor, sys, os).
# Надалі цей файл стає реєстром папки algorithms (завдання 3).

class DataProcessingManager:
    "Головний менеджер для оркестрації обробки даних (індикатори, патерни, алгоритми)"
    
    #------------------------------
    # Ініціалізація класу
    #------------------------------

    def __init__(self, data: pd.DataFrame, indicators_params=None, pattern_params=None, algorithm_params=None, algorithm_processor_class=AlgorithmProcessor):
        self.data = data
        self.processed_data = data.copy()

        self.indicator_processor = IndicatorProcessor(
            self.data, self.processed_data, indicators_params
        )
        self.pattern_detector = PatternDetector(
            self.data, self.processed_data, pattern_params
        )
        self.algorithm_processor = algorithm_processor_class(
            self.data, self.processed_data, algorithm_params
        )

    #------------------------------
    # Головний оркестратор
    #------------------------------

    
    def process_all(self):
        "Головний процес послідовної обробки: індикатори -> патерни -> алгоритми"
        self.indicator_processor.process_data()
        self.pattern_detector.process_data()
        self.algorithm_processor.process_data()
        return self.processed_data