import os 
from core.PathManager import PathManager

#==============================
# Глобальні параметри програми
#==============================
#
# Тут живе все, що спільне для всієї програми: ключі бірж і сервісів,
# шляхи, сталі, які потрібні кільком модулям одразу.
#

#------------------------------
# Шляхи до системних директорій
#------------------------------

root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path_to_json_predictions_dir = None  # визначається при першому зверненні

#------------------------------
# NGram: параметри за замовчуванням (план 1.3.15)
#------------------------------
#
# Раніше min_occurrences був 10 у NGramPredictor і 20 у NGramAnalyzer,
# хоча домовлялись про 30. Тепер одне значення для обох.

NGRAM_LENGTH = 3            # скільки токенів в історії патерну
NGRAM_TOP = 10              # скільки найчастіших продовжень зберігати
NGRAM_MIN_OCCURRENCES = 30  # мінімум появ патерну, щоб його враховувати
NGRAM_TOLERANCE = 1         # допуск цифр токена при злитті схожих історій
NGRAM_ROAD = 1              # на скільки токенів уперед прогноз



# WCE за замовчуванням для IndicatorProcessor і AlgorithmProcessor (колонка WCE_{період}).
# Період і метод розкиду (див. WCE.DEVIATION_METHODS). При завантаженні WCE не рахується.
DOWNLOAD_WCE_PERIOD = 20
DOWNLOAD_WCE_METHOD = 'mean'

def ensure_predictions_dir_exists():
    "Перевіряє та створює директорію для прогнозів за потреби"
    global path_to_json_predictions_dir
    if path_to_json_predictions_dir is None:
        path_to_json_predictions_dir = os.path.join(PathManager.get_user_data_dir(), "data", "predictions")

    if not os.path.exists(path_to_json_predictions_dir):
        os.makedirs(path_to_json_predictions_dir, exist_ok=True)

    return path_to_json_predictions_dir