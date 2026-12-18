import os
import sys
import logging
from logging.handlers import RotatingFileHandler

#==============================
# Журнал подій програми
#==============================
#
# Окремий модуль журналу. OtherUtils._handle_error лишається як є —
# його задача продовжити роботу будь-якою ціною. Задача цього модуля
# інша: щоб після запуску лишався СЛІД того, що відбувалось.
#
# Як користуватись у будь-якому модулі:
#
#   from core.Logger import get_logger
#   log = get_logger(__name__)
#   log.info("Записано нових рядків: %s", len(df))
#
# Куди пишеться:
#   1. у консоль — як раніше print;
#   2. у файл logs/avi.log у папці користувача (PathManager).
#      Файл не росте безмежно: по 5 МБ, зберігаються 5 останніх.
#==============================


class Logger:
    "Налаштовує журнал один раз на весь запуск і видає іменовані журнали модулям"

    #------------------------------
    # Constants (Можна змінювати)
    #------------------------------

    ROOT_NAME = "avi"
    FILE_NAME = "avi.log"
    MAX_BYTES = 5 * 1024 * 1024
    BACKUP_COUNT = 5
    LEVEL = logging.INFO

    FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

    _configured = False

    #------------------------------
    # Налаштування (один раз)
    #------------------------------

    @classmethod
    def _configure(cls):
        "Створює обробники консолі й файлу. Повторний виклик нічого не робить"
        if cls._configured:
            return

        root = logging.getLogger(cls.ROOT_NAME)
        root.setLevel(cls.LEVEL)
        root.propagate = False
        formatter = logging.Formatter(cls.FORMAT, cls.DATE_FORMAT)

        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        root.addHandler(console)

        # Файл — лише якщо вдалось визначити папку користувача.
        # Без файлу програма все одно працює: журнал іде в консоль
        try:
            from core.PathManager import PathManager
            logs_dir = os.path.join(PathManager.get_user_data_dir(), "logs")
            os.makedirs(logs_dir, exist_ok=True)
            file_handler = RotatingFileHandler(
                os.path.join(logs_dir, cls.FILE_NAME),
                maxBytes=cls.MAX_BYTES,
                backupCount=cls.BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
        except Exception as e:
            root.warning("Журнал у файл недоступний, лише консоль: %s", e)

        cls._configured = True

    #------------------------------
    # Видача журналу модулю
    #------------------------------

    @classmethod
    def get(cls, name: str = None) -> logging.Logger:
        "Повертає журнал модуля. name — зазвичай __name__ (наприклад, 'data.DataBaseManager')"
        cls._configure()
        if not name:
            return logging.getLogger(cls.ROOT_NAME)
        return logging.getLogger(f"{cls.ROOT_NAME}.{name}")


def get_logger(name: str = None) -> logging.Logger:
    "Скорочення для Logger.get(name)"
    return Logger.get(name)
