import os
import sys
import json
import copy

try:
    from platformdirs import user_config_dir
except ImportError:
    # Запасний шлях, якщо platformdirs не встановлено (pip install platformdirs).
    # Дає ті самі папки, що й platformdirs для roaming=True
    def user_config_dir(appname, appauthor=None, roaming=True):
        if sys.platform.startswith('win'):
            base = os.environ.get('APPDATA', os.path.expanduser('~'))
        elif sys.platform == 'darwin':
            base = os.path.join(os.path.expanduser('~'), 'Library', 'Application Support')
        else:
            base = os.environ.get('XDG_CONFIG_HOME', os.path.join(os.path.expanduser('~'), '.config'))
        return os.path.join(base, appname)

#==============================
# Шляхи програми
#==============================
#
# Переписано з нуля (план 1.1.6).
#
# ЩО ЗМІНИЛОСЬ:
#   1. Системна папка визначається через platformdirs, а не ручним розбором
#      Windows / Mac / Linux. Розташування те саме, що й було:
#        Linux   — ~/.config/AviTradingSystem
#        Windows — %APPDATA%\AviTradingSystem
#        macOS   — ~/Library/Application Support/AviTradingSystem
#   2. Не «тільки при першому запуску», а ПЕРЕВІРКА ВСЬОГО при кожному запуску:
#      кожна потрібна папка й файл перевіряються окремо, відсутнє дотворюється.
#      Раніше папка створювалась ДО ініціалізації — якщо ініціалізація падала
#      посередині, повторної вже не було ніколи.
#   3. Налаштування доповнюються: якщо в settings.json бракує якогось ключа
#      з DEFAULT_SETTINGS — він дописується, а наявні значення не чіпаються.
#   4. Прибрано демо-стратегію на видаленому rules_engine, файли
#      CreateInsurance (rules.json, strategy_meta.json) і розділ copilot.
#==============================


class PathManager:
    "Керує всіма шляхами програми й тримає папку користувача в повному складі"

    #------------------------------
    # Constants (Можна змінювати)
    #------------------------------

    # Назва нашої папки в системі користувача
    APP_NAME = "AviTradingSystem"

    # Папки, що мають бути в папці користувача (відносно неї)
    REQUIRED_DIRS = [
        "data",
        os.path.join("data", "config"),
        os.path.join("data", "strategies"),
        os.path.join("data", "predictions"),
        "logs",
    ]

    # Налаштування за замовчуванням. Бракує ключа в settings.json — дописуємо
    DEFAULT_SETTINGS = {
        "trading_mode": {
            "type": "Standard",
            "bo_payout_percent": 80.0,
            "bo_bet_size": 10.0,
            "bo_expiration_bars": 1,
            "bo_fixed_time_enabled": False,
            "bo_fixed_time_minutes": 60,
        },
        "risk_management": {
            "stop_loss_percent": 1.5,
            "max_drawdown_session": 5.0,
            "daily_loss_limit": 100.0,
        },
        "downloader": {
            "massive_free_tier": True,
            "massive_api_delay_minutes": 15,
        },
        "notifications": {
            "telegram_enabled": False,
        },
    }

    DEFAULT_HOLIDAYS = {
        "Forex_Weekends": {"description": "Standard Forex weekend close"},
    }

    # Перевірка повного складу робиться один раз за запуск
    _checked = False

    #------------------------------
    # Основні папки
    #------------------------------

    @classmethod
    
    def get_app_dir(cls):
        "Повертає папку, де лежить КОД або ЗКОМПІЛЬОВАНІ файли"
        # frozen = True, якщо це зкомпільована програма (PyInstaller)
        if getattr(sys, 'frozen', False):
            # _MEIPASS — тимчасова папка, куди PyInstaller розпаковує файли
            return sys._MEIPASS
        # Запуск з коду — папка Code
        return os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

    @classmethod
    
    def get_user_data_dir(cls):
        "Повертає папку користувача й при першому зверненні за запуск перевіряє її повний склад"
        user_dir = user_config_dir(cls.APP_NAME, appauthor=False, roaming=True)
        os.makedirs(user_dir, exist_ok=True)

        if not cls._checked:
            cls._checked = True
            cls.ensure_user_data(user_dir)

        return user_dir

    #------------------------------
    # Перевірка повного складу папки користувача
    #------------------------------

    @classmethod
    
    def ensure_user_data(cls, user_dir: str = None) -> list:
        """
        Перевіряє кожну потрібну папку й файл окремо і дотворює відсутнє.

        Можна викликати скільки завгодно разів — наявне не чіпається.

        :return: список того, що довелося створити (порожній — усе було на місці)
        """
        if user_dir is None:
            user_dir = user_config_dir(cls.APP_NAME, appauthor=False, roaming=True)

        created = []

        for rel in cls.REQUIRED_DIRS:
            path = os.path.join(user_dir, rel)
            if not os.path.isdir(path):
                os.makedirs(path, exist_ok=True)
                created.append(rel)

        config_dir = os.path.join(user_dir, "data", "config")

        if cls._ensure_json(os.path.join(config_dir, "settings.json"), cls.DEFAULT_SETTINGS, merge=True):
            created.append("settings.json")

        if cls._ensure_json(os.path.join(config_dir, "market_holidays.json"), cls.DEFAULT_HOLIDAYS, merge=False):
            created.append("market_holidays.json")

        return created

    @classmethod
    def _ensure_json(cls, path: str, defaults: dict, merge: bool) -> bool:
        """
        Створює JSON-файл зі значеннями за замовчуванням, якщо його немає.

        :param merge: True — якщо файл є, дописати відсутні ключі (наявні не чіпати)
        :return: True, якщо файл створено або доповнено
        """
        if not os.path.exists(path):
            cls._write_json(path, defaults)
            return True

        if not merge:
            return False

        try:
            with open(path, 'r', encoding='utf-8') as f:
                current = json.load(f)
        except Exception:
            # Зіпсований файл не перезаписуємо мовчки: кладемо копію поруч
            os.replace(path, path + '.broken')
            cls._write_json(path, defaults)
            return True

        merged, changed = cls._merge_missing(current, defaults)
        if changed:
            cls._write_json(path, merged)
        return changed

    @staticmethod
    def _merge_missing(current: dict, defaults: dict) -> tuple:
        "Дописує в current ключі з defaults, яких бракує. Наявні значення не змінює"
        result = copy.deepcopy(current) if isinstance(current, dict) else {}
        changed = not isinstance(current, dict)
        for key, value in defaults.items():
            if key not in result:
                result[key] = copy.deepcopy(value)
                changed = True
            elif isinstance(value, dict) and isinstance(result[key], dict):
                sub, sub_changed = PathManager._merge_missing(result[key], value)
                if sub_changed:
                    result[key] = sub
                    changed = True
        return result, changed

    @staticmethod
    def _write_json(path: str, data: dict):
        "Запис через тимчасовий файл — обрив посеред запису не лишить порожній файл"
        temp = path + '.tmp'
        with open(temp, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        os.replace(temp, path)

    #------------------------------
    # Конкретні шляхи до файлів (використовувати замість хардкоду)
    #------------------------------

    @classmethod
    
    def get_db_path(cls):
        "Шлях до main.duckdb"
        return os.path.join(cls.get_user_data_dir(), "main.duckdb")

    @classmethod
    
    def get_env_path(cls):
        """
        Шлях до .env з ключами (запасний варіант до keyring, див. Config).

        УВАГА: копія файлу лежить ще й у папці з кодом (Code/.env), але вона
        СТАРА й нікуди не підключена — Config читає саме цю, у теці
        користувача.
        """
        return os.path.join(cls.get_user_data_dir(), '.env')

    @classmethod
    
    def get_trading_state_path(cls):
        """
        Шлях до trading_state.json — депозит, від якого рахується просідання.

        Лежить окремо від налаштувань, бо це не налаштування, а ЗАМІР: цифра
        записується один раз на початку тесту й переживає перезапуски бота.
        """
        return os.path.join(cls.get_user_data_dir(), "data", "config", "trading_state.json")

    @classmethod
    
    def get_settings_path(cls):
        "Шлях до settings.json"
        return os.path.join(cls.get_user_data_dir(), "data", "config", "settings.json")

    @classmethod
    
    def get_holidays_path(cls):
        "Шлях до market_holidays.json"
        return os.path.join(cls.get_user_data_dir(), "data", "config", "market_holidays.json")

    @classmethod
    
    def get_strategies_dir(cls):
        "Шлях до папки зі стратегіями"
        return os.path.join(cls.get_user_data_dir(), "data", "strategies")
