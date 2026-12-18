from core.Package import PACKAGE_STATUS

#==============================
# Команди, шаблони маршрутів та базові правила Воріт Диспетчера
#==============================
#
# Окремий файл конфігурації поведінки Диспетчера:
#   1. перелік базових команд (list_assets, get_data, run_module, analyze_asset, custom_route);
#   2. побудова маршруту (прямі та паралельні етапи) під кожну команду;
#   3. базові правила «Воріт узгодженості», які відсікають помилкові або брудні дані
#      ще до того, як вони потраплять до наступних модулів чи майбутнього «Головного мозку».
#
# У міру розвитку проєкту нові команди, стратегії перемаршрутизації та правила воріт
# додаються сюди без переписування самого двигуна Dispatcher.py.
#==============================

#------------------------------
# Назви базових команд
#------------------------------

CMD_LIST_ASSETS = "list_assets"
CMD_GET_DATA = "get_data"
CMD_RUN_MODULE = "run_module"
CMD_ANALYZE_ASSET = "analyze_asset"
CMD_CUSTOM_ROUTE = "custom_route"

SUPPORTED_COMMANDS = (
    CMD_LIST_ASSETS,
    CMD_GET_DATA,
    CMD_RUN_MODULE,
    CMD_ANALYZE_ASSET,
    CMD_CUSTOM_ROUTE,
)

#------------------------------
# Статуси рейсу та режими етапів
#------------------------------

TRIP_STATUS = {
    "COMPLETED": "Completed",   # Увесь маршрут пройдено чисто
    "PARTIAL": "Partial",       # Пройдено з частковими зауваженнями / помилками окремих пунктів
    "BLOCKED": "Blocked",       # Зупинено воротами (хвіст маршруту відкинуто)
    "FAILED": "Failed",         # Технічний збій або невірна команда
}

MODE_DIRECT = "direct"          # Послідовне виконання етапу
MODE_PARALLEL = "parallel"      # Паралельне виконання незалежних кроків етапу

#------------------------------
# Назви воріт і стоп-факти якості даних
#------------------------------

GATE_DEFAULT = "default_gate"
GATE_DATA = "data_gate"
GATE_BRAIN = "brain_gate"

# Факти від DataProvider, за наявності яких суворі ворота не пускають дані далі
BLOCKING_DATA_FACTS = {
    "DATA_GAPS_DETECTED",
    "STALE_DATA",
    "INSUFFICIENT_BARS",
}

# Порядок модулів алгоритмів за замовчуванням для повного аналізу активу
DEFAULT_ANALYSIS_MODULES = ("indicators", "patterns", "smc", "mosaic")


#==============================
# Побудова маршрутів за командами
#==============================

def build_route(command: str, payload: dict = None, params: dict = None) -> list:
    """
    Формує маршрут рейсу (список етапів) для заданої команди.

    Кожен етап має структуру:
      {
          "mode": "direct" | "parallel",
          "steps": [{"task": "<назва задачі>", "params": {...}}, ...],
          "gate": "<назва правила воріт>"
      }
    """
    payload = payload or {}
    params = params or {}

    if command not in SUPPORTED_COMMANDS:
        raise ValueError(f"Невідома команда Диспетчера: '{command}'")

    # 1. Перелік доступних активів у БД
    if command == CMD_LIST_ASSETS:
        return [
            {
                "mode": MODE_DIRECT,
                "steps": [{"task": "available_assets", "params": dict(params)}],
                "gate": GATE_DEFAULT,
            }
        ]

    # 2. Завантаження та перевірка чистих даних активу
    if command == CMD_GET_DATA:
        return [
            {
                "mode": MODE_DIRECT,
                "steps": [{"task": "market_data", "params": dict(params)}],
                "gate": GATE_DATA,
            }
        ]

    # 3. Точковий запуск одного модуля логіки (прямий маршрут: дані -> ворота -> модуль)
    if command == CMD_RUN_MODULE:
        module_task = params.get("module") or params.get("task")
        if not isinstance(module_task, str) or not module_task.strip():
            raise ValueError("Для команди 'run_module' потрібно вказати params['module'] (напр. 'indicators')")
        module_task = module_task.strip()

        stages = []
        # Якщо готову таблицю свічок ще не передали у payload['data'] — першим кроком беремо з БД
        if "data" not in payload:
            data_params = dict(params.get("data_params") or {})
            if "limit" in params and "limit" not in data_params:
                data_params["limit"] = params["limit"]
            if module_task == "mosaic" and "passports" not in params and "formulas" not in params and "mosaic" not in params:
                data_params.setdefault("include_mosaic_passports", True)
            stages.append({
                "mode": MODE_DIRECT,
                "steps": [{"task": "market_data", "params": data_params}],
                "gate": GATE_DATA,
            })

        module_params = _extract_module_params(module_task, params)
        stages.append({
            "mode": MODE_DIRECT,
            "steps": [{"task": module_task, "params": module_params}],
            "gate": GATE_BRAIN,
        })
        return stages

    # 4. Повний збір аналітики по монеті (прямий крок даних -> ворота -> паралельні алгоритми -> ворота мозку)
    if command == CMD_ANALYZE_ASSET:
        requested_modules = params.get("modules")
        if requested_modules is None:
            # Беремо ті модулі зі стандартного набору, для яких передані налаштування, або всі 4
            configured = [m for m in DEFAULT_ANALYSIS_MODULES if m in params]
            modules = configured if configured else list(DEFAULT_ANALYSIS_MODULES)
        else:
            if not isinstance(requested_modules, (list, tuple)) or not requested_modules:
                raise ValueError("Параметр 'modules' має бути непорожнім списком назв модулів")
            modules = list(requested_modules)

        stages = []
        if "data" not in payload:
            data_params = dict(params.get("data_params") or {})
            if "limit" in params and "limit" not in data_params:
                data_params["limit"] = params["limit"]
            if "mosaic" in modules and "passports" not in params and "formulas" not in params and "mosaic" not in params:
                data_params.setdefault("include_mosaic_passports", True)
            stages.append({
                "mode": MODE_DIRECT,
                "steps": [{"task": "market_data", "params": data_params}],
                "gate": GATE_DATA,
            })

        parallel_steps = [
            {"task": mod_name, "params": _extract_module_params(mod_name, params)}
            for mod_name in modules
        ]
        stages.append({
            "mode": MODE_PARALLEL if len(parallel_steps) > 1 else MODE_DIRECT,
            "steps": parallel_steps,
            "gate": GATE_BRAIN,
        })
        return stages

    # 5. Довільний маршрут (для Пісочниці та майбутніх динамічних сценаріїв)
    route = params.get("route")
    if not isinstance(route, (list, tuple)) or not route:
        raise ValueError("Для команди 'custom_route' потрібно передати непорожній список етапів у params['route']")
    return _normalize_custom_route(route)


def _extract_module_params(module_task: str, params: dict) -> dict:
    "Готує словник параметрів для конкретного модуля"
    out = {}
    if "include_source" in params:
        out["include_source"] = params["include_source"]

    if module_task == "indicators":
        out["indicators"] = params.get("indicators", "all")
    elif module_task == "patterns":
        out["patterns"] = params.get("patterns", "all")
    elif module_task == "smc":
        out["smc"] = params.get("smc") if "smc" in params else params.get("algorithms", "all")
        if "fractal_window" in params:
            out["fractal_window"] = params["fractal_window"]
    elif module_task == "mosaic":
        if "mosaic" in params:
            out["mosaic"] = params["mosaic"]
        else:
            for key in ("passports", "formulas", "kind", "measure", "include_universal"):
                if key in params:
                    out[key] = params[key]
    else:
        # Для будь-яких нових модулів передаємо однойменний підсловник або всі params
        sub = params.get(module_task)
        out = dict(sub) if isinstance(sub, dict) else dict(params)
    return out


def _normalize_custom_route(route) -> list:
    "Приводить користувацький список етапів до стандартного формату"
    normalized = []
    for idx, stage in enumerate(route, start=1):
        if not isinstance(stage, dict) or "steps" not in stage:
            raise ValueError(f"Етап #{idx} у custom_route має бути словником із ключем 'steps'")
        mode = stage.get("mode", MODE_DIRECT)
        if mode not in (MODE_DIRECT, MODE_PARALLEL):
            raise ValueError(f"Невідомий режим етапу '{mode}' (очікується '{MODE_DIRECT}' або '{MODE_PARALLEL}')")
        steps = stage["steps"]
        if not isinstance(steps, (list, tuple)) or not steps:
            raise ValueError(f"Етап #{idx} має містити хоча б один крок у 'steps'")
        clean_steps = []
        for step in steps:
            if isinstance(step, str):
                clean_steps.append({"task": step, "params": {}})
            elif isinstance(step, dict) and isinstance(step.get("task"), str) and step["task"].strip():
                clean_steps.append({"task": step["task"].strip(), "params": dict(step.get("params") or {})})
            else:
                raise ValueError(f"Некоректний опис кроку в етапі #{idx}: {step}")
        normalized.append({
            "mode": mode,
            "steps": clean_steps,
            "gate": stage.get("gate", GATE_DEFAULT),
        })
    return normalized


#==============================
# Базові правила «Воріт узгодженості»
#==============================

def evaluate_gate(
    gate_name: str,
    stage_results: list,
    strict_gates: bool = True,
    gate_options: dict = None,
) -> dict:
    """
    Перевіряє результати етапу й вирішує, чи можна пускати рейс далі.

    :param gate_name: назва воріт (GATE_DEFAULT, GATE_DATA, GATE_BRAIN)
    :param stage_results: список пар [(task_name, Package), ...] цього етапу
    :param strict_gates: True — суворий бойовий режим; False — м'який режим (для Пісочниці)
    :param gate_options: додаткові опції (ignore_facts, block_on_partial)
    :return: {
        'gate': gate_name,
        'allow': bool,
        'reason': str | None,
        'triggered_by': [...],
        'reroute': list | None   # резерв для динамічної підміни хвоста маршруту
    }
    """
    options = gate_options or {}
    ignore_facts = set(options.get("ignore_facts") or ())
    block_on_partial = bool(options.get("block_on_partial", False))

    failed_status = PACKAGE_STATUS["STATUS_FAILED"]
    partial_status = PACKAGE_STATUS["STATUS_PARTIAL"]

    failed_tasks = [
        task_name
        for task_name, pkg in stage_results
        if pkg.status == failed_status
    ]
    all_failed = len(failed_tasks) == len(stage_results) and len(stage_results) > 0

    # 1. Якщо впали ВСІ кроки етапу — далі їхати фізично нікуди навіть у м'якому режимі
    if all_failed:
        return {
            "gate": gate_name,
            "allow": False,
            "reason": f"усі кроки етапу завершились помилкою ({', '.join(failed_tasks)})",
            "triggered_by": failed_tasks,
            "reroute": None,
        }

    # 2. Ворота даних (після DataProvider)
    if gate_name == GATE_DATA:
        if failed_tasks:
            return {
                "gate": gate_name,
                "allow": False,
                "reason": "помилка отримання вхідних даних",
                "triggered_by": failed_tasks,
                "reroute": None,
            }

        if strict_gates:
            blocking_hits = []
            for _, pkg in stage_results:
                for fact in pkg.task_result.get("facts", []):
                    code = fact.get("code") if isinstance(fact, dict) else None
                    if code in BLOCKING_DATA_FACTS and code not in ignore_facts:
                        blocking_hits.append(code)
            if blocking_hits:
                return {
                    "gate": gate_name,
                    "allow": False,
                    "reason": f"дані не пройшли ворота якості: {', '.join(blocking_hits)}",
                    "triggered_by": blocking_hits,
                    "reroute": None,
                }

    # 3. Ворота перед «Головним мозком» (після розрахункових модулів)
    elif gate_name == GATE_BRAIN:
        if strict_gates and failed_tasks:
            return {
                "gate": gate_name,
                "allow": False,
                "reason": f"обов'язковий модуль завершився збоєм: {', '.join(failed_tasks)}",
                "triggered_by": failed_tasks,
                "reroute": None,
            }

        if strict_gates and block_on_partial:
            partial_tasks = [
                task_name
                for task_name, pkg in stage_results
                if pkg.status == partial_status
            ]
            if partial_tasks:
                return {
                    "gate": gate_name,
                    "allow": False,
                    "reason": f"частковий результат заблоковано суворими воротами: {', '.join(partial_tasks)}",
                    "triggered_by": partial_tasks,
                    "reroute": None,
                }

    # 4. Базові ворота за замовчуванням
    else:
        if strict_gates and failed_tasks:
            return {
                "gate": gate_name,
                "allow": False,
                "reason": f"крок завершився помилкою: {', '.join(failed_tasks)}",
                "triggered_by": failed_tasks,
                "reroute": None,
            }

    return {
        "gate": gate_name,
        "allow": True,
        "reason": None,
        "triggered_by": [],
        "reroute": None,
    }
