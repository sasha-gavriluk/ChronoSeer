from dataclasses import dataclass, field

#==============================
# Клас Task
#==============================

PACKAGE_STATUS = {
    "STATUS_PENDING"             : "Pending",       # Очікує 
    "STATUS_PROCESSING"          : "Processing",    # В роботі 
    "STATUS_COMPLETED"           : "Completed",     # Завершено 
    "STATUS_FAILED"              : "Failed",        # Помилка   
    "STATUS_PARTIAL"             : "Partial"        # Частковий 
}

ALLOWED_KEYS_RESULT = {"facts", "error"}
ALLOWED_KEYS_TASK = { "task"}

@dataclass
class Package:
    """
    В основі системи лежить поняття ПАКЕТ. 
    Пакет – це одиниця роботи системи, яка містить всі дані, необхідні для її виконання.
    Пакет може містити будь-які дані, але для зручності роботи з ними використовуються спеціальні класи.
 
    Клас для використання як і Task (запит) так і Result (результат виконання запиту).

    task_id - ідентифікатор запиту
    as_of - Час на момент виконання запиту.
    payload - дані запиту
    params - параметри запиту
    schema_version - версія схеми
    status - статус виконання запиту
    task_result - результат виконання запиту
    """
    
    task_id: str
    as_of: int
    status: str
    task_result: dict
    payload: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self):
        self.validation()

    def validation(self):
        # 1. Перевірка task_id на неповність порожнього рядка
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id має бути непорожнім рядком")

        # 2. Перевірка status на наявність вірних
        if self.status not in PACKAGE_STATUS.values():
            raise ValueError(f"Невідомий статус: {self.status}")

        # 3. Перевірка на тип словник
        if not isinstance(self.task_result, dict):
            raise TypeError("task_result має бути словником")
        if not isinstance(self.payload, dict):
            raise TypeError("payload має бути словником")
        if not isinstance(self.params, dict):
            raise TypeError("params має бути словником")

        # 4. Перевірка ключів внутрішнього словника
        keys = self.task_result.keys()
        is_valid = (keys == ALLOWED_KEYS_RESULT) or (keys == ALLOWED_KEYS_TASK)

        if not is_valid:
            raise ValueError("Має бути рівно один ключ або task або рівно два ключа facts, error") 
                
        # 5. Перевірка schema_version на число 
        if not isinstance(self.schema_version, int) or self.schema_version < 0:
            raise ValueError("schema_version має бути цілим невід'ємним числом")