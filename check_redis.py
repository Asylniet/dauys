#!/usr/bin/env python
"""
Скрипт для проверки доступности сервера Redis

Запуск: python check_redis.py
"""

import redis
import sys

def check_redis_connection(host='localhost', port=6379, db=0):
    """
    Проверяет доступность Redis сервера

    Args:
        host (str): Хост Redis сервера
        port (int): Порт Redis сервера
        db (int): Номер базы данных Redis
    """
import redis
import sys
import os

def check_redis_connection():
    """Проверяет соединение с Redis и выводит информацию о статусе"""
    print("\n===== Проверка подключения к Redis =====\n")
    try:
        # Попытка подключения к Redis
        r = redis.Redis(host='localhost', port=6379, db=0, socket_timeout=2)
        r.ping()
        print("✅ Соединение с Redis установлено успешно!")
        print("   Redis работает и доступен на localhost:6379")
        return True
    except redis.ConnectionError as e:
        print("❌ Ошибка подключения к Redis: Redis не запущен или недоступен")
        print(f"   Техническая информация об ошибке: {str(e)}")
        return False
    except Exception as e:
        print(f"❌ Неожиданная ошибка при проверке Redis: {str(e)}")
        return False

def provide_instructions():
    """Выводит инструкции по установке и запуску Redis"""
    print("\n===== Инструкции по настройке Redis =====\n")
    print("1️⃣ Установка Redis:")

    # Инструкции в зависимости от операционной системы
    if sys.platform.startswith('linux'):
        print("   Linux (Ubuntu/Debian): sudo apt-get install redis-server")
        print("   Linux (RHEL/CentOS): sudo yum install redis")
    elif sys.platform == 'darwin':
        print("   macOS (через Homebrew): brew install redis")
    elif sys.platform == 'win32' or sys.platform == 'cygwin':
        print("   Windows: скачайте Redis с https://github.com/tporadowski/redis/releases")

    print("\n2️⃣ Запуск Redis:")
    if sys.platform.startswith('linux'):
        print("   Linux: sudo systemctl start redis")
        print("   или: redis-server")
    elif sys.platform == 'darwin':
        print("   macOS: brew services start redis")
        print("   или: redis-server /usr/local/etc/redis.conf")
    elif sys.platform == 'win32' or sys.platform == 'cygwin':
        print("   Windows: запустите redis-server.exe")

    print("\n3️⃣ Проверка запуска Redis:")
    print("   redis-cli ping")
    print("   (должен ответить: PONG)")

    print("\n4️⃣ После настройки Redis перезапустите приложение")

if __name__ == "__main__":
    # Проверяем наличие библиотеки redis
    try:
        import redis
    except ImportError:
        print("❌ Библиотека Redis для Python не установлена")
        print("   Установите её командой: pip install redis")
        sys.exit(1)

    connection_successful = check_redis_connection()

    if not connection_successful:
        provide_instructions()
    else:
        print("\n✅ Redis настроен правильно и готов к использованию с приложением!")
    # Returns:
    #     bool: True если Redis доступен, иначе False

    try:
        r = redis.Redis(host=host, port=port, db=db)
        response = r.ping()
        print(f"Соединение с Redis ({host}:{port}/{db}) установлено успешно. Ответ: {response}")
        return True
    except redis.ConnectionError as e:
        print(f"Ошибка соединения с Redis ({host}:{port}/{db}): {str(e)}")
        print("Убедитесь, что Redis запущен и доступен по указанному адресу.")
        return False
    except Exception as e:
        print(f"Неизвестная ошибка при подключении к Redis: {str(e)}")
        return False

if __name__ == "__main__":
    if check_redis_connection():
        print("\nРекомендации для запуска Redis:")
        print("- На Windows: redis-server.exe")
        print("- На Linux/Mac: redis-server или systemctl start redis")
        print("- Через Docker: docker run --name redis -p 6379:6379 -d redis")
        sys.exit(0)
    else:
        print("\nРекомендации по устранению проблемы:")
        print("1. Установите Redis, если он не установлен:")
        print("   - Windows: https://github.com/tporadowski/redis/releases")
        print("   - Linux: sudo apt-get install redis-server")
        print("   - Mac: brew install redis")
        print("\n2. Запустите Redis сервер:")
        print("   - Windows: redis-server.exe")
        print("   - Linux/Mac: redis-server или systemctl start redis")
        print("   - Docker: docker run --name redis -p 6379:6379 -d redis")
        print("\n3. Проверьте, что порт 6379 не заблокирован фаерволом")
        sys.exit(1)
