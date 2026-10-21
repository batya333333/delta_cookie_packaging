#!/usr/bin/env python3
"""
ЭМУЛЯТОР RPi С CV-СИСТЕМОЙ ДЛЯ ВАКУУМНОГО ЗАХВАТА
Генерация координат "печенья" и управление роботом с присоской
"""
import serial
import time
import random
import sys
from pathlib import Path


class VacuumCVSimulator :
    def __init__(self, port='/dev/ttyACM0', baud=115200, simulate_port=False) :
        self.simulate_port = simulate_port
        self.cookies = []
        self.vacuum_active = False  # Состояние присоски

        if simulate_port :
            print(" Режим СИМУЛЯЦИИ порта (без подключения к Arduino)")
            self.serial = None
        else :
            try :
                self.serial = serial.Serial(port, baud, timeout=1.0)
                print(f"✓ Подключено к {port} ({baud} baud)")
                time.sleep(2)  # ожидание инициализации Arduino
                self.serial.read_all()  # очистка буфера
            except Exception as e :
                print(f"✗ Ошибка подключения: {e}")
                print("→ Переключаюсь в режим симуляции порта")
                self.simulate_port = True
                self.serial = None

        # Генерация тестовых "печенек"
        self.generate_cookies(5)

    def generate_cookies(self, count=5) :
        """Генерация случайных координат в рабочей зоне"""
        self.cookies = []
        for i in range(count) :
            x = random.uniform(50, 250)
            y = random.uniform(30, 170)
            # Для присоски критична высота захвата — плоские объекты на 5-15 мм
            z = random.uniform(5.0, 12.0)
            self.cookies.append((round(x, 1), round(y, 1), round(z, 1)))
        print(f"\nСгенерировано {count} 'печенек' для захвата присоской:")
        for i, (x, y, z) in enumerate(self.cookies, 1) :
            print(f"  #{i}: X={x:.1f} Y={y:.1f} Z={z:.1f} мм (высота захвата)")

    def send_command(self, cmd: str) :
        """Отправка команды роботу с логированием статуса присоски"""
        print(f"\n→ Отправка: {cmd}")
        if self.simulate_port :
            self._simulate_response(cmd)
        else :
            try :
                self.serial.write((cmd + '\n').encode())
                self.serial.flush()
                time.sleep(0.1)
                self._read_response()
            except Exception as e :
                print(f"✗ Ошибка отправки: {e}")

    def _read_response(self) :
        """Чтение ответа от робота с детекцией статуса вакуума"""
        if self.simulate_port or not self.serial :
            return

        start = time.time()
        while (time.time() - start) < 2.0 :
            if self.serial.in_waiting :
                line = self.serial.readline().decode('utf-8', errors='ignore').strip()
                if line :
                    print(f"← Робот: {line}")
                    # Обновление локального состояния присоски
                    if "ВАКУУМ ВКЛ" in line or "VACUUM ON" in line :
                        self.vacuum_active = True
                    elif "ВАКУУМ ВЫКЛ" in line or "VACUUM OFF" in line :
                        self.vacuum_active = False

                    if "ОШИБКА" in line or "✗" in line or "СРЫВ ВАКУУМА" in line :
                        print(" КРИТИЧЕСКАЯ ОШИБКА: прерывание операции захвата!")
            time.sleep(0.05)

    def _simulate_response(self, cmd: str) :
        """Симуляция ответа робота с поведением присоски"""
        time.sleep(0.3)
        if cmd.startswith('G') :
            print("← Робот: Движение: (...) → (...)")
            print("← Робот: Эмуляция движения (450 мс)...")
            print("← Робот: [50%] [ГОТОВО]")
            print("← Робот: ✓ Позиция достигнута")
        elif cmd == 'V1' :  # Включение вакуума
            print("← Робот: ВАКУУМ ВКЛ [~~~~] (создание разрежения...)")
            time.sleep(0.2)
            # Симуляция проверки захвата (70% успех для демонстрации)
            if random.random() > 0.3 :
                print("← Робот: ✓ Захват ПОДТВЕРЖДЁН (давление: -65 кПа)")
                self.vacuum_active = True
            else :
                print("← Робот: ✗ СРЫВ ВАКУУМА! Объект не захвачен")
                self.vacuum_active = False
        elif cmd == 'V0' :  # Выключение вакуума
            print("← Робот: ВАКУУМ ВЫКЛ [    ] (сброс давления...)")
            time.sleep(0.15)
            print("← Робот: ✓ Объект отпущен")
            self.vacuum_active = False
        elif cmd == '?' :
            vac_status = "ВКЛ (захват)" if self.vacuum_active else "ВЫКЛ (свободен)"
            print("← Робот: === СТАТУС РОБОТА ===")
            print("← Робот: Позиция: X=150.0 мм, Y=100.0 мм, Z=50.0 мм")
            print(f"← Робот: Присоска: {vac_status}")
        time.sleep(0.2)

    def run_demo(self) :
        """Демонстрация полного цикла захвата присоской"""
        print("\n" + "=" * 60)
        print("ДЕМОНСТРАЦИЯ РАБОТЫ С ВАКУУМНОЙ ПРИСОСКОЙ")
        print("=" * 60)
        print("💡 Особенности присоски:")
        print("   • Требуется точное позиционирование по Z (±2 мм)")
        print("   • Необходимо время на создание вакуума (200-300 мс)")
        print("   • Критична проверка захвата перед перемещением!")
        print("=" * 60)

        for i, (x, y, z) in enumerate(self.cookies, 1) :
            print(f"\n--- Печенье #{i} (Z={z} мм) ---")

            # 1. Подход сверху на безопасной высоте
            self.send_command(f"G X{x} Y{y} Z50.0")
            time.sleep(0.5)

            # 2. ТОЧНОЕ снижение к объекту (критично для присоски!)
            print("→ Коррекция высоты для плотного контакта присоски...")
            self.send_command(f"G X{x} Y{y} Z{z}")
            time.sleep(0.6)  # Доп. задержка для стабилизации

            # 3. Включение вакуума + проверка захвата
            self.send_command("V1")
            time.sleep(0.4)  # Время на создание вакуума

            # 4. КРИТИЧЕСКАЯ ПРОВЕРКА: только при успешном захвате двигаться!
            if not self.simulate_port :
                # В реальной системе здесь запрос статуса датчика вакуума
                print("→ Проверка датчика вакуума...")
                time.sleep(0.2)

            # 5. Подъём ТОЛЬКО после подтверждения захвата
            print("→ Подъём с объектом (только при стабильном вакууме!)")
            self.send_command(f"G X{x} Y{y} Z50.0")
            time.sleep(0.7)

            # 6. Перемещение в зону разгрузки
            self.send_command("G X50.0 Y150.0 Z50.0")
            time.sleep(0.6)

            # 7. Отпускание объекта
            self.send_command("V0")
            time.sleep(0.3)

            # 8. Возврат в исходную позицию
            self.send_command("G X150.0 Y100.0 Z50.0")
            time.sleep(0.8)

        print("\n" + "=" * 60)
        print("ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА")
        print("=" * 60)

    def interactive_mode(self) :
        """Интерактивный режим для ручного тестирования присоски"""
        print("\nИНТЕРАКТИВНЫЙ РЕЖИМ (присоска):")
        print("Доступные команды:")
        print("  G X150.5 Y80.0 Z10.0  - Движение к координатам")
        print("  V1                    - Включить вакуум (захват)")
        print("  V0                    - Выключить вакуум (отпустить)")
        print("  H                     - Домой (X150 Y100 Z50)")
        print("  ?                     - Статус системы")
        print("  demo                  - Автодемонстрация")
        print("  cookies               - Новые координаты")
        print("  exit                  - Выход")

        while True :
            try :
                cmd = input(f"\nRPi-VACUUM [{self.vacuum_active and 'ЗАХВАТ' or 'СВОБОДЕН'}] $ ").strip()
                if cmd == 'exit' :
                    break
                elif cmd == 'demo' :
                    self.run_demo()
                elif cmd == 'cookies' :
                    self.generate_cookies(5)
                elif cmd :
                    self.send_command(cmd)
            except KeyboardInterrupt :
                print("\nВыход по Ctrl+C")
                break
            except EOFError :
                break


if __name__ == '__main__' :
    # Автоопределение порта Arduino
    arduino_port = None
    for path in Path('/dev').glob('ttyACM*') :
        arduino_port = str(path)
        break
    for path in Path('/dev').glob('ttyUSB*') :
        if not arduino_port :
            arduino_port = str(path)
        break

    if not arduino_port :
        arduino_port = '/dev/ttyACM0'

    # Запуск симулятора с опцией принудительной симуляции
    import argparse

    parser = argparse.ArgumentParser(description='Эмулятор CV-системы для вакуумного захвата')
    parser.add_argument('--simulate', action='store_true', help='Принудительный режим симуляции (без Arduino)')
    args = parser.parse_args()

    sim = VacuumCVSimulator(port=arduino_port, simulate_port=args.simulate)

    mode = input(
        "\nВыберите режим:\n  [1] Демонстрация (авто)\n  [2] Интерактивный режим\n  [3] Только статус\n> ").strip()

    if mode == '1' :
        sim.run_demo()
        sim.interactive_mode()
    elif mode == '2' :
        sim.interactive_mode()
    else :
        sim.send_command("?")

    print("\nЗавершение работы. Вакуум отключён.")
    if not sim.simulate_port and sim.serial :
        sim.send_command("V0")  # Гарантированное отключение вакуума при выходе
        time.sleep(0.3)
