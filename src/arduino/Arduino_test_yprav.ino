/*
 * Управление шаговыми двигателями и сервоприводами
 * Прием команд по Serial из Python
 */

#include <AccelStepper.h>
#include <Servo.h>
#include <ArduinoJson.h>  // Установите библиотеку ArduinoJson через менеджер библиотек

// ============= ПИНЫ ПОДКЛЮЧЕНИЯ =============
// Шаговые двигатели (драйверы A4988 / DRV8825)
const int STEP_X = 2;      // Пин STEP для оси X
const int DIR_X = 3;       // Пин DIR для оси X
const int ENABLE_X = 4;    // Пин ENABLE для оси X

const int STEP_Y = 5;      // Пин STEP для оси Y
const int DIR_Y = 6;       // Пин DIR для оси Y
const int ENABLE_Y = 7;    // Пин ENABLE для оси Y

const int STEP_Z = 8;      // Пин STEP для оси Z
const int DIR_Z = 9;       // Пин DIR для оси Z
const int ENABLE_Z = 10;   // Пин ENABLE для оси Z

// Серво-захват
const int SERVO_PIN = 11;  // Пин для сервопривода

// Концевые выключатели (опционально)
const int LIMIT_X_MIN = 12;
const int LIMIT_X_MAX = 13;
const int LIMIT_Y_MIN = A0;
const int LIMIT_Y_MAX = A1;
const int LIMIT_Z_MIN = A2;
const int LIMIT_Z_MAX = A3;

// ============= ПАРАМЕТРЫ РОБОТА =============
// Длины звеньев (для обратной кинематики) - в мм
const float L1 = 150.0;     // Длина первого звена
const float L2 = 120.0;     // Длина второго звена
const float L3 = 80.0;      // Длина третьего звена (захват)

// Преобразование мм в шаги
const float MM_PER_STEP_X = 0.05;   // мм на один шаг для оси X
const float MM_PER_STEP_Y = 0.05;   // мм на один шаг для оси Y
const float MM_PER_STEP_Z = 0.025;  // мм на один шаг для оси Z

// Рабочая зона (в мм)
const float WORKSPACE_X_MIN = 0;
const float WORKSPACE_X_MAX = 300;
const float WORKSPACE_Y_MIN = 0;
const float WORKSPACE_Y_MAX = 300;
const float WORKSPACE_Z_MIN = 0;
const float WORKSPACE_Z_MAX = 150;

// Безопасная зона для парковки (в мм)
const float HOME_X = 150;
const float HOME_Y = 150;
const float HOME_Z = 100;

// ============= ГЛОБАЛЬНЫЕ ОБЪЕКТЫ =============
// Шаговые двигатели
AccelStepper stepperX(AccelStepper::DRIVER, STEP_X, DIR_X);
AccelStepper stepperY(AccelStepper::DRIVER, STEP_Y, DIR_Y);
AccelStepper stepperZ(AccelStepper::DRIVER, STEP_Z, DIR_Z);

// Серво-захват
Servo gripper;

// ============= СТРУКТУРЫ ДАННЫХ =============
// Точка в 3D пространстве
struct Point3D {
  float x;
  float y;
  float z;
};

// Углы суставов
struct JointAngles {
  float theta1;  // угол первого сустава (в градусах)
  float theta2;  // угол второго сустава
  float theta3;  // угол третьего сустава
};

// Текущее состояние робота
Point3D currentPosition = {0, 0, 0};
Point3D targetPosition = {0, 0, 0};
bool gripperClosed = false;
bool moving = false;

// ============= ПРОТОТИПЫ ФУНКЦИЙ =============
void setupPins();
void setupMotors();
void processSerialCommand();
bool moveToPosition(float x, float y, float z);
JointAngles calculateIK(Point3D target);
bool checkSafety(Point3D target);
void controlGripper(bool close);
void emergencyStop();
void sendStatus();
void homeRobot();
void printHelp();

// ============= SETUP =============
void setup() {
  Serial.begin(115200);
  while (!Serial) { ; }  // Ожидание Serial (для Arduino с USB)
  
  Serial.println("\n===================================");
  Serial.println("🤖 ROBOT CONTROLLER INITIALIZING");
  Serial.println("===================================");
  
  setupPins();
  setupMotors();
  
  // Инициализация серво
  gripper.attach(SERVO_PIN);
  gripper.write(90);  // Открыто
  
  // Возврат в домашнюю позицию
  homeRobot();
  
  Serial.println("✅ Robot ready!");
  Serial.println("📋 Commands: MOVE, GRIP, STATUS, HOME, HELP");
  printHelp();
}

// ============= LOOP =============
void loop() {
  // Обработка входящих команд
  if (Serial.available() > 0) {
    processSerialCommand();
  }
  
  // Поддержка движения шаговых двигателей
  if (stepperX.distanceToGo() != 0) stepperX.run();
  if (stepperY.distanceToGo() != 0) stepperY.run();
  if (stepperZ.distanceToGo() != 0) stepperZ.run();
  
  // Проверка концевых выключателей (для безопасности)
  checkLimitSwitches();
  
  // Небольшая задержка для стабильности
  delay(1);
}

// ============= НАСТРОЙКА ПИНОВ =============
void setupPins() {
  // Пины enable для драйверов (активный LOW)
  pinMode(ENABLE_X, OUTPUT);
  pinMode(ENABLE_Y, OUTPUT);
  pinMode(ENABLE_Z, OUTPUT);
  
  digitalWrite(ENABLE_X, LOW);  // Включаем драйверы
  digitalWrite(ENABLE_Y, LOW);
  digitalWrite(ENABLE_Z, LOW);
  
  // Концевые выключатели (с подтяжкой)
  pinMode(LIMIT_X_MIN, INPUT_PULLUP);
  pinMode(LIMIT_X_MAX, INPUT_PULLUP);
  pinMode(LIMIT_Y_MIN, INPUT_PULLUP);
  pinMode(LIMIT_Y_MAX, INPUT_PULLUP);
  pinMode(LIMIT_Z_MIN, INPUT_PULLUP);
  pinMode(LIMIT_Z_MAX, INPUT_PULLUP);
}

// ============= НАСТРОЙКА МОТОРОВ =============
void setupMotors() {
  // Максимальная скорость (шагов/сек)
  stepperX.setMaxSpeed(2000);
  stepperY.setMaxSpeed(2000);
  stepperZ.setMaxSpeed(1500);
  
  // Ускорение (шагов/сек²)
  stepperX.setAcceleration(1000);
  stepperY.setAcceleration(1000);
  stepperZ.setAcceleration(800);
  
  // Текущая скорость
  stepperX.setSpeed(400);
  stepperY.setSpeed(400);
  stepperZ.setSpeed(300);
}

// ============= ОБРАБОТКА КОМАНД С PYTHON =============
void processSerialCommand() {
  String command = Serial.readStringUntil('\n');
  command.trim();  // Удаляем пробелы и переводы строк
  
  if (command.length() == 0) return;
  
  Serial.println("📨 Received: " + command);
  
  // Парсинг JSON
  StaticJsonDocument<256> doc;
  DeserializationError error = deserializeJson(doc, command);
  
  if (error) {
    Serial.println("❌ Invalid JSON format");
    return;
  }
  
  // Определение типа команды
  const char* cmdType = doc["type"];
  
  if (strcmp(cmdType, "move") == 0) {
    // Команда перемещения
    float x = doc["x"] | targetPosition.x;
    float y = doc["y"] | targetPosition.y;
    float z = doc["z"] | targetPosition.z;
    
    Serial.print("🎯 Moving to: ");
    Serial.print(x); Serial.print(", ");
    Serial.print(y); Serial.print(", ");
    Serial.println(z);
    
    if (moveToPosition(x, y, z)) {
      Serial.println("✅ Move completed");
    } else {
      Serial.println("❌ Move failed");
    }
    
  } else if (strcmp(cmdType, "grip") == 0) {
    // Команда захвата
    bool close = doc["close"] | false;
    controlGripper(close);
    Serial.println(close ? "✅ Gripper closed" : "✅ Gripper opened");
    
  } else if (strcmp(cmdType, "status") == 0) {
    // Запрос статуса
    sendStatus();
    
  } else if (strcmp(cmdType, "home") == 0) {
    // Возврат в домашнюю позицию
    homeRobot();
    
  } else if (strcmp(cmdType, "stop") == 0) {
    // Экстренная остановка
    emergencyStop();
    
  } else if (strcmp(cmdType, "help") == 0) {
    // Справка
    printHelp();
    
  } else {
    Serial.println("❌ Unknown command");
  }
}

// ============= ПЕРЕМЕЩЕНИЕ В ТОЧКУ =============
bool moveToPosition(float x, float y, float z) {
  // Создаем целевую точку
  Point3D target = {x, y, z};
  
  // Проверка безопасности
  if (!checkSafety(target)) {
    Serial.println("⚠️ Safety check failed");
    return false;
  }
  
  // Вычисление обратной кинематики
  JointAngles angles = calculateIK(target);
  
  // Проверка углов на допустимость (опционально)
  
  // Преобразование координат в шаги
  long stepsX = (x - currentPosition.x) / MM_PER_STEP_X;
  long stepsY = (y - currentPosition.y) / MM_PER_STEP_Y;
  long stepsZ = (z - currentPosition.z) / MM_PER_STEP_Z;
  
  // Планирование движения
  stepperX.move(stepsX);
  stepperY.move(stepsY);
  stepperZ.move(stepsZ);
  
  // Сохраняем целевую позицию
  targetPosition = target;
  moving = true;
  
  // Ожидание завершения движения (неблокирующее)
  unsigned long startTime = millis();
  while ((stepperX.distanceToGo() != 0 || 
          stepperY.distanceToGo() != 0 || 
          stepperZ.distanceToGo() != 0) &&
         millis() - startTime < 30000) {  // Таймаут 30 секунд
    
    stepperX.run();
    stepperY.run();
    stepperZ.run();
    
    // Проверка концевых выключателей
    checkLimitSwitches();
    
    delay(1);
  }
  
  // Обновляем текущую позицию
  currentPosition = target;
  moving = false;
  
  return true;
}

// ============= ОБРАТНАЯ КИНЕМАТИКА =============
JointAngles calculateIK(Point3D target) {
  JointAngles angles = {0, 0, 0};
  
  // Упрощенная обратная кинематика для SCARA-подобного робота
  float x = target.x;
  float y = target.y;
  float z = target.z;
  
  // Вычисление расстояния до цели в плоскости XY
  float r = sqrt(x*x + y*y);
  
  // Проверка достижимости
  if (r > L1 + L2) {
    Serial.println("⚠️ Target beyond reach");
    return angles;
  }
  
  // Угол базового сустава (theta1)
  angles.theta1 = atan2(y, x) * 180.0 / PI;
  
  // Угол локтевого сустава (theta2) - используем закон косинусов
  float cosTheta2 = (r*r - L1*L1 - L2*L2) / (2 * L1 * L2);
  cosTheta2 = constrain(cosTheta2, -1, 1);  // Защита от NaN
  angles.theta2 = acos(cosTheta2) * 180.0 / PI;
  
  // Угол запястья (theta3) - для вертикального перемещения
  angles.theta3 = z;  // Упрощенно: вертикальное перемещение линейное
  
  // Корректировка углов для вашей конкретной конструкции
  angles.theta1 = constrain(angles.theta1, -90, 90);
  angles.theta2 = constrain(angles.theta2, 0, 180);
  
  return angles;
}

// ============= ПРОВЕРКА БЕЗОПАСНОСТИ =============
bool checkSafety(Point3D target) {
  // Проверка рабочей зоны
  if (target.x < WORKSPACE_X_MIN || target.x > WORKSPACE_X_MAX) {
    Serial.print("❌ X out of workspace: "); Serial.println(target.x);
    return false;
  }
  if (target.y < WORKSPACE_Y_MIN || target.y > WORKSPACE_Y_MAX) {
    Serial.print("❌ Y out of workspace: "); Serial.println(target.y);
    return false;
  }
  if (target.z < WORKSPACE_Z_MIN || target.z > WORKSPACE_Z_MAX) {
    Serial.print("❌ Z out of workspace: "); Serial.println(target.z);
    return false;
  }
  
  // Проверка концевых выключателей
  if (digitalRead(LIMIT_X_MIN) == LOW || digitalRead(LIMIT_X_MAX) == LOW ||
      digitalRead(LIMIT_Y_MIN) == LOW || digitalRead(LIMIT_Y_MAX) == LOW ||
      digitalRead(LIMIT_Z_MIN) == LOW || digitalRead(LIMIT_Z_MAX) == LOW) {
    Serial.println("⚠️ Limit switch triggered!");
    return false;
  }
  
  return true;
}

// ============= УПРАВЛЕНИЕ ЗАХВАТОМ =============
void controlGripper(bool close) {
  if (close) {
    gripper.write(30);   // Закрыть (угол зависит от вашего серво)
    gripperClosed = true;
  } else {
    gripper.write(90);   // Открыть
    gripperClosed = false;
  }
  delay(500);  // Ждем, пока серво выполнит команду
}

// ============= ЭКСТРЕННАЯ ОСТАНОВКА =============
void emergencyStop() {
  Serial.println("🛑 EMERGENCY STOP!");
  
  // Останавливаем двигатели
  stepperX.stop();
  stepperY.stop();
  stepperZ.stop();
  
  // Отключаем драйверы
  digitalWrite(ENABLE_X, HIGH);
  digitalWrite(ENABLE_Y, HIGH);
  digitalWrite(ENABLE_Z, HIGH);
  
  // Открываем захват
  gripper.write(90);
  
  while (true) {
    // Бесконечный цикл - требуется перезагрузка
    Serial.println("🛑 System halted - press RESET");
    delay(5000);
  }
}

// ============= ПРОВЕРКА КОНЦЕВЫХ ВЫКЛЮЧАТЕЛЕЙ =============
void checkLimitSwitches() {
  if (digitalRead(LIMIT_X_MIN) == LOW) {
    Serial.println("⚠️ X MIN limit reached");
    stepperX.stop();
    stepperX.setCurrentPosition(0);
  }
  if (digitalRead(LIMIT_X_MAX) == LOW) {
    Serial.println("⚠️ X MAX limit reached");
    stepperX.stop();
  }
  // Аналогично для Y и Z
}

// ============= ОТПРАВКА СТАТУСА =============
void sendStatus() {
  StaticJsonDocument<256> doc;
  
  doc["type"] = "status";
  doc["x"] = currentPosition.x;
  doc["y"] = currentPosition.y;
  doc["z"] = currentPosition.z;
  doc["gripper"] = gripperClosed;
  doc["moving"] = moving;
  doc["temp"] = 25;  // Температура (если есть датчик)
  
  serializeJson(doc, Serial);
  Serial.println();  // Добавляем перевод строки
}

// ============= ВОЗВРАТ В ДОМАШНЮЮ ПОЗИЦИЮ =============
void homeRobot() {
  Serial.println("🏠 Homing robot...");
  moveToPosition(HOME_X, HOME_Y, HOME_Z);
  controlGripper(false);  // Открыть захват
  Serial.println("✅ Robot homed");
}

// ============= ВЫВОД СПРАВКИ =============
void printHelp() {
  Serial.println("\n📖 AVAILABLE COMMANDS:");
  Serial.println("  {\"type\":\"move\",\"x\":150,\"y\":150,\"z\":50}  - Move to position");
  Serial.println("  {\"type\":\"grip\",\"close\":true}              - Close gripper");
  Serial.println("  {\"type\":\"grip\",\"close\":false}             - Open gripper");
  Serial.println("  {\"type\":\"status\"}                           - Get robot status");
  Serial.println("  {\"type\":\"home\"}                             - Return to home");
  Serial.println("  {\"type\":\"stop\"}                             - Emergency stop");
  Serial.println("  {\"type\":\"help\"}                             - Show this help");
  Serial.println();
}
