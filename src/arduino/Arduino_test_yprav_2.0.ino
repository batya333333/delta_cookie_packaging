/*
 * DELTA ROBOT CONTROLLER v3.7
 * Оптимизирован рабочий диапазон.
 * ВНИМАНИЕ: Используйте Z в диапазоне 500-900.
 *
 * Система координат углов:
 *   0°   — плечо горизонтально, направлено от центра
 *   90°  — плечо вертикально вниз
 *   180° — плечо горизонтально, параллельно полу (верхнее положение)
 *
 * Допустимый диапазон углов: 26° – 180°
 */

#include <AccelStepper.h>
#include <Servo.h>
#include <ArduinoJson.h>

// ============= ГЕОМЕТРИЯ (мм) =============
const float BASE_RADIUS     = 68.4;
const float EFFECTOR_RADIUS = 28.8;
const float UPPER_ARM       = 355.0;
const float LOWER_ARM       = 710.0;
const float MOTOR_ANGLES[]  = {-90.0, 30.0, 150.0};

const float STEPS_PER_DEGREE = 40.0;

// ============= ПРЕДЕЛЫ УГЛОВ =============
// Соглашение: 0° = горизонталь от центра, 90° = вниз, 180° = горизонталь сверху
const float ANGLE_MIN = 26.0;   // конструктивный минимум
const float ANGLE_MAX = 180.0;  // верхнее плечо параллельно полу

// ============= ПИНЫ =============
#define M1_DIR_PIN A0
#define M1_PUL_PIN A1
#define M2_DIR_PIN A2
#define M2_PUL_PIN A3
#define M3_DIR_PIN A4
#define M3_PUL_PIN A5

AccelStepper m1(AccelStepper::DRIVER, M1_PUL_PIN, M1_DIR_PIN);
AccelStepper m2(AccelStepper::DRIVER, M2_PUL_PIN, M2_DIR_PIN);
AccelStepper m3(AccelStepper::DRIVER, M3_PUL_PIN, M3_DIR_PIN);

Servo gripper;

struct Point3D { float x, y, z; };
Point3D curPos = {0, 0, 700};
Point3D tarPos = {0, 0, 700};
bool isMoving = false;

String inputBuffer = "";

// ============= SETUP =============
void setup() {
  Serial.begin(115200);

  m1.setMaxSpeed(1500); m1.setAcceleration(500);
  m2.setMaxSpeed(1500); m2.setAcceleration(500);
  m3.setMaxSpeed(1500); m3.setAcceleration(500);

  gripper.attach(11);
  gripper.write(90);

  m1.setCurrentPosition(0);
  m2.setCurrentPosition(0);
  m3.setCurrentPosition(0);

  Serial.println(F("{\"status\":\"ready\","
                   "\"msg\":\"Use Z between 500 and 900. Angle range: 26-180 deg.\"}"));
}

// ============= LOOP =============
void loop() {
  m1.run(); m2.run(); m3.run();

  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (inputBuffer.length() > 0) {
        processCommand(inputBuffer);
        inputBuffer = "";
      }
    } else {
      inputBuffer += c;
    }
  }

  static unsigned long lastCheck = 0;
  if (millis() - lastCheck > 100) {
    lastCheck = millis();
    if (isMoving &&
        m1.distanceToGo() == 0 &&
        m2.distanceToGo() == 0 &&
        m3.distanceToGo() == 0) {
      curPos = tarPos;
      isMoving = false;
      Serial.println(F("{\"event\":\"done\"}"));
    }
  }
}

// ============= ОБРАБОТКА КОМАНД =============
void processCommand(String json) {
  StaticJsonDocument<256> doc;
  DeserializationError err = deserializeJson(doc, json);
  if (err) {
    Serial.println(F("{\"error\":\"JSON_PARSE_FAIL\"}"));
    return;
  }

  const char* type = doc["type"] | "";

  // Команда для прямой проверки моторов (на 10 градусов)
  // Примечание: test-команда обходит IK и проверку углов намеренно
  if (strcmp(type, "test") == 0) {
    m1.move(10 * STEPS_PER_DEGREE);
    m2.move(10 * STEPS_PER_DEGREE);
    m3.move(10 * STEPS_PER_DEGREE);
    isMoving = true;
    Serial.println(F("{\"status\":\"testing_motors\"}"));
    return;
  }

  if (strcmp(type, "move") == 0) {
    float tx = doc.containsKey("x") ? doc["x"].as<float>() : curPos.x;
    float ty = doc.containsKey("y") ? doc["y"].as<float>() : curPos.y;
    float tz = doc.containsKey("z") ? doc["z"].as<float>() : curPos.z;

    if (calculateAndMove(tx, ty, tz)) {
      tarPos = {tx, ty, tz};
      isMoving = true;
    }
  }
  else if (strcmp(type, "grip") == 0) {
    gripper.write(doc["close"] == true ? 30 : 90);
  }
}

// ============= ОБРАТНАЯ КИНЕМАТИКА =============
/*
 * Возвращает угол в системе atan2 (диапазон примерно -180..0 для рабочей зоны).
 * Перевод в пользовательскую систему: user_angle = -raw_angle_deg
 *   raw =   0° → user =   0° (горизонталь от центра)
 *   raw = -90° → user =  90° (вертикально вниз)
 *   raw = -180°→ user = 180° (горизонталь сверху)
 */
float delta_calcAngle(float x, float y, float z, float angle_deg) {
  float phi = radians(angle_deg);
  float t = BASE_RADIUS - EFFECTOR_RADIUS;

  float x0 = x * cos(phi) + y * sin(phi);
  float y0 = y * cos(phi) - x * sin(phi) - t;
  float z0 = z;

  float a = (x0*x0 + y0*y0 + z0*z0 + UPPER_ARM*UPPER_ARM - LOWER_ARM*LOWER_ARM)
            / (2.0 * z0);
  float b = -y0 / z0;
  float d = -(a + b*(-t))*(a + b*(-t)) + UPPER_ARM*UPPER_ARM*(b*b + 1.0);

  if (d < 0) return NAN;

  float yj = ((-t) - a*b - sqrt(d)) / (b*b + 1.0);
  float zj = a + b * yj;
  return atan2(-zj, (-t - yj)) * 180.0 / PI;
}

// ============= РАСЧЁТ И ДВИЖЕНИЕ =============
bool calculateAndMove(float x, float y, float z) {
  // Защита от деления на ноль в IK
  if (z == 0) {
    Serial.println(F("{\"error\":\"Z_ZERO_NOT_ALLOWED\"}"));
    return false;
  }

  // --- Расчёт углов (в системе atan2) ---
  float angles[3];
  for (int i = 0; i < 3; i++) {
    angles[i] = delta_calcAngle(x, y, z, MOTOR_ANGLES[i]);
    if (isnan(angles[i])) {
      Serial.print(F("{\"error\":\"MATH_FAIL\",\"motor\":"));
      Serial.print(i + 1);
      Serial.print(F(",\"at_z\":"));
      Serial.print(z);
      Serial.println(F(",\"msg\":\"Point unreachable\"}"));
      return false;
    }
  }

  // --- Проверка допустимого диапазона углов ---
  // Перевод из системы atan2 в пользовательскую: user = -raw
  for (int i = 0; i < 3; i++) {
    float userAngle = angles[i];

    if (userAngle < ANGLE_MIN || userAngle > ANGLE_MAX) {
      Serial.print(F("{\"error\":\"ANGLE_OUT_OF_RANGE\",\"motor\":"));
      Serial.print(i + 1);
      Serial.print(F(",\"angle\":"));
      Serial.print(userAngle, 1);
      Serial.print(F(",\"allowed_min\":"));
      Serial.print(ANGLE_MIN, 1);
      Serial.print(F(",\"allowed_max\":"));
      Serial.print(ANGLE_MAX, 1);
      Serial.println(F("}"));
      return false;
    }
  }

  // --- Всё в норме — отправляем моторы ---
  m1.moveTo(angles[0] * STEPS_PER_DEGREE);
  m2.moveTo(angles[1] * STEPS_PER_DEGREE);
  m3.moveTo(angles[2] * STEPS_PER_DEGREE);
  return true;
}
