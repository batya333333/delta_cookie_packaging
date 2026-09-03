/*
 * DELTA ROBOT CONTROLLER — MULTISTEPPER FINAL VERSION
 *
 * RoboCookie Edition 🍪🤖
 * - Использование библиотеки MultiStepper для синхронного движения и разгрузки процессора.
 * - Исправлены знаки направления (DIR_SIGN = -1).
 * - Z — глубина (ik_z = -z).
 * - Чистый механический звук (алгоритм Брезенхема внутри MultiStepper).
 */

#include <AccelStepper.h>
#include <MultiStepper.h>
#include <Servo.h>
#include <ArduinoJson.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// =======================================================
// ПИНЫ
// =======================================================
#define M1_DIR_PIN A0
#define M1_PUL_PIN A1
#define M2_DIR_PIN A2
#define M2_PUL_PIN A3
#define M3_DIR_PIN A4
#define M3_PUL_PIN A5
#define GRIPPER_PIN 11

AccelStepper m1(AccelStepper::DRIVER, M1_PUL_PIN, M1_DIR_PIN);
AccelStepper m2(AccelStepper::DRIVER, M2_PUL_PIN, M2_DIR_PIN);
AccelStepper m3(AccelStepper::DRIVER, M3_PUL_PIN, M3_DIR_PIN);

MultiStepper steppers;
Servo gripper;

// =======================================================
// ГЕОМЕТРИЯ DELTA, мм
// =======================================================
const float BASE_RADIUS     = 68.4;   
const float EFFECTOR_RADIUS = 28.8;   
const float UPPER_ARM       = 355.0;  
const float LOWER_ARM       = 710.0;  
const float MOTOR_ANGLES[3] = {-90.0, 30.0, 150.0};

const float STEPS_PER_DEGREE = 20.0;

// =======================================================
// НАСТРОЙКИ НАПРАВЛЕНИЙ
// =======================================================
const float IK_Z_SIGN = -1.0;
const int8_t MOTOR_DIR_SIGN[3] = {-1, -1, -1}; // Вверх едет вверх, вниз едет вниз!
const float MOTOR_ZERO_OFFSET_DEG[3] = {0.0, 0.0, 0.0};
const int8_t RAW_Z_UP_SIGN = -1;

// =======================================================
// РАБОЧАЯ ОБЛАСТЬ И СКОРОСТИ
// =======================================================
const float X_LIMIT_MM = 180.0;
const float Y_LIMIT_MM = 180.0;
const float Z_MIN_MM   = 500.0;  
const float Z_MAX_MM   = 900.0;  

const float RAW_ANGLE_MIN = -50.0;
const float RAW_ANGLE_MAX =  75.0;

// Стартовая скорость. Когда убедишься, что всё работает, можешь поднять до 1500
const float DEFAULT_MAX_SPEED = 600.0;   
const unsigned int DRIVER_MIN_PULSE_US = 30; 

// Размеры ручных шагов
const float CART_XY_STEP_MM = 20.0;
const float CART_Z_STEP_MM  = 20.0;
const long  RAW_Z_STEPS     = 80;
const long  RAW_XY_MAIN     = 80;
const long  RAW_XY_SIDE     = 40;

// =======================================================
// SERIAL И СОСТОЯНИЕ
// =======================================================
const uint16_t SERIAL_BUFFER_LIMIT = 420;
char serialBuffer[SERIAL_BUFFER_LIMIT + 1];
uint16_t serialLen = 0;
int jsonDepth = 0;

struct Point3D {
  float x;
  float y;
  float z;
};

Point3D curPos = {0.0, 0.0, 700.0};
Point3D tarPos = {0.0, 0.0, 700.0};

bool positionSynced = false;
bool isMoving = false;
bool motionUpdatesPose = false;

// =======================================================
// ПРОТОТИПЫ
// =======================================================
void readSerialCommands();
void processSimpleCommand(char cmd);
void processJsonCommand(const char* json);
void printHelp();
void printStatus();

bool parseFloatVariant(JsonVariant v, float &out);
bool readCoordinate(JsonDocument &doc, const char* key, float currentValue, float &out);

float userZToIkZ(float userZ);
float delta_calcAngle(float x, float y, float ikZ, float angle_deg);
bool calculateAngles(float x, float y, float userZ, float angles[3], bool printErrors);
long angleToSteps(uint8_t motorIndex, float rawAngleDeg);
bool setCurrentPoseNoMove(float x, float y, float z);
bool queueCartesianMove(float x, float y, float z);

void runSteppersUntilDone();
void hardStop();
void rawMoveMixed(long s1, long s2, long s3);
void runAutoTestBlocking();

// =======================================================
// SETUP / LOOP
// =======================================================
void setup() {
  Serial.begin(115200);

  m1.setMaxSpeed(DEFAULT_MAX_SPEED); m1.setMinPulseWidth(DRIVER_MIN_PULSE_US);
  m2.setMaxSpeed(DEFAULT_MAX_SPEED); m2.setMinPulseWidth(DRIVER_MIN_PULSE_US);
  m3.setMaxSpeed(DEFAULT_MAX_SPEED); m3.setMinPulseWidth(DRIVER_MIN_PULSE_US);

  steppers.addStepper(m1);
  steppers.addStepper(m2);
  steppers.addStepper(m3);

  gripper.attach(GRIPPER_PIN);
  gripper.write(90);

  m1.setCurrentPosition(0);
  m2.setCurrentPosition(0);
  m3.setCurrentPosition(0);

  printHelp();
}

void loop() {
  bool currentlyMoving = steppers.run();

  if (isMoving && !currentlyMoving) {
    if (motionUpdatesPose) {
      curPos = tarPos;
    }
    isMoving = false;
    motionUpdatesPose = false;
    Serial.println(F("{\"event\":\"done\"}"));
  }

  readSerialCommands();
}

// =======================================================
// ВЫВОД
// =======================================================
void printHelp() {
  Serial.println(F("{\"status\":\"ready\",\"pins\":\"M1 A0/A1, M2 A2/A3, M3 A4/A5\",\"important\":\"MULTISTEPPER MODE. Fixed directions and IK.\"}"));
  Serial.println(F("Commands:"));
  Serial.println(F("  u/d/l/r/s/m        manual: up/down/left/right/stop/menu"));
  Serial.println(F("  {\"type\":\"setpos\",\"x\":0,\"y\":0,\"z\":700}   sync current physical pose"));
  Serial.println(F("  {\"type\":\"move\",\"x\":0,\"y\":0,\"z\":650}     absolute coordinate move"));
  Serial.println(F("  {\"type\":\"nudge\",\"dz\":-20}                 relative move, dz<0 = up"));
  Serial.println(F("  {\"type\":\"raw\",\"motor\":0,\"steps\":100}       raw steps, motor 0=all"));
  Serial.println(F("  {\"type\":\"test\"}                                blocking motor test"));
}

void printStatus() {
  Serial.print(F("{\"status\":\"ok\",\"synced\":"));
  Serial.print(positionSynced ? F("true") : F("false"));
  Serial.print(F(",\"moving\":"));
  Serial.print(isMoving ? F("true") : F("false"));
  Serial.print(F(",\"x\":")); Serial.print(curPos.x, 2);
  Serial.print(F(",\"y\":")); Serial.print(curPos.y, 2);
  Serial.print(F(",\"z\":")); Serial.print(curPos.z, 2);
  Serial.println(F("}"));
}

// =======================================================
// SERIAL READER 
// =======================================================
void resetSerialBuffer() {
  serialLen = 0;
  serialBuffer[0] = '\0';
  jsonDepth = 0;
}

void flushJsonBuffer() {
  serialBuffer[serialLen] = '\0';
  if (serialLen > 0) {
    processJsonCommand(serialBuffer);
  }
  resetSerialBuffer();
}

void readSerialCommands() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (jsonDepth > 0 && serialLen > 0) flushJsonBuffer();
      continue;
    }
    if (jsonDepth == 0) {
      if (c == ' ' || c == '\t') continue;
      if (c == '{') {
        resetSerialBuffer();
        jsonDepth = 1;
        serialBuffer[serialLen++] = c;
        serialBuffer[serialLen] = '\0';
        continue;
      }
      processSimpleCommand(c);
      continue;
    }
    if (serialLen >= SERIAL_BUFFER_LIMIT) {
      resetSerialBuffer();
      Serial.println(F("{\"error\":\"SERIAL_BUFFER_OVERFLOW\"}"));
      continue;
    }
    serialBuffer[serialLen++] = c;
    serialBuffer[serialLen] = '\0';
    if (c == '{') jsonDepth++;
    if (c == '}') {
      jsonDepth--;
      if (jsonDepth <= 0) flushJsonBuffer();
    }
  }
}

// =======================================================
// SIMPLE COMMANDS
// =======================================================
void processSimpleCommand(char cmd) {
  if (cmd == 'm' || cmd == 'h' || cmd == '?') { printHelp(); return; }
  if (cmd == 's') { hardStop(); Serial.println(F("{\"status\":\"stopped\"}")); return; }
  if (cmd == 'p') { printStatus(); return; }
  if (cmd == 't') { runAutoTestBlocking(); return; }

  if (positionSynced) {
    if (cmd == 'u') { queueCartesianMove(curPos.x, curPos.y, curPos.z - CART_Z_STEP_MM); return; }
    if (cmd == 'd') { queueCartesianMove(curPos.x, curPos.y, curPos.z + CART_Z_STEP_MM); return; }
    if (cmd == 'l') { queueCartesianMove(curPos.x - CART_XY_STEP_MM, curPos.y, curPos.z); return; }
    if (cmd == 'r') { queueCartesianMove(curPos.x + CART_XY_STEP_MM, curPos.y, curPos.z); return; }
  } else {
    if (cmd == 'u') { rawMoveMixed(RAW_Z_UP_SIGN * RAW_Z_STEPS, RAW_Z_UP_SIGN * RAW_Z_STEPS, RAW_Z_UP_SIGN * RAW_Z_STEPS); Serial.println(F("{\"status\":\"raw_up\"}")); return; }
    if (cmd == 'd') { rawMoveMixed(-RAW_Z_UP_SIGN * RAW_Z_STEPS, -RAW_Z_UP_SIGN * RAW_Z_STEPS, -RAW_Z_UP_SIGN * RAW_Z_STEPS); Serial.println(F("{\"status\":\"raw_down\"}")); return; }
    if (cmd == 'l') { rawMoveMixed(RAW_XY_MAIN, -RAW_XY_SIDE, -RAW_XY_SIDE); Serial.println(F("{\"status\":\"raw_left\"}")); return; }
    if (cmd == 'r') { rawMoveMixed(-RAW_XY_MAIN, -RAW_XY_SIDE, RAW_XY_SIDE); Serial.println(F("{\"status\":\"raw_right\"}")); return; }
  }

  Serial.println(F("{\"error\":\"UNKNOWN_SIMPLE_COMMAND\"}"));
}

// =======================================================
// JSON PARSING
// =======================================================
bool parseFloatVariant(JsonVariant v, float &out) {
  if (v.isNull()) return false;
  if (v.is<float>() || v.is<double>() || v.is<int>() || v.is<long>()) {
    out = v.as<float>(); return !isnan(out);
  }
  if (v.is<const char*>()) {
    const char* s = v.as<const char*>();
    if (s == NULL) return false;
    char* endPtr;
    double val = strtod(s, &endPtr);
    while (*endPtr == ' ' || *endPtr == '\t') endPtr++;
    if (endPtr == s || *endPtr != '\0') return false;
    out = (float)val;
    return !isnan(out);
  }
  return false;
}

bool readCoordinate(JsonDocument &doc, const char* key, float currentValue, float &out) {
  out = currentValue;
  JsonVariant v = doc[key];
  if (v.isNull()) {
    JsonVariant pos = doc["pos"];
    if (!pos.isNull()) v = pos[key];
  }
  if (v.isNull()) return true;
  if (!parseFloatVariant(v, out)) {
    Serial.print(F("{\"error\":\"BAD_COORDINATE\",\"field\":\"")); Serial.print(key); Serial.println(F("\"}"));
    return false;
  }
  return true;
}

// =======================================================
// JSON COMMANDS
// =======================================================
void processJsonCommand(const char* json) {
  StaticJsonDocument<512> doc;
  DeserializationError err = deserializeJson(doc, json);

  if (err) { Serial.println(F("{\"error\":\"JSON_PARSE_FAIL\"}")); return; }

  const char* type = doc["type"] | "";
  if (type[0] == '\0') type = doc["cmd"] | "";

  if (strcmp(type, "help") == 0 || strcmp(type, "menu") == 0) { printHelp(); return; }
  if (strcmp(type, "status") == 0) { printStatus(); return; }
  
  if (strcmp(type, "stop") == 0 || strcmp(type, "softstop") == 0) { 
    hardStop(); 
    Serial.println(F("{\"status\":\"stopped\"}")); 
    return; 
  }

  if (strcmp(type, "speed") == 0 || strcmp(type, "config") == 0) {
    float speed = DEFAULT_MAX_SPEED;
    bool haveSpeed = !doc["maxSpeed"].isNull() || !doc["speed"].isNull();

    if (!doc["maxSpeed"].isNull()) parseFloatVariant(doc["maxSpeed"], speed);
    if (!doc["speed"].isNull())    parseFloatVariant(doc["speed"], speed);

    if (haveSpeed) {
      speed = constrain(speed, 50.0, 8000.0);
      m1.setMaxSpeed(speed); m2.setMaxSpeed(speed); m3.setMaxSpeed(speed);
      Serial.print(F("{\"status\":\"config_ok\",\"speed\":"));
      Serial.print(speed, 1);
      Serial.println(F("}"));
    }
    return;
  }

  if (strcmp(type, "setpos") == 0 || strcmp(type, "zero") == 0) {
    float x, y, z;
    if (!readCoordinate(doc, "x", curPos.x, x)) return;
    if (!readCoordinate(doc, "y", curPos.y, y)) return;
    if (!readCoordinate(doc, "z", curPos.z, z)) return;

    if (setCurrentPoseNoMove(x, y, z)) {
      positionSynced = true;
      isMoving = false;
      motionUpdatesPose = false;
      Serial.print(F("{\"status\":\"position_synced\",\"z\":")); Serial.print(curPos.z, 2); Serial.println(F("}"));
    }
    return;
  }

  if (strcmp(type, "move") == 0) {
    if (!positionSynced) {
      Serial.println(F("{\"error\":\"NEED_SETPOS\",\"msg\":\"Send setpos first\"}")); return;
    }
    float x, y, z;
    if (!readCoordinate(doc, "x", curPos.x, x)) return;
    if (!readCoordinate(doc, "y", curPos.y, y)) return;
    if (!readCoordinate(doc, "z", curPos.z, z)) return;

    bool relative = doc["relative"] | false;
    if (relative) { x = curPos.x + x; y = curPos.y + y; z = curPos.z + z; }
    queueCartesianMove(x, y, z);
    return;
  }

  if (strcmp(type, "nudge") == 0 || strcmp(type, "rel") == 0) {
    if (!positionSynced) { Serial.println(F("{\"error\":\"NEED_SETPOS\"}")); return; }
    float dx = 0, dy = 0, dz = 0;
    readCoordinate(doc, "dx", 0, dx); readCoordinate(doc, "dy", 0, dy); readCoordinate(doc, "dz", 0, dz);
    queueCartesianMove(curPos.x + dx, curPos.y + dy, curPos.z + dz);
    return;
  }

  if (strcmp(type, "home") == 0) {
    if (!positionSynced) { Serial.println(F("{\"error\":\"NEED_SETPOS\"}")); return; }
    queueCartesianMove(0.0, 0.0, 700.0);
    return;
  }

  if (strcmp(type, "raw") == 0 || strcmp(type, "jog") == 0) {
    int motor = doc["motor"] | 0;
    long steps = doc["steps"] | 0;

    if (steps == 0 && !doc["deg"].isNull()) {
      float deg = 0.0;
      parseFloatVariant(doc["deg"], deg);
      steps = (long)(deg * STEPS_PER_DEGREE);
    }
    if (steps == 0) { Serial.println(F("{\"error\":\"BAD_STEPS\"}")); return; }

    long s1 = 0, s2 = 0, s3 = 0;
    if (motor == 0) { s1 = steps; s2 = steps; s3 = steps; }
    else if (motor == 1) { s1 = steps; }
    else if (motor == 2) { s2 = steps; }
    else if (motor == 3) { s3 = steps; }
    else { Serial.println(F("{\"error\":\"BAD_MOTOR\"}")); return; }

    rawMoveMixed(s1, s2, s3);
    Serial.println(F("{\"status\":\"raw_moving\",\"synced\":false}"));
    return;
  }

  if (strcmp(type, "test") == 0) { runAutoTestBlocking(); return; }

  if (strcmp(type, "grip") == 0) {
    float angle = doc["angle"] | (doc["close"] | false ? 30.0 : 90.0);
    gripper.write(constrain((int)angle, 0, 180));
    Serial.println(F("{\"status\":\"grip_ok\"}"));
    return;
  }

  Serial.println(F("{\"error\":\"UNKNOWN_COMMAND\"}"));
}

// =======================================================
// DELTA IK
// =======================================================
float userZToIkZ(float userZ) {
  return IK_Z_SIGN * userZ;
}

float delta_calcAngle(float x, float y, float ikZ, float angle_deg) {
  float phi = radians(angle_deg);
  float t = BASE_RADIUS - EFFECTOR_RADIUS;

  float x0 = x * cos(phi) + y * sin(phi);
  float y0 = y * cos(phi) - x * sin(phi) - t;
  float z0 = ikZ;

  if (fabs(z0) < 0.001) return NAN;

  float a = (x0*x0 + y0*y0 + z0*z0 + UPPER_ARM*UPPER_ARM - LOWER_ARM*LOWER_ARM) / (2.0 * z0);
  float b = -y0 / z0;
  float d = -(a + b*(-t)) * (a + b*(-t)) + UPPER_ARM*UPPER_ARM * (b*b + 1.0);

  if (d < 0.0) return NAN;

  float yj = ((-t) - a*b - sqrt(d)) / (b*b + 1.0);
  float zj = a + b * yj;

  return atan2(-zj, (-t - yj)) * 180.0 / PI;
}

bool calculateAngles(float x, float y, float userZ, float angles[3], bool printErrors) {
  if (fabs(x) > X_LIMIT_MM || fabs(y) > Y_LIMIT_MM) {
    if (printErrors) { Serial.println(F("{\"error\":\"XY_OUT_OF_RANGE\"}")); }
    return false;
  }
  if (userZ < Z_MIN_MM || userZ > Z_MAX_MM) {
    if (printErrors) { Serial.println(F("{\"error\":\"Z_OUT_OF_RANGE\"}")); }
    return false;
  }

  float ikZ = userZToIkZ(userZ);

  for (int i = 0; i < 3; i++) {
    angles[i] = delta_calcAngle(x, y, ikZ, MOTOR_ANGLES[i]);
    if (isnan(angles[i])) {
      if (printErrors) { Serial.println(F("{\"error\":\"MATH_FAIL\"}")); }
      return false;
    }
  }

  for (int i = 0; i < 3; i++) {
    if (angles[i] < RAW_ANGLE_MIN || angles[i] > RAW_ANGLE_MAX) {
      if (printErrors) { Serial.println(F("{\"error\":\"ANGLE_OUT_OF_RANGE\"}")); }
      return false;
    }
  }

  return true;
}

long angleToSteps(uint8_t motorIndex, float rawAngleDeg) {
  float correctedAngle = rawAngleDeg + MOTOR_ZERO_OFFSET_DEG[motorIndex];
  float steps = correctedAngle * STEPS_PER_DEGREE * MOTOR_DIR_SIGN[motorIndex];
  return (long)(steps >= 0.0 ? steps + 0.5 : steps - 0.5);
}

bool setCurrentPoseNoMove(float x, float y, float z) {
  float angles[3];
  if (!calculateAngles(x, y, z, angles, true)) return false;

  m1.setCurrentPosition(angleToSteps(0, angles[0]));
  m2.setCurrentPosition(angleToSteps(1, angles[1]));
  m3.setCurrentPosition(angleToSteps(2, angles[2]));

  curPos.x = x; curPos.y = y; curPos.z = z;
  tarPos = curPos;
  return true;
}

bool queueCartesianMove(float x, float y, float z) {
  float angles[3];
  if (!calculateAngles(x, y, z, angles, true)) return false;

  long targetPositions[3]; 
  targetPositions[0] = angleToSteps(0, angles[0]);
  targetPositions[1] = angleToSteps(1, angles[1]);
  targetPositions[2] = angleToSteps(2, angles[2]);

  steppers.moveTo(targetPositions);

  tarPos.x = x; tarPos.y = y; tarPos.z = z;
  isMoving = true;
  motionUpdatesPose = true;

  Serial.print(F("{\"status\":\"moving\",\"z\":")); Serial.print(z, 2); Serial.println(F("}"));
  return true;
}

// =======================================================
// RAW / TEST / STOP
// =======================================================

void hardStop() {
  long stopPos[3];
  stopPos[0] = m1.currentPosition();
  stopPos[1] = m2.currentPosition();
  stopPos[2] = m3.currentPosition();
  steppers.moveTo(stopPos); 
  isMoving = false;
  motionUpdatesPose = false;
  positionSynced = false;
}

void rawMoveMixed(long s1, long s2, long s3) {
  long targetPositions[3];
  targetPositions[0] = m1.currentPosition() + (s1 * MOTOR_DIR_SIGN[0]);
  targetPositions[1] = m2.currentPosition() + (s2 * MOTOR_DIR_SIGN[1]);
  targetPositions[2] = m3.currentPosition() + (s3 * MOTOR_DIR_SIGN[2]);
  
  steppers.moveTo(targetPositions);
  isMoving = true;
  motionUpdatesPose = false;
  positionSynced = false;
}

void runSteppersUntilDone() {
  while (steppers.run()) {
    // Чистая математика MultiStepper делает всю работу
  }
}

void runAutoTestBlocking() {
  Serial.println(F("{\"status\":\"test_start\"}"));
  positionSynced = false;
  isMoving = false;
  motionUpdatesPose = false;

  for (uint8_t motor = 1; motor <= 3; motor++) {
    Serial.print(F("{\"test\":\"motor_forward\",\"motor\":")); Serial.print(motor); Serial.println(F("}"));
    
    long s1 = (motor == 1) ? 200 : 0;
    long s2 = (motor == 2) ? 200 : 0;
    long s3 = (motor == 3) ? 200 : 0;
    rawMoveMixed(s1, s2, s3);
    runSteppersUntilDone();
    delay(300);

    Serial.print(F("{\"test\":\"motor_back\",\"motor\":")); Serial.print(motor); Serial.println(F("}"));
    rawMoveMixed(-s1, -s2, -s3);
    runSteppersUntilDone();
    delay(300);
  }

  Serial.println(F("{\"status\":\"test_done\",\"synced\":false}"));
}