#include <Pololu3piPlus2040.h>
#include <Scheduler.h>
#include <ArduinoJson.h>
#include <Wire.h>
#include <SparkFun_VL53L5CX_Library.h>
#include <Arduino.h>

#include "Odometry.h"
#include "MelodyPlayer.h"

#define UART_TX_BUFFER_SIZE 1024
#define BUZZER_PIN 7  // Buzzer is connected to PWM pin GP7

char uartTxBuffer[UART_TX_BUFFER_SIZE];
volatile bool uartTxPending = false;

// Melody definition
// MelodyPlayer::Note myMelody[] = {
//   { 2000, 100 }, // High-pitched, short beep (Car parking sensor tone)
// };
//const int melodyLength = sizeof(myMelody) / sizeof(myMelody[0]);
MelodyPlayer::Note myMelody[] = {
  {330,125}, {392,125}, {440,250}, {440,125}, {0,125},
  {440,125}, {494,125}, {523,250}, {523,125}, {0,125},
  {523,125}, {587,125}, {494,250}, {494,125}, {0,125},
  {440,125}, {392,125}, {440,250}, {0,125},

  {330,125}, {392,125}, {440,250}, {440,125}, {0,125},
  {440,125}, {494,125}, {523,250}, {523,125}, {0,125},
  {523,125}, {587,125}, {494,250}, {494,125}, {0,125},
  {440,125}, {392,125}, {440,250}, {0,125},

  {330,125}, {392,125}, {440,250}, {440,125}, {0,125},
  {440,125}, {523,125}, {587,250}, {587,125}, {0,125},
  {587,125}, {659,125}, {698,250}, {698,125}, {0,125},
  {659,125}, {587,125}, {659,125}, {440,250}, {0,125},

  {440,125}, {494,125}, {523,250}, {523,125}, {0,125},
  {587,250}, {659,125}, {440,250}, {0,125},
  {440,125}, {523,125}, {494,250}, {494,125}, {0,125},
  {523,125}, {440,125}, {494,250}, {0,250},

  {440,250}, {440,125},

  // Repeat section
  {440,125}, {494,125}, {523,250}, {523,125}, {0,125},
  {523,125}, {587,125}, {494,250}, {494,125}, {0,125},
  {440,125}, {392,125}, {440,250}, {0,125},

  {330,125}, {392,125}, {440,250}, {440,125}, {0,125},
  {440,125}, {494,125}, {523,250}, {523,125}, {0,125},
  {523,125}, {587,125}, {494,250}, {494,125}, {0,125},
  {440,125}, {392,125}, {440,250}, {0,125},

  {330,125}, {392,125}, {440,250}, {440,125}, {0,125},
  {440,125}, {523,125}, {587,250}, {587,125}, {0,125},
  {587,125}, {659,125}, {698,250}, {698,125}, {0,125},
  {659,125}, {587,125}, {659,125}, {440,250}, {0,125},

  {440,125}, {494,125}, {523,250}, {523,125}, {0,125},
  {587,250}, {659,125}, {440,250}, {0,125},
  {440,125}, {523,125}, {494,250}, {494,125}, {0,125},
  {523,125}, {440,125}, {494,250}, {0,250},

  // Ending
  {659,250}, {0,125}, {0,250}, {698,250}, {0,125}, {0,250},
  {659,125}, {659,125}, {0,125}, {784,125}, {0,125}, {659,125}, {587,125}, {0,125}, {0,250},
  {587,250}, {0,125}, {0,250}, {523,250}, {0,125}, {0,250},
  {494,125}, {523,125}, {0,125}, {494,125}, {0,125}, {440,500},

  {659,250}, {0,125}, {0,250}, {698,250}, {0,125}, {0,250},
  {659,125}, {659,125}, {0,125}, {784,125}, {0,125}, {659,125}, {587,125}, {0,125}, {0,250},
  {587,250}, {0,125}, {0,250}, {523,250}, {0,125}, {0,250},
  {494,125}, {523,125}, {0,125}, {494,125}, {0,125}, {440,500}
};
const int melodyLength = sizeof(myMelody) / sizeof(myMelody[0]);
MelodyPlayer player(BUZZER_PIN, myMelody, melodyLength, 50);

//-------------------------
// Hardware Objects
//-------------------------
Motors motors;
Encoders encoders;
ButtonA buttonA;
UART myUART(28, 29);
IMU imu;
SparkFun_VL53L5CX myImager;
VL53L5CX_ResultsData measurementData;

//-------------------------
// Odometry
//-------------------------
Odometry odom(37.5, 75, 12, 98);
int lastRightCount = 0;
int lastLeftCount  = 0;

//-------------------------
// Teleop & Control
//-------------------------
int desiredSpeedLeft = 0;
int desiredSpeedRight = 0;
unsigned long lastCommandTime = 0;
const unsigned long commandTimeout = 1000;
bool motionEnabled = false;
bool buzzerEnabled = false;
bool toggleB = true;

const float Kp = 1.0;
const float Ki = 1.5;
float intErrorLeft = 0;
float intErrorRight = 0;

//-------------------------
// Sensor Resolution
//-------------------------
int imageResolution = 0;
int imageWidth = 0;

//-------------------------
// Global Snapshots (NEW)
//-------------------------
struct {
  float x, y, theta;
  float vL, vR;
} odomData;

struct {
  int ax, ay, az;
} imuData;

struct {
  uint16_t grid[64];
  int res;
  int w;
  bool valid;
} tofData;


//-------------------------
// UART RX (commands)
//-------------------------
void pollUART() {
  static String uartBuffer = "";

  while (myUART.available()) {
    char c = myUART.read();
    if (c == '\n') {
      String jsonMessage = uartBuffer;
      uartBuffer = "";
      jsonMessage.trim();

      StaticJsonDocument<128> doc;
      if (!deserializeJson(doc, jsonMessage)) {
        if (doc.containsKey("vl") && doc.containsKey("vr")) {
          desiredSpeedLeft = doc["vl"];
          desiredSpeedRight = doc["vr"];
          lastCommandTime = millis();
        }
        if (doc.containsKey("motion")) {
          motionEnabled = doc["motion"];
        }
        if (doc.containsKey("buzzer")) {
          buzzerEnabled = doc["buzzer"];
          toggleB = doc["buzzer"];
        }
      }
    } else {
      uartBuffer += c;
    }
  }
  delay(1);
  yield();
}

//-------------------------
// Control + Odometry
//-------------------------
void controlTask() {
  static unsigned long lastMicros = micros();
  unsigned long nowMicros = micros();

  if (nowMicros - lastMicros >= 10000UL) { // 10 ms
    unsigned long dtMicros = nowMicros - lastMicros;
    lastMicros = nowMicros;
    float dtControl = dtMicros / 1000000.0;

    int currentRight = encoders.getCountsRight();
    int currentLeft  = encoders.getCountsLeft();
    int deltaRight = currentRight - lastRightCount;
    int deltaLeft  = currentLeft - lastLeftCount;
    lastRightCount = currentRight;
    lastLeftCount = currentLeft;

    odom.update(deltaRight, deltaLeft, dtMicros);

    // --- Velocity Control ---
    if (!motionEnabled) {
      // When motion is disabled, reset speeds and integrators.
      desiredSpeedLeft = 0;
      desiredSpeedRight = 0;
      intErrorLeft = 0;
      intErrorRight = 0;
      motors.setSpeeds(0, 0);
    } else {
      // Check for communication timeout.
      if (millis() - lastCommandTime > commandTimeout) {
        desiredSpeedLeft = 0;
        desiredSpeedRight = 0;
        intErrorLeft = 0;
        intErrorRight = 0;
        Serial.println("Command timeout. Stopping motors.");
      }
      // Compute PI controller for the left wheel:
      float errorLeft = (float)desiredSpeedLeft - odom.v_left;
      intErrorLeft += errorLeft * dtControl;
      float outputLeft = Kp * errorLeft + Ki * intErrorLeft;
      // Compute PI controller for the right wheel:
      float errorRight = (float)desiredSpeedRight - odom.v_right;
      intErrorRight += errorRight * dtControl;
      float outputRight = Kp * errorRight + Ki * intErrorRight;
      // Saturate outputs to the range [-400, 400]
      if (outputLeft > 400) outputLeft = 400;
      if (outputLeft < -400) outputLeft = -400;
      if (outputRight > 400) outputRight = 400;
      if (outputRight < -400) outputRight = -400;
      // set motors speed
      motors.setSpeeds((int)outputLeft, (int)outputRight);
    }
  }
  delay(1);
  yield();
}

//-------------------------
// odometry sampling
//-------------------------
void odomSample() {
    odomData.x = odom.posX;
    odomData.y = odom.posY;
    odomData.theta = odom.theta * 57.2958;
    odomData.vL = odom.v_left;
    odomData.vR = odom.v_right;
}

//-------------------------
// IMU sampling
//-------------------------
void imuSample() {
  imu.read();
  imuData.ax = imu.a.x;
  imuData.ay = imu.a.y;
  imuData.az = imu.a.z;
}

//-------------------------
// ToF sampling
//-------------------------
void tofSample() {
  if (myImager.isDataReady()) {
    if (myImager.getRangingData(&measurementData)) {
      for (int i = 0; i < imageResolution; i++) {
        tofData.grid[i] = measurementData.distance_mm[i];
      }
      tofData.res = imageResolution;
      tofData.w = imageWidth;
      tofData.valid = true;
    }
  }
}

//-------------------------
// Unified Sender (100ms)
//-------------------------
void sendAllSensorsTask() {
  static unsigned long lastSend = 0;

  if (millis() - lastSend >= 100) {
    lastSend = millis();

    StaticJsonDocument<1024> doc;
    doc["type"] = "sensors";
    doc["ts"] = millis();

    odomSample();
    JsonObject o = doc.createNestedObject("odom");
    o["x"] = odomData.x;
    o["y"] = odomData.y;
    o["theta"] = odomData.theta;
    o["vL"] = odomData.vL;
    o["vR"] = odomData.vR;

    imuSample();
    JsonObject i = doc.createNestedObject("imu");
    i["ax"] = imuData.ax;
    i["ay"] = imuData.ay;
    i["az"] = imuData.az;

    tofSample();
    if (tofData.valid) {
      JsonObject t = doc.createNestedObject("tof");
      t["res"] = tofData.res;
      t["w"] = tofData.w;
      JsonArray g = t.createNestedArray("grid");
      for (int i = 0; i < tofData.res; i++) {
        g.add(tofData.grid[i]);
      }
    }

    char out[UART_TX_BUFFER_SIZE];
    size_t n = serializeJson(doc, out, sizeof(out));
    myUART.write((const uint8_t*)out, n);
    myUART.write((const uint8_t*)"\n", 1);
  }
  yield();
}

// -------------------------
// Buzzer Task
// -------------------------
void buzzerTask() {
  if (toggleB && buzzerEnabled) {
    if (!player.isPlaying()) {
      player.start();
    }
    buzzerEnabled = false; // Play only once per command
  }
  if (!toggleB && player.isPlaying()) {
    player.stop();
  }
  player.update();
  yield();
}

//-------------------------
// Setup
//-------------------------
void setup() {
  Serial.begin(115200);

  myUART.begin(921600, SERIAL_8N1);
  myUART.setTimeout(50); 

  lastRightCount = encoders.getCountsRight();
  lastLeftCount  = encoders.getCountsLeft();
  lastCommandTime = millis();

  Wire.begin();
  Wire.setClock(400000);

  if (!imu.init() || !myImager.begin()) {
    ledYellow(1);
    while (1);
  }

  imu.enableDefault();

  myImager.setResolution(8 * 8);
  imageResolution = myImager.getResolution();
  imageWidth = sqrt(imageResolution);
  myImager.startRanging();

  Scheduler.startLoop(pollUART);
  Scheduler.startLoop(controlTask);
  Scheduler.startLoop(sendAllSensorsTask);
  Scheduler.startLoop(buzzerTask);
}

void loop() {
  yield();
}
