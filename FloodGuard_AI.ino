/*
 * ============================================================
 *  FloodGuard AI — Pre-Disaster Flood Detection System
 *  Hardware : ESP32 (38-pin)
 *  Sensors  : HC-SR04, DHT11, Rain Sensor, Soil Moisture, BMP280
 *  Outputs  : OLED SSD1306, Buzzer, LEDs, GSM SIM800L
 *  ML Model : 5-Feature Logistic Regression via micromlgen
 * ============================================================
 *
 * WIRING:
 *  HT11          DATA → GPIO4
 *  HC-SR04       TRIG → GPIO5, ECHO → GPIO18
 *  Soil Moisture AOUT → GPIO32 (ADC1)
 *  Rain Sensor   AOUT → GPIO35, DOUT → GPIO26
 *  BMP280 & OLED SDA  → GPIO21, SCL  → GPIO22 (I2C)
 *  Buzzer        +    → GPIO25
 *  LEDs          Green→ GPIO27, Yellow→ GPIO14, Red→ GPIO12
 *  SIM800L       TX   → GPIO16 (ESP RX2), RX → GPIO17 (ESP TX2)
 *
 * LIBRARIES (install via Arduino Library Manager):
 *  - Adafruit SSD1306, Adafruit GFX Library
 *  - DHT sensor library, Adafruit Unified Sensor
 *  - Adafruit BMP280 Library
 * ============================================================
 */

#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BMP280.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DHT.h>
#include "flood_model.h"

// ── Pin Definitions ─────────────────────────────────────────
#define DHT_PIN         4
#define DHT_TYPE        DHT11
#define HC_TRIG_PIN     5
#define HC_ECHO_PIN     18
#define SOIL_PIN        32   // Analog 
#define RAIN_ANA_PIN    35   // Analog rain intensity
#define RAIN_DIG_PIN    26   // Digital rain detect (LOW = raining)
#define BUZZER_PIN      25
#define LED_GREEN       27
#define LED_RED         12

// ── OLED & Sensors ──────────────────────────────────────────
#define SCREEN_W        128
#define SCREEN_H        64
#define OLED_RESET      -1
Adafruit_SSD1306 display(SCREEN_W, SCREEN_H, &Wire, OLED_RESET);
Adafruit_BMP280  bmp; // I2C
DHT dht(DHT_PIN, DHT_TYPE);

// ── GSM SIM800L ─────────────────────────────────────────────
#define GSM_SERIAL      Serial2
#define GSM_BAUD        9600
#define ALERT_NUMBER    "+919801894330"

// ── ML Model ────────────────────────────────────────────────
Eloquent::ML::Port::LogisticRegression clf;

// ── Alert state ─────────────────────────────────────────────
int  lastAlertLevel   = -1;
bool gsmReady         = false;
unsigned long lastRead = 0;
const unsigned long READ_INTERVAL = 3000;

const char* RISK_NAMES[] = {"SAFE", "FLOOD RISK"};
const char* RISK_SHORT[] = {"SAFE", "RISK"};

// ============================================================
void setup() {
  Serial.begin(115200);
  GSM_SERIAL.begin(GSM_BAUD, SERIAL_8N1, 16, 17);

  pinMode(RAIN_DIG_PIN, INPUT);
  pinMode(HC_TRIG_PIN,  OUTPUT);
  pinMode(HC_ECHO_PIN,  INPUT);
  pinMode(BUZZER_PIN,   OUTPUT);
  pinMode(LED_GREEN,    OUTPUT);
  pinMode(LED_RED,      OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);

  dht.begin();
  Wire.begin();

  // OLED init
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println("OLED not found!");
  }

  // BMP init
  if (!bmp.begin(0x76)) {
    Serial.println("Could not find a valid BMP280 sensor, check wiring!");
  }

  runSelfTest();
  gsmReady = initGSM();

  Serial.println("FloodGuard AI ready.");
  showReadyScreen();
  delay(1500);
}

// ============================================================
void loop() {
  if (millis() - lastRead < READ_INTERVAL) return;
  lastRead = millis();

  // ── 1. Read Physical Sensors ──────────────────────────────
  // DHT11
  float hum  = dht.readHumidity();
  float temp = dht.readTemperature();
  if (isnan(hum)) hum = 50.0;
  if (isnan(temp)) temp = 28.0;

  // BMP280
  float press = bmp.readPressure() / 100.0F; // hPa

  // Ultrasonic Water Level (HC-SR04)
  digitalWrite(HC_TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(HC_TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(HC_TRIG_PIN, LOW);
  long duration = pulseIn(HC_ECHO_PIN, HIGH);
  float distanceCm = duration * 0.034 / 2;
  // Convert distance to level (Assuming sensor is 160cm high)
  float waterCm = constrain(160.0 - distanceCm, 0.0, 160.0);

  // Rain intensity (0-4095 inverted)
  int rainRaw = analogRead(RAIN_ANA_PIN);
  float rainMmH = mapFloat(rainRaw, 4095, 0, 0, 170);

  // Soil Moisture (0-4095 inverted)
  int soilRaw = analogRead(SOIL_PIN);
  float soilMoistured = mapFloat(soilRaw, 4095, 0, 0, 100);

  // ── 2. Map to 5 ML Features ──────────────────────────────
  float features[5];
  features[0] = constrain(rainMmH / 10.0f, 0.0f, 17.0f);            // MonsoonIntensity (Rain)
  features[1] = constrain((press - 900) / 10.0f, 0.0f, 17.0f);      // ClimateChange (Pressure proxy)
  features[2] = constrain((100.0f - hum) / 5.0f, 0.0f, 17.0f);      // DamsQuality (Hum proxy)
  features[3] = constrain((100.0f - soilMoistured) / 6.0f, 0.0f, 17.0f); // DrainageSystems (Soil)
  features[4] = constrain(waterCm / 10.0f, 0.0f, 16.0f);            // Watersheds (Water Level)

  showPredictingScreen();

  // ── 3. Run Inference ─────────────────────────────────────
  int riskLevel = clf.predict(features);

  // Hard safety override
  if (waterCm > 50) riskLevel = 1;

  Serial.printf("[FloodGuard] WL=%.1fcm Rain=%.1fmm Soil=%.1f%% P=%.1fhPa → Risk=%s\n",
    waterCm, rainMmH, soilMoistured, press, RISK_NAMES[riskLevel]);

  // ── 4. Outputs ───────────────────────────────────────────
  setLEDs(riskLevel);
  setBuzzer(riskLevel);
  updateOLED(waterCm, rainMmH, soilMoistured, press, riskLevel);

  if (riskLevel > lastAlertLevel && riskLevel == 1 && gsmReady) {
    sendSMSAlert(waterCm, rainMmH, hum, temp, riskLevel);
  }
  lastAlertLevel = riskLevel;
}

// ============================================================
//  LED Control
// ============================================================
void setLEDs(int level) {
  digitalWrite(LED_GREEN,  level == 0 ? HIGH : LOW);
  
  if (level == 1) {
    digitalWrite(LED_RED, (millis() / 300) % 2);
  } else {
    digitalWrite(LED_RED, LOW);
  }
}

// ============================================================
//  Buzzer Control
// ============================================================
void setBuzzer(int level) {
  if (level == 0) {
    digitalWrite(BUZZER_PIN, LOW);
  } else {
    bool on = (millis() % 500) < 150;
    digitalWrite(BUZZER_PIN, on ? HIGH : LOW);
  }
}

// ============================================================
//  OLED Display
// ============================================================
void updateOLED(float wl, float rain, float soil, float press, int level) {
  display.clearDisplay();

  display.fillRect(0, 0, 105, 12, SSD1306_WHITE); 
  display.setTextColor(SSD1306_BLACK);
  display.setTextSize(1);
  display.setCursor(2, 2);
  display.print("FloodGuard AI");

  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 18);
  display.printf("WL  : %.0f cm", wl);
  display.setCursor(0, 28);
  display.printf("Rain: %.0f mm/h", rain);
  display.setCursor(0, 38);
  display.printf("Soil:%.0f%% P:%.0f", soil, press);

  display.drawRect(110, 2, 15, 60, SSD1306_WHITE);
  int barHeight = map((int)constrain(wl, 0, 160), 0, 160, 0, 56);
  display.fillRect(112, 58 - barHeight, 11, barHeight, SSD1306_WHITE);

  if (level == 1) {
    display.fillRect(0, 48, 105, 14, SSD1306_WHITE);
    display.setTextColor(SSD1306_BLACK);
    display.setCursor(2, 51);
    display.print("!! FLOOD RISK !!");
  } else {
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(0, 51);
    display.print("Status: SAFE");
  }

  display.display();
}

// ============================================================
//  GSM / SMS
// ============================================================
bool initGSM() {
  Serial.println("Initializing GSM...");
  GSM_SERIAL.println("AT");
  delay(1000);
  if (GSM_SERIAL.find("OK")) {
    GSM_SERIAL.println("AT+CMGF=1");
    delay(500);
    return true;
  }
  return false;
}

void sendSMSAlert(float wl, float rain, float hum, float temp, int level) {
  GSM_SERIAL.println("AT+CMGF=1");
  delay(300);
  GSM_SERIAL.print("AT+CMGS=\"");
  GSM_SERIAL.print(ALERT_NUMBER);
  GSM_SERIAL.println("\"");
  delay(300);

  GSM_SERIAL.printf(
    "FLOOD ALERT [%s]\n"
    "Water: %.0fcm Rain: %.0fmm\n"
    "Risk identified by 5-Sensor AI\n"
    "Take immediate action!",
    RISK_NAMES[level], wl, rain
  );
  delay(100);
  GSM_SERIAL.write(26);  
  delay(3000);
}

// ============================================================
//  Boot / Ready Screens
// ============================================================
void runSelfTest() {
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);
  display.println("DIAGNOSTIC TEST...");
  display.display();

  display.print("LEDs: "); display.display();
  int leds[] = {LED_GREEN, LED_RED};
  for (int pin : leds) { digitalWrite(pin, HIGH); delay(300); digitalWrite(pin, LOW); }
  display.println("OK"); display.display();

  display.print("BUZZER: "); display.display();
  digitalWrite(BUZZER_PIN, HIGH); delay(200); digitalWrite(BUZZER_PIN, LOW);
  display.println("OK"); display.display();

  display.print("SENSORS: "); display.display();
  float h = dht.readHumidity();
  if (isnan(h)) display.println("DHT ERR");
  else display.println("OK");
  display.display();
  delay(1000);
}

void showReadyScreen() {
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(20, 10); display.print("System Ready");
  display.setCursor(5,  25); display.print("5-Sensor System");
  display.setCursor(5,  35); display.print("LogReg Model");
  display.setCursor(8,  50); display.print(gsmReady ? "GSM: OK" : "GSM: Not found");
  display.display();
}

void showPredictingScreen() {
  for (int i = 0; i < 3; i++) {
    display.clearDisplay();
    display.fillRect(0, 0, 128, 12, SSD1306_WHITE);
    display.setTextColor(SSD1306_BLACK);
    display.setCursor(2, 2); display.print("Analyzing Sensors...");
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(10, 30); display.print("Running AI Model");
    for (int j = 0; j <= i; j++) display.print(".");
    display.drawRect(10, 45, 108, 10, SSD1306_WHITE);
    display.fillRect(12, 47, (i + 1) * 35, 6, SSD1306_WHITE);
    display.display();
    delay(250); 
  }
}

// ============================================================
//  Utility
// ============================================================
float mapFloat(float x, float inMin, float inMax, float outMin, float outMax) {
  return (x - inMin) * (outMax - outMin) / (inMax - inMin) + outMin;
}
