# 🌊 FloodGuard AI - Pre-Disaster TinyML Flood Detection

![Project Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Hardware](https://img.shields.io/badge/Hardware-ESP32-blue)
![Machine Learning](https://img.shields.io/badge/ML-Logistic_Regression-orange)

**FloodGuard AI** is an intelligent, localized pre-disaster flood detection system. By leveraging Edge AI (TinyML) running directly on an ESP32 microcontroller, it monitors physical environments in real-time, infers flood risks, and provides rapid local and remote alerts. 

By analyzing data from 5 dedicated hardware sensors, it maps environmental conditions to a pre-trained Logistic Regression machine learning model that predicts flood probability natively on the device, without requiring an active internet connection for inference.

---

## ✨ Key Features
- **🧠 Edge AI Inference:** Runs a lightweight Logistic Regression model natively on the ESP32 (no cloud latency or internet dependency).
- **📡 Multi-Sensor Fusion:** Aggregates data from 5 different sensors to calculate comprehensive risk probabilities.
- **📱 GSM Alerts:** Automatically dispatches SMS alerts to a designated emergency number via SIM800L when flood risk is high.
- **📟 Local Feedback:** Provides clear, immediate feedback via an OLED Display, Buzzer, and Status LEDs.
- **🛠️ Self-Diagnostic Test:** Runs a hardware diagnostic on boot to ensure sensors and outputs are functioning properly.

---

## 🛠️ Hardware Requirements

- **ESP32** (38-pin version recommended)
- **HC-SR04** Ultrasonic Distance Sensor (for Water Level Monitoring)
- **DHT11** Temperature and Humidity Sensor
- **BMP280** Barometric Pressure Sensor (I2C)
- **Capacitive Soil Moisture Sensor**
- **LM393 Rain Sensor Module**
- **SSD1306 OLED Display (128x64)** (I2C)
- **SIM800L GSM Module**
- Buzzer & LEDs (Red, Yellow, Green)

---

## 🔌 Wiring Guide

| Component | ESP32 Pin | Notes |
| :--- | :--- | :--- |
| **DHT11** | `GPIO4` | Data |
| **HC-SR04** | `GPIO5` (TRIG), `GPIO18` (ECHO) | Ultrasonic Water Level |
| **Soil Moisture** | `GPIO32` (ADC1) | Analog Out |
| **Rain Sensor** | `GPIO35` (AOUT), `GPIO26` (DOUT)| Analog intensity & Digital presence |
| **BMP280** | `GPIO21` (SDA), `GPIO22` (SCL) | I2C Communication |
| **OLED SSD1306** | `GPIO21` (SDA), `GPIO22` (SCL) | Shared I2C Bus |
| **Buzzer** | `GPIO25` | Positive terminal |
| **LEDs** | `GPIO27` (Green), `GPIO12` (Red) | Status indicators |
| **SIM800L** | `GPIO16` (RX2), `GPIO17` (TX2) | Serial2 Hardware UART |

---

## ⚙️ Software & Setup

### 1. Arduino IDE Setup
1. Install the **ESP32 Board Package** in the Arduino IDE.
2. Install the following libraries via the Arduino Library Manager:
   - `Adafruit SSD1306` and `Adafruit GFX Library`
   - `DHT sensor library` and `Adafruit Unified Sensor`
   - `Adafruit BMP280 Library`

### 2. Machine Learning Pipeline (PC)
The machine learning model is trained on a PC and then converted into C++ code for the ESP32 using `micromlgen`.

1. Install Python dependencies:
   ```bash
   pip install scikit-learn pandas micromlgen openpyxl
   ```
2. Run the training script:
   ```bash
   python train_flood_model.py
   ```
   This script reads `flood_New_model.csv`, trains a Logistic Regression model, and automatically generates the `flood_model.h` C++ header file.

### 3. Deploying to ESP32
1. Open `FloodGuard_AI.ino` in the Arduino IDE.
2. Ensure `flood_model.h` is located in the same directory.
3. Update the `ALERT_NUMBER` in the Arduino code to your desired emergency contact number.
4. Compile and upload to the ESP32.

---

## 🧠 How the AI Works

The core of the system is the mapping between physical sensors and the dataset features used to train the model:

1. **MonsoonIntensity** ➡️ LM393 Rain Sensor
2. **ClimateChange** ➡️ BMP280 Atmospheric Pressure (Proxy)
3. **DamsQuality** ➡️ DHT11 Humidity (Proxy)
4. **DrainageSystems** ➡️ Capacitive Soil Moisture
5. **Watersheds** ➡️ HC-SR04 Water Level

These values are normalized and fed into the `Eloquent::ML::Port::LogisticRegression` classifier, outputting a risk assessment of **SAFE** (0) or **FLOOD RISK** (1).

---

## 📝 License
This project is open-source and available under the MIT License.
