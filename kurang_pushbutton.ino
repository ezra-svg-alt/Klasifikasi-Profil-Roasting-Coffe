#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// =========================================================================
// RINGKASAN WIRING (SISI KANAN ESP32 DEVKIT V1)
// -------------------------------------------------------------------------
// OLED 0.96" I2C : VCC -> 3V3 | GND -> GND | SDA -> D21 | SCL -> D22
// Push Button 1  : D23 (GPIO 23) & GND  --> Tampilkan Data DARK ROAST
// Push Button 2  : D19 (GPIO 19) & GND  --> Tampilkan Data MEDIUM ROAST
// Push Button 3  : D18 (GPIO 18) & GND  --> Tampilkan Data LIGHT ROAST
// Push Button 4  : D4  (GPIO 4)  & GND  --> Tampilkan RINGKASAN TOTAL
// =========================================================================

// --- KONFIGURASI OLED ---
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1
#define SCREEN_ADDRESS 0x3C  // Ubah ke 0x3D jika layar OLED tidak menyala

Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

// --- KONFIGURASI PIN TOMBOL ---
const int BTN_DARK    = 23;  // D23 -> Profil Dark Roast
const int BTN_MED     = 19;  // D19 -> Profil Medium Roast
const int BTN_LIGHT   = 18;  // D18 -> Profil Light Roast
const int BTN_SUMMARY = 4;   // D4  -> Ringkasan Semua Profil

// --- VARIABEL DATA HASIL DETEKSI ---
int countDark  = 0;
int countMed   = 0;
int countLight = 0;
int countTotal = 0;

// --- STATUS TAMPILAN & KOMUNIKASI ---
// 0 = Ringkasan Total (Default), 1 = Dark, 2 = Medium, 3 = Light
int activeView = 0;
bool dataReceived = false;
unsigned long lastDataTime = 0;

// Debounce untuk 4 tombol
unsigned long lastDebounceTime[4] = {0, 0, 0, 0};
bool lastBtnState[4] = {HIGH, HIGH, HIGH, HIGH};
const unsigned long debounceDelay = 180;

void setup() {
  Serial.begin(115200);

  // Aktifkan internal pull-up untuk keempat tombol
  pinMode(BTN_DARK, INPUT_PULLUP);
  pinMode(BTN_MED, INPUT_PULLUP);
  pinMode(BTN_LIGHT, INPUT_PULLUP);
  pinMode(BTN_SUMMARY, INPUT_PULLUP);

  // Inisialisasi I2C dan layar OLED
  Wire.begin(21, 22);
  if (!display.begin(SSD1306_SWITCHCAPVCC, SCREEN_ADDRESS)) {
    Serial.println("ERROR: OLED SSD1306 tidak terdeteksi!");
    for (;;);
  }

  // Tampilan Pembuka (Splash Screen)
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(16, 12);
  display.println("COFFEE ROAST QC");
  display.drawLine(10, 24, 118, 24, SSD1306_WHITE);
  display.setCursor(14, 34);
  display.println("YOLOv8 + ESP32");
  display.setCursor(14, 48);
  display.println("Menunggu Laptop...");
  display.display();
  delay(1500);

  updateOLED();
}

void loop() {
  handleButtons();
  readSerialData();

  // Perbarui indikator status koneksi ([LIVE] / [WAIT]) setiap 250 ms
  static unsigned long lastRefresh = 0;
  if (millis() - lastRefresh > 250) {
    lastRefresh = millis();
    updateOLED();
  }
}

// --- MEMBACA DATA SERIAL DARI PYTHON ---
// Format paket data: "DATA,<dark>,<medium>,<light>,<total>\n"
// Contoh: "DATA,12,6,7,25\n"
void readSerialData() {
  if (Serial.available() > 0) {
    String incoming = Serial.readStringUntil('\n');
    incoming.trim();

    if (incoming.startsWith("DATA,")) {
      dataReceived = true;
      lastDataTime = millis();

      int idx1 = incoming.indexOf(',');
      int idx2 = incoming.indexOf(',', idx1 + 1);
      int idx3 = incoming.indexOf(',', idx2 + 1);
      int idx4 = incoming.indexOf(',', idx3 + 1);

      if (idx1 > 0 && idx2 > idx1 && idx3 > idx2 && idx4 > idx3) {
        countDark  = incoming.substring(idx1 + 1, idx2).toInt();
        countMed   = incoming.substring(idx2 + 1, idx3).toInt();
        countLight = incoming.substring(idx3 + 1, idx4).toInt();
        countTotal = incoming.substring(idx4 + 1).toInt();
      }
      updateOLED();
    }
  }
}

// --- MEMBACA PENDAFTARAN 4 PUSH BUTTON ---
void handleButtons() {
  int pins[4] = {BTN_DARK, BTN_MED, BTN_LIGHT, BTN_SUMMARY};

  for (int i = 0; i < 4; i++) {
    bool reading = digitalRead(pins[i]);

    if (reading == LOW && lastBtnState[i] == HIGH && (millis() - lastDebounceTime[i] > debounceDelay)) {
      lastDebounceTime[i] = millis();

      if (i == 0) {
        activeView = 1;
        Serial.println("VIEW:DARK");
      } else if (i == 1) {
        activeView = 2;
        Serial.println("VIEW:MEDIUM");
      } else if (i == 2) {
        activeView = 3;
        Serial.println("VIEW:LIGHT");
      } else if (i == 3) {
        activeView = 0;
        Serial.println("VIEW:SUMMARY");
      }

      updateOLED();
    }
    lastBtnState[i] = reading;
  }
}

// --- MENGGAMBAR LAYAR KHUSUS PER PROFIL (TOMBOL 1, 2, 3) ---
void drawProfileScreen(const char* title, int count, float pct) {
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.print(title);

  display.setCursor(92, 0);
  if (dataReceived && (millis() - lastDataTime < 2000)) {
    display.print("[LIVE]");
  } else {
    display.print("[WAIT]");
  }
  display.drawLine(0, 10, 127, 10, SSD1306_WHITE);

  // Jumlah Biji (Font Besar di Kiri)
  display.setTextSize(3);
  display.setCursor(4, 19);
  display.print(count);

  display.setTextSize(1);
  display.setCursor(4, 44);
  display.print("biji");

  // Garis Pemisah Vertikal
  display.drawLine(68, 14, 68, 48, SSD1306_WHITE);

  // Persentase (Font Sedang di Kanan)
  display.setTextSize(2);
  display.setCursor(74, 22);
  display.print(pct, 0);
  display.print("%");

  // Footer Total Sampel
  display.drawLine(0, 51, 127, 51, SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 55);
  display.print("Total Sampel: ");
  display.print(countTotal);
  display.print(" biji");
}

// --- MEMPERBARUI TAMPILAN OLED ---
void updateOLED() {
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  float pctDark  = (countTotal > 0) ? (countDark  * 100.0 / countTotal) : 0;
  float pctMed   = (countTotal > 0) ? (countMed   * 100.0 / countTotal) : 0;
  float pctLight = (countTotal > 0) ? (countLight * 100.0 / countTotal) : 0;

  if (activeView == 1) {
    drawProfileScreen("DARK ROAST", countDark, pctDark);
  } 
  else if (activeView == 2) {
    drawProfileScreen("MEDIUM ROAST", countMed, pctMed);
  } 
  else if (activeView == 3) {
    drawProfileScreen("LIGHT ROAST", countLight, pctLight);
  } 
  else {
    // TAMPILAN 0 (TOMBOL 4 / DEFAULT): RINGKASAN KESELURUHAN
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.print("RINGKASAN QC");
    display.setCursor(92, 0);
    display.print((dataReceived && (millis() - lastDataTime < 2000)) ? "[LIVE]" : "[WAIT]");
    display.drawLine(0, 10, 127, 10, SSD1306_WHITE);

    display.setCursor(0, 14);
    display.print("Dark  : "); display.print(countDark); display.print(" ("); display.print(pctDark, 0); display.println("%)");

    display.setCursor(0, 26);
    display.print("Medium: "); display.print(countMed); display.print(" ("); display.print(pctMed, 0); display.println("%)");

    display.setCursor(0, 38);
    display.print("Light : "); display.print(countLight); display.print(" ("); display.print(pctLight, 0); display.println("%)");

    display.drawLine(0, 49, 127, 49, SSD1306_WHITE);
    display.setCursor(0, 54);
    display.print("Tot:"); display.print(countTotal);
    display.print(" | ");
    if (countTotal == 0) {
      display.print("-");
    } else if (countDark >= countMed && countDark >= countLight) {
      display.print("DOM:DARK");
    } else if (countMed >= countDark && countMed >= countLight) {
      display.print("DOM:MED");
    } else {
      display.print("DOM:LIGHT");
    }
  }

  display.display();
}