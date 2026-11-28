/*
  coletor_wifi.ino  -  modo autônomo: ESP32 -> Wi-Fi -> Firebase Realtime Database
  Placa: ESP32 Dev Module (pacote "esp32" da Espressif) | Monitor Serial: 115200 baud

  O que faz (sem botão e sem PC):
    1. Conecta no Wi-Fi (2,4 GHz) e pega a hora na internet (NTP, em UTC).
    2. A cada 1 minuto lê DHT11 (temperatura e umidade) e LDR (luz; mais luz = número maior).
    3. Faz login no Firebase (e-mail/senha, API REST) e grava cada leitura em
         /leituras/<timestamp UTC em segundos>   ->  {"ts":..., "temp_c":..., "umid_pct":..., "ldr":...}
    4. Se o Wi-Fi ou o Firebase falharem, guarda até 60 leituras na memória e reenvia depois.
    5. Se ficar 30 minutos sem conseguir enviar nada, reinicia sozinho.

  LEDs (status, não mais o nível do potenciômetro):
    verde = tudo enviado | amarelo = conectando ou com leituras na fila | vermelho = sem Wi-Fi ou 10 min sem enviar

  Ligações (tudo no 3V3, NUNCA no VIN/5V). Potenciômetro, botão e IR não são usados neste modo.
    OLED SSD1306 I2C : SDA -> GPIO21 | SCL -> GPIO22 | VCC -> 3V3 | GND
    DHT11            : DATA -> GPIO4  | VCC -> 3V3 | GND
    LDR (módulo)     : AO -> GPIO34   | VCC -> 3V3 | GND
    LEDs (220 ohm em série, catodo no GND): verde GPIO25 | amarelo GPIO26 | vermelho GPIO33

  Antes de gravar: copie segredos_exemplo.h para segredos.h (mesma pasta) e preencha.
  Bibliotecas: as mesmas do coletor_esp32 (DHT sensor library, Adafruit Unified Sensor, Adafruit GFX Library,
  Adafruit SSD1306). Wi-Fi, HTTPClient e WiFiClientSecure já vêm no pacote da placa.

  Segurança: o HTTPS usa setInsecure() (não confere o certificado do servidor). Para um MVP em rede
  de confiança é aceitável; o login protege a escrita, mas não impede quem controla a rede de espionar.
*/
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DHT.h>
#include <stdlib.h>
#include <time.h>

#include "segredos.h"
#include "logica.h"

// ---------- Pinos ----------
const uint8_t PIN_DHT = 4;
const uint8_t PIN_LDR = 34;   // só entrada, ADC1 (funciona com o Wi-Fi ligado)
const uint8_t PIN_LED_VERDE = 25;
const uint8_t PIN_LED_AMARELO = 26;
const uint8_t PIN_LED_VERMELHO = 33;

// ---------- Configuração ----------
const uint32_t INTERVALO_AMOSTRA_MS = 60UL * 1000UL;        // 1 leitura por minuto
const uint32_t PRIMEIRA_AMOSTRA_MS = 10UL * 1000UL;         // espera o NTP sincronizar
const uint32_t RETENTATIVA_ENVIO_MS = 15UL * 1000UL;        // se o envio falhar, tenta de novo
const uint32_t TENTATIVA_WIFI_MS = 30UL * 1000UL;           // pausa entre reconexões manuais
const uint32_t TIMEOUT_HTTP_MS = 10000;
const uint32_t SEM_ENVIO_VERMELHO_MS = 10UL * 60UL * 1000UL;
const uint32_t REINICIO_SEM_ENVIO_MS = 30UL * 60UL * 1000UL;
const uint32_t INTERVALO_OLED_MS = 500;
const int MAX_ENVIOS_POR_CICLO = 10;
const uint8_t OLED_ENDERECO = 0x3C;   // alguns módulos usam 0x3D

DHT dht(PIN_DHT, DHT11);
Adafruit_SSD1306 oled(128, 64, &Wire, -1);
bool oledOk = false;

// Buffers grandes ficam globais (não na pilha): o token do Firebase tem cerca de 1000 caracteres.
Fila fila;
char g_token[2048];
char g_url[2300];
char g_corpo[400];

bool tokenOk = false;
uint32_t tokenExpiraMs = 0;
uint32_t proximaAmostraMs = 0;
uint32_t proximaTentativaEnvioMs = 0;
uint32_t ultimaTentativaWiFiMs = 0;
uint32_t ultimoEnvioOkMs = 0;
uint32_t ultimoOLED = 0;
uint32_t totalEnviados = 0;
uint32_t totalFalhas = 0;
uint32_t totalDhtFalhas = 0;
float ultTemp = NAN;
float ultUmid = NAN;
int ultLdr = 0;
char statusTxt[24] = "iniciando";

void definirStatus(const char* texto) {
  snprintf(statusTxt, sizeof(statusTxt), "%s", texto);
}

// Média de várias leituras: o ADC do ESP32 é ruidoso.
int lerMedia(uint8_t pino) {
  const uint8_t amostras = 16;
  uint32_t soma = 0;
  for (uint8_t i = 0; i < amostras; i++) soma += analogRead(pino);
  return (int)(soma / amostras);
}

bool wifiConectado() { return WiFi.status() == WL_CONNECTED; }

bool conectarWiFi(uint32_t esperaMs) {
  if (wifiConectado()) return true;
  ultimaTentativaWiFiMs = millis();
  definirStatus("conectando WiFi");
  WiFi.disconnect();
  WiFi.begin(WIFI_SSID, WIFI_SENHA);
  uint32_t inicio = millis();
  while (!wifiConectado() && (uint32_t)(millis() - inicio) < esperaMs) delay(250);
  if (wifiConectado()) {
    Serial.printf("# WiFi ok, IP %s\n", WiFi.localIP().toString().c_str());
    return true;
  }
  Serial.println("# WiFi sem conexao (confira nome, senha e se a rede e 2,4 GHz)");
  return false;
}

// Login por e-mail/senha na API REST do Firebase Auth. Guarda o idToken em g_token.
// O token vale 3600 s; renovamos 5 minutos antes fazendo login de novo.
bool fazerLogin() {
  definirStatus("login Firebase");
  WiFiClientSecure cliente;
  cliente.setInsecure();
  HTTPClient http;
  http.setTimeout(TIMEOUT_HTTP_MS);
  http.useHTTP10(true);
  String url = String("https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key=") + FIREBASE_API_KEY;
  if (!http.begin(cliente, url)) {
    Serial.println("# login: http.begin falhou");
    return false;
  }
  http.addHeader("Content-Type", "application/json");
  snprintf(g_corpo, sizeof(g_corpo), "{\"email\":\"%s\",\"password\":\"%s\",\"returnSecureToken\":true}",
           FIREBASE_EMAIL, FIREBASE_SENHA);
  int codigo = http.POST(String(g_corpo));
  String resposta = http.getString();
  http.end();
  g_corpo[0] = '\0';   // não deixa a senha na memória

  if (codigo != 200) {
    char motivo[64];
    if (!json_extrair_texto(resposta.c_str(), "message", motivo, sizeof(motivo))) snprintf(motivo, sizeof(motivo), "?");
    Serial.printf("# login falhou: HTTP %d (%s)\n", codigo, motivo);
    return false;
  }
  if (!json_extrair_texto(resposta.c_str(), "idToken", g_token, sizeof(g_token))) {
    Serial.println("# login: resposta sem idToken");
    return false;
  }
  int segundos = 3600;
  char expira[16];
  if (json_extrair_texto(resposta.c_str(), "expiresIn", expira, sizeof(expira))) segundos = atoi(expira);
  if (segundos < 600) segundos = 600;
  tokenExpiraMs = millis() + (uint32_t)(segundos - 300) * 1000UL;
  tokenOk = true;
  Serial.printf("# login ok (token vale %d s)\n", segundos);
  return true;
}

bool garantirToken() {
  if (tokenOk && (int32_t)(tokenExpiraMs - millis()) > 0) return true;
  tokenOk = false;
  return fazerLogin();
}

// Grava uma leitura em /leituras/<ts>. Devolve o código HTTP (200 = gravou) ou negativo se nem conectou.
int enviarLeitura(const Leitura& l) {
  if (montar_url(g_url, sizeof(g_url), FIREBASE_HOST, l.ts, g_token) >= (int)sizeof(g_url)) return -100;
  if (montar_payload(g_corpo, sizeof(g_corpo), l.ts, l.temp_c, l.umid_pct, l.ldr) >= (int)sizeof(g_corpo)) return -101;

  WiFiClientSecure cliente;
  cliente.setInsecure();
  HTTPClient http;
  http.setTimeout(TIMEOUT_HTTP_MS);
  http.useHTTP10(true);
  if (!http.begin(cliente, String(g_url))) return -102;
  http.addHeader("Content-Type", "application/json");
  int codigo = http.PUT(String(g_corpo));
  if (codigo != 200) {
    String resposta = http.getString();
    Serial.printf("# envio falhou: HTTP %d %.100s\n", codigo, resposta.c_str());   // a URL não é impressa (tem o token)
  }
  http.end();
  return codigo;
}

void enviarPendentes() {
  if (fila.n == 0) return;
  if (!wifiConectado()) {
    if ((uint32_t)(millis() - ultimaTentativaWiFiMs) >= TENTATIVA_WIFI_MS) conectarWiFi(15000);
    if (!wifiConectado()) {
      definirStatus("sem WiFi");
      return;
    }
  }
  if (!garantirToken()) {
    definirStatus("login falhou");
    return;
  }
  int enviados = 0;
  while (fila.n > 0 && enviados < MAX_ENVIOS_POR_CICLO) {
    Leitura l;
    if (!fila_frente(&fila, &l)) break;
    int codigo = enviarLeitura(l);
    if (codigo == 200) {
      fila_pop(&fila);
      totalEnviados++;
      enviados++;
      ultimoEnvioOkMs = millis();
      definirStatus("enviado");
    } else {
      totalFalhas++;
      definirStatus("falha no envio");
      if (codigo == 401 || codigo == 403) tokenOk = false;   // token recusado: faz login de novo na próxima
      break;
    }
  }
  if (enviados > 0) Serial.printf("# enviadas %d | fila=%d | total=%lu\n", enviados, fila.n, (unsigned long)totalEnviados);
}

void amostrar() {
  uint32_t ts = (uint32_t)time(nullptr);
  if (!timestamp_valido(ts)) {
    definirStatus("sem hora (NTP)");
    Serial.println("# amostra ignorada: relogio ainda nao sincronizou (precisa de internet)");
    return;
  }
  float t = dht.readTemperature();
  float u = dht.readHumidity();
  if (!leitura_valida(t, u)) {   // o DHT11 falha de vez em quando: uma segunda tentativa resolve quase sempre
    delay(2100);
    t = dht.readTemperature();
    u = dht.readHumidity();
  }
  if (!leitura_valida(t, u)) {
    totalDhtFalhas++;
    definirStatus("DHT sem leitura");
    Serial.println("# amostra ignorada: DHT11 sem leitura valida");
    return;
  }
  int ldr = ldr_mais_luz_maior(lerMedia(PIN_LDR));
  ultTemp = t;
  ultUmid = u;
  ultLdr = ldr;
  Leitura l = {ts, t, u, ldr};
  if (fila_push(&fila, l)) Serial.println("# fila cheia: a leitura mais antiga foi descartada");
  Serial.printf("# amostra ts=%lu T=%.1f U=%.1f LDR=%d fila=%d\n", (unsigned long)ts, (double)t, (double)u, ldr, fila.n);
}

void atualizarLeds() {
  bool semEnvioLongo = (uint32_t)(millis() - ultimoEnvioOkMs) > SEM_ENVIO_VERMELHO_MS;
  bool vermelho = !wifiConectado() || semEnvioLongo;
  bool amarelo = !vermelho && (fila.n > 0 || !tokenOk);
  bool verde = !vermelho && !amarelo;
  digitalWrite(PIN_LED_VERMELHO, vermelho ? HIGH : LOW);
  digitalWrite(PIN_LED_AMARELO, amarelo ? HIGH : LOW);
  digitalWrite(PIN_LED_VERDE, verde ? HIGH : LOW);
}

void desenharOLED() {
  if (!oledOk) return;
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setTextColor(SSD1306_WHITE);
  oled.setCursor(0, 0);
  if (isnan(ultTemp) || isnan(ultUmid)) {
    oled.println("T:--  U:--");
  } else {
    oled.print("T:");
    oled.print(ultTemp, 1);
    oled.print("C  U:");
    oled.print(ultUmid, 0);
    oled.println("%");
  }
  oled.print("Luz:");
  oled.print(ultLdr);
  oled.print("  Fila:");
  oled.println(fila.n);
  if (wifiConectado()) {
    oled.print("WiFi ok  ");
    oled.print((int)WiFi.RSSI());
    oled.println("dBm");
  } else {
    oled.println("WiFi: SEM SINAL");
  }
  oled.print("Env:");
  oled.print((int)totalEnviados);
  oled.print(" Falhas:");
  oled.println((int)totalFalhas);
  if (totalEnviados > 0) {
    oled.print("Ultimo ok ha ");
    oled.print((int)((uint32_t)(millis() - ultimoEnvioOkMs) / 1000UL));
    oled.println("s");
  } else {
    oled.println("Ainda sem envio");
  }
  oled.println(statusTxt);
  oled.display();
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_VERDE, OUTPUT);
  pinMode(PIN_LED_AMARELO, OUTPUT);
  pinMode(PIN_LED_VERMELHO, OUTPUT);
  digitalWrite(PIN_LED_AMARELO, HIGH);
  analogReadResolution(12);
  dht.begin();
  Wire.begin();   // SDA = GPIO21, SCL = GPIO22
  oledOk = oled.begin(SSD1306_SWITCHCAPVCC, OLED_ENDERECO);
  if (!oledOk) Serial.println("# aviso: OLED nao encontrado, seguindo sem display");
  fila_init(&fila);
  Serial.println("# coletor_wifi v1.1 iniciando");

  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  configTime(0, 0, "pool.ntp.org", "time.google.com");   // hora em UTC; o fuso (UTC-3) se converte depois, no PC
  conectarWiFi(20000);

  ultimoEnvioOkMs = millis();
  proximaAmostraMs = millis() + PRIMEIRA_AMOSTRA_MS;
  Serial.println("# pronto: 1 leitura por minuto");
}

void loop() {
  uint32_t agora = millis();

  if ((int32_t)(agora - proximaAmostraMs) >= 0) {
    amostrar();
    proximaAmostraMs = millis() + INTERVALO_AMOSTRA_MS;
    proximaTentativaEnvioMs = millis();   // envia já
  }

  if (fila.n > 0 && (int32_t)(agora - proximaTentativaEnvioMs) >= 0) {
    enviarPendentes();
    proximaTentativaEnvioMs = millis() + RETENTATIVA_ENVIO_MS;
  }

  // millis() novo (não 'agora'): o envio acima leva segundos e atualiza ultimoEnvioOkMs para um valor
  // maior que 'agora'; a subtração sem sinal daria ~4 bilhões e reiniciaria a placa a cada envio.
  if ((uint32_t)(millis() - ultimoEnvioOkMs) > REINICIO_SEM_ENVIO_MS) {
    Serial.println("# 30 min sem enviar nada: reiniciando");
    delay(200);
    ESP.restart();
  }

  atualizarLeds();
  if ((uint32_t)(agora - ultimoOLED) >= INTERVALO_OLED_MS) {
    ultimoOLED = agora;
    desenharOLED();
  }
  delay(20);
}
