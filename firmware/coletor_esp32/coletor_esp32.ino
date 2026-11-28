/*
  coletor_esp32.ino  -  Etapa 1: coleta de dataset físico
  Placa: ESP32 Dev Module (pacote "esp32" da Espressif) | Monitor/PC: 115200 baud

  Lê DHT11, fotoresistor (LDR), potenciômetro e sensor IR. Mostra tudo no OLED e nos LEDs.
  A cada 2 s manda uma linha "D,..." ao PC; ao apertar o botão manda "B,..." (pede para salvar).
  O PC responde "ACK,<id>" (salvo) ou "NAK,..." (não salvo), e o OLED mostra o resultado.

  Linha enviada: <tipo>,<ms>,<temp_c>,<umid_pct>,<ldr_raw>,<pot_raw>,<nivel>,<ir>

  Ligações (tudo alimentado pelo 3V3, NUNCA pelo VIN/5V: saída analógica acima de 3,3 V danifica o ESP32):
    OLED SSD1306 I2C : SDA -> GPIO21 | SCL -> GPIO22 | VCC -> 3V3 | GND
    DHT11            : DATA -> GPIO4  | VCC -> 3V3 | GND
    LDR (módulo)     : AO -> GPIO34   | VCC -> 3V3 | GND
    Potenciômetro    : pontas -> 3V3 e GND | meio -> GPIO35
    Sensor IR        : OUT -> GPIO27  | VCC -> 3V3 | GND
    Botão            : um pé -> GPIO14 | outro pé -> GND (usa o pull-up interno)
    LEDs (com resistor de 220 ohm em série, catodo no GND): verde GPIO25 | amarelo GPIO26 | vermelho GPIO33

  Bibliotecas (Gerenciador de Bibliotecas): "DHT sensor library" e "Adafruit Unified Sensor" (Adafruit),
  "Adafruit GFX Library" e "Adafruit SSD1306".
*/
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DHT.h>

// ---------- Pinos (os analógicos ficam no ADC1: funcionam mesmo com Wi-Fi ligado, na Etapa 3) ----------
const uint8_t PIN_DHT = 4;
const uint8_t PIN_LDR = 34;           // só entrada
const uint8_t PIN_POT = 35;           // só entrada
const uint8_t PIN_IR = 27;
const uint8_t PIN_BTN = 14;
const uint8_t PIN_LED_VERDE = 25;
const uint8_t PIN_LED_AMARELO = 26;
const uint8_t PIN_LED_VERMELHO = 33;

// ---------- Configuração ----------
const bool IR_ATIVO_BAIXO = true;     // módulos comuns: saída LOW quando há obstáculo. Se o seu for ao contrário, mude para false
const uint8_t OLED_ENDERECO = 0x3C;   // alguns módulos usam 0x3D
const uint16_t OLED_LARGURA = 128;
const uint16_t OLED_ALTURA = 64;
const uint32_t INTERVALO_DHT_MS = 2000;   // o DHT11 não passa de 1 leitura por segundo
const uint32_t INTERVALO_OLED_MS = 250;
const uint32_t DEBOUNCE_MS = 250;
const uint32_t MENSAGEM_MS = 2500;

DHT dht(PIN_DHT, DHT11);
Adafruit_SSD1306 oled(OLED_LARGURA, OLED_ALTURA, &Wire, -1);
bool oledOk = false;

float tempC = NAN;
float umidPct = NAN;
int ldrRaw = 0;
int potRaw = 0;
int nivel = 1;
int ir = 0;

String bufferSerial;
String mensagem;
uint32_t mensagemAte = 0;
bool botaoAnterior = false;
uint32_t ultimoBotao = 0;
uint32_t ultimoDHT = 0;
uint32_t ultimoOLED = 0;

// Média de várias leituras: o ADC do ESP32 é ruidoso.
int lerMedia(uint8_t pino, uint8_t amostras = 16) {
  uint32_t soma = 0;
  for (uint8_t i = 0; i < amostras; i++) soma += analogRead(pino);
  return (int)(soma / amostras);
}

// 0..4095 -> nível 1..5
int nivelDoPotenciometro(int bruto) {
  int n = 1 + (bruto * 5) / 4096;
  return constrain(n, 1, 5);
}

void lerSensoresRapidos() {
  ldrRaw = lerMedia(PIN_LDR);
  potRaw = lerMedia(PIN_POT);
  nivel = nivelDoPotenciometro(potRaw);
  bool nivelLogico = digitalRead(PIN_IR) == HIGH;
  ir = (IR_ATIVO_BAIXO ? !nivelLogico : nivelLogico) ? 1 : 0;
}

void lerDHT() {
  tempC = dht.readTemperature();   // NAN se falhar: o PC rejeita a amostra
  umidPct = dht.readHumidity();
}

void atualizarLeds() {
  digitalWrite(PIN_LED_VERDE, nivel <= 2 ? HIGH : LOW);
  digitalWrite(PIN_LED_AMARELO, nivel == 3 ? HIGH : LOW);
  digitalWrite(PIN_LED_VERMELHO, nivel >= 4 ? HIGH : LOW);
}

void enviar(char tipo) {
  Serial.printf("%c,%lu,%.1f,%.1f,%d,%d,%d,%d\n", tipo, (unsigned long)millis(), tempC, umidPct,
                ldrRaw, potRaw, nivel, ir);
}

void mostrar(const String& texto) {
  mensagem = texto;
  mensagemAte = millis() + MENSAGEM_MS;
}

void desenharOLED() {
  if (!oledOk) return;
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setTextColor(SSD1306_WHITE);
  oled.setCursor(0, 0);
  if (isnan(tempC) || isnan(umidPct)) {
    oled.println("DHT11: sem leitura");
  } else {
    oled.print("T:");
    oled.print(tempC, 1);
    oled.print("C  U:");
    oled.print(umidPct, 0);
    oled.println("%");
  }
  oled.print("Luz:");
  oled.print(ldrRaw);
  oled.print(" Pot:");
  oled.println(potRaw);
  oled.print("Nivel:");
  oled.print(nivel);
  oled.print("  IR:");
  oled.println(ir ? "OBST" : "livre");
  oled.println("Botao = salvar");
  if ((int32_t)(mensagemAte - millis()) > 0) {
    oled.setCursor(0, 48);
    oled.println(mensagem);
  }
  oled.display();
}

void tratarLinhaDoPC(const String& linha) {
  if (linha.startsWith("ACK,")) {
    mostrar("Salvo #" + linha.substring(4));
  } else if (linha.startsWith("NAK")) {
    mostrar("Nao salvo");
  }
}

void lerSerial() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      bufferSerial.trim();
      tratarLinhaDoPC(bufferSerial);
      bufferSerial = "";
    } else if (c != '\r' && bufferSerial.length() < 64) {
      bufferSerial += c;
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_BTN, INPUT_PULLUP);
  pinMode(PIN_IR, INPUT_PULLUP);   // sem o sensor ligado, o pino fica em HIGH = "livre" (evita leitura aleatória)
  pinMode(PIN_LED_VERDE, OUTPUT);
  pinMode(PIN_LED_AMARELO, OUTPUT);
  pinMode(PIN_LED_VERMELHO, OUTPUT);
  analogReadResolution(12);   // 0..4095 (já é o padrão do ESP32; explícito para clareza)
  dht.begin();
  Wire.begin();               // SDA = GPIO21, SCL = GPIO22
  oledOk = oled.begin(SSD1306_SWITCHCAPVCC, OLED_ENDERECO);
  if (!oledOk) {
    Serial.println("# ERRO: OLED nao encontrado (confira SDA/SCL e o endereco 0x3C). Seguindo sem display.");
  } else {
    oled.clearDisplay();
    oled.display();
  }
  Serial.println("# coletor_esp32 v1 pronto");
  lerSensoresRapidos();
}

void loop() {
  uint32_t agora = millis();
  lerSerial();
  lerSensoresRapidos();

  if (agora - ultimoDHT >= INTERVALO_DHT_MS) {
    ultimoDHT = agora;
    lerDHT();
    enviar('D');
  }

  bool pressionado = digitalRead(PIN_BTN) == LOW;
  if (pressionado && !botaoAnterior && agora - ultimoBotao >= DEBOUNCE_MS) {
    ultimoBotao = agora;
    enviar('B');
    mostrar("Enviado ao PC...");
  }
  botaoAnterior = pressionado;

  atualizarLeds();
  if (agora - ultimoOLED >= INTERVALO_OLED_MS) {
    ultimoOLED = agora;
    desenharOLED();
  }
  delay(5);
}
