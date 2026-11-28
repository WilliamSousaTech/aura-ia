/*
  logica.h  -  funções puras do modo autônomo (sem Arduino, sem Wi-Fi, sem String).
  Ficam separadas do .ino para poderem ser testadas no PC com g++ (tests/native/teste_logica.cpp).
*/
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// ---------- JSON mínimo ----------
// Procura  "campo" : "valor"  (aceita espaços e quebras de linha) e copia o valor para `saida`.
// Devolve false se não achar, se o valor for vazio ou se não couber em `tam` bytes (com o '\0').
static inline bool json_extrair_texto(const char* json, const char* campo, char* saida, size_t tam) {
  if (saida == NULL || tam == 0) return false;
  saida[0] = '\0';
  if (json == NULL || campo == NULL) return false;

  char chave[48];
  int n = snprintf(chave, sizeof(chave), "\"%s\"", campo);
  if (n <= 0 || (size_t)n >= sizeof(chave)) return false;

  const char* p = strstr(json, chave);
  if (p == NULL) return false;
  p += n;
  while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
  if (*p != ':') return false;
  p++;
  while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
  if (*p != '"') return false;
  p++;

  const char* fim = strchr(p, '"');
  if (fim == NULL) return false;
  size_t len = (size_t)(fim - p);
  if (len == 0 || len + 1 > tam) return false;
  memcpy(saida, p, len);
  saida[len] = '\0';
  return true;
}

// ---------- Leituras ----------
// O módulo LDR usado aqui dá número MENOR com MAIS luz. Invertendo, mais luz = número maior,
// em todo o pipeline (OLED, Firebase, treino).
static inline int ldr_mais_luz_maior(int bruto) {
  if (bruto < 0) bruto = 0;
  if (bruto > 4095) bruto = 4095;
  return 4095 - bruto;
}

// Descarta NaN (falha do DHT11) e valores fora de uma faixa fisicamente plausível.
static inline bool leitura_valida(float temp_c, float umid_pct) {
  if (isnan(temp_c) || isnan(umid_pct)) return false;
  if (temp_c < -20.0f || temp_c > 70.0f) return false;
  if (umid_pct < 0.0f || umid_pct > 100.0f) return false;
  return true;
}

// O ESP32 não tem relógio: antes do NTP sincronizar, time() devolve um valor perto de 0 (1970).
static inline bool timestamp_valido(uint32_t ts) { return ts >= 1700000000UL; }   // nov/2023 em diante

// ---------- Texto enviado ao Firebase ----------
// Caminho: /leituras/<ts>.json  (a chave é o timestamp UTC em segundos: 10 dígitos, ordena como texto).
static inline int montar_payload(char* buf, size_t tam, uint32_t ts, float temp_c, float umid_pct, int ldr) {
  return snprintf(buf, tam, "{\"ts\":%lu,\"temp_c\":%.1f,\"umid_pct\":%.1f,\"ldr\":%d}", (unsigned long)ts,
                  (double)temp_c, (double)umid_pct, ldr);
}

static inline int montar_url(char* buf, size_t tam, const char* host, uint32_t ts, const char* token) {
  return snprintf(buf, tam, "https://%s/leituras/%lu.json?auth=%s", host, (unsigned long)ts, token);
}

// ---------- Fila de reenvio (quando o Wi-Fi cai) ----------
#define FILA_MAX 60   // 60 leituras = 1 hora offline com 1 leitura por minuto

struct Leitura {
  uint32_t ts;
  float temp_c;
  float umid_pct;
  int ldr;
};

struct Fila {
  Leitura itens[FILA_MAX];
  int n;
};

static inline void fila_init(Fila* f) { f->n = 0; }

// Insere no fim. Se estiver cheia, descarta a mais antiga e devolve true.
static inline bool fila_push(Fila* f, Leitura l) {
  bool descartou = false;
  if (f->n >= FILA_MAX) {
    memmove(&f->itens[0], &f->itens[1], sizeof(Leitura) * (FILA_MAX - 1));
    f->n = FILA_MAX - 1;
    descartou = true;
  }
  f->itens[f->n++] = l;
  return descartou;
}

static inline bool fila_frente(const Fila* f, Leitura* saida) {
  if (f->n <= 0) return false;
  *saida = f->itens[0];
  return true;
}

static inline void fila_pop(Fila* f) {
  if (f->n <= 0) return;
  memmove(&f->itens[0], &f->itens[1], sizeof(Leitura) * (size_t)(f->n - 1));
  f->n--;
}
