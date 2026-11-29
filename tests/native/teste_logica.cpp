// Teste no PC das funções puras do firmware (firmware/coletor_wifi/logica.h).
// Compilar:  g++ -std=c++11 -Wall -Wextra -Ifirmware/coletor_wifi tests/native/teste_logica.cpp -o teste_logica
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "logica.h"

static int falhas = 0;
#define CHECK(cond)                                                      \
  do {                                                                   \
    if (!(cond)) {                                                       \
      printf("FALHOU linha %d: %s\n", __LINE__, #cond);                  \
      falhas++;                                                          \
    }                                                                    \
  } while (0)

static void teste_json() {
  // Resposta no formato da documentação do Firebase Auth (indentada, com espaço depois do ':').
  const char* bonito =
      "{\n  \"kind\": \"identitytoolkit#VerifyPasswordResponse\",\n  \"localId\": \"abc\",\n"
      "  \"idToken\": \"aaa.bbb-ccc_ddd\",\n  \"registered\": true,\n  \"refreshToken\": \"rrr\",\n"
      "  \"expiresIn\": \"3600\"\n}";
  char out[64];
  CHECK(json_extrair_texto(bonito, "idToken", out, sizeof(out)) && strcmp(out, "aaa.bbb-ccc_ddd") == 0);
  CHECK(json_extrair_texto(bonito, "expiresIn", out, sizeof(out)) && atoi(out) == 3600);

  // Compacto, sem espaços.
  CHECK(json_extrair_texto("{\"idToken\":\"xyz\"}", "idToken", out, sizeof(out)) && strcmp(out, "xyz") == 0);

  // Erro do Google: pega a primeira "message".
  const char* erro = "{\"error\":{\"code\":400,\"message\":\"INVALID_LOGIN_CREDENTIALS\",\"errors\":[]}}";
  CHECK(json_extrair_texto(erro, "message", out, sizeof(out)) && strcmp(out, "INVALID_LOGIN_CREDENTIALS") == 0);

  // Casos de falha: não pode estourar o buffer nem deixar lixo.
  CHECK(!json_extrair_texto(bonito, "naoExiste", out, sizeof(out)) && out[0] == '\0');
  char pequeno[4];
  CHECK(!json_extrair_texto(bonito, "idToken", pequeno, sizeof(pequeno)) && pequeno[0] == '\0');
  CHECK(!json_extrair_texto("{\"idToken\": \"\"}", "idToken", out, sizeof(out)));          // valor vazio
  CHECK(!json_extrair_texto("{\"idToken\": 123}", "idToken", out, sizeof(out)));           // não é texto
  CHECK(!json_extrair_texto("{\"idToken\": \"sem fim", "idToken", out, sizeof(out)));      // aspas abertas
  CHECK(!json_extrair_texto(NULL, "idToken", out, sizeof(out)));
  CHECK(!json_extrair_texto("{}", NULL, out, sizeof(out)));
  CHECK(!json_extrair_texto("{}", "idToken", NULL, 10));
  CHECK(!json_extrair_texto("{}", "idToken", out, 0));

  // Token com tamanho real (cerca de 1100 caracteres) cabendo no buffer do firmware (2048).
  char grande[1300], json[1400], saida[2048];
  memset(grande, 'a', 1100);
  grande[1100] = '\0';
  snprintf(json, sizeof(json), "{\"idToken\": \"%s\"}", grande);
  CHECK(json_extrair_texto(json, "idToken", saida, sizeof(saida)) && strlen(saida) == 1100);
}

static void teste_leituras() {
  CHECK(ldr_mais_luz_maior(0) == 4095);
  CHECK(ldr_mais_luz_maior(4095) == 0);
  CHECK(ldr_mais_luz_maior(14) == 4081);   // flash do celular no teste real
  CHECK(ldr_mais_luz_maior(-5) == 4095);
  CHECK(ldr_mais_luz_maior(9000) == 0);

  CHECK(leitura_valida(36.4f, 31.0f));
  CHECK(!leitura_valida(NAN, 31.0f));
  CHECK(!leitura_valida(36.4f, NAN));
  CHECK(!leitura_valida(100.0f, 50.0f));
  CHECK(!leitura_valida(30.0f, -1.0f));
  CHECK(!leitura_valida(30.0f, 101.0f));

  CHECK(!timestamp_valido(0));
  CHECK(!timestamp_valido(2028));          // millis() no lugar do relógio
  CHECK(timestamp_valido(1795000000UL));   // nov/2026
}

static void teste_textos() {
  char buf[200];
  int n = montar_payload(buf, sizeof(buf), 1795000000UL, 36.44f, 31.0f, 4081);
  CHECK(n > 0);
  CHECK(strcmp(buf, "{\"ts\":1795000000,\"temp_c\":36.4,\"umid_pct\":31.0,\"ldr\":4081}") == 0);

  char url[300];
  n = montar_url(url, sizeof(url), "meu-banco.firebaseio.com", 1795000000UL, "tok.en-1");
  CHECK(n > 0);
  CHECK(strcmp(url, "https://meu-banco.firebaseio.com/leituras/1795000000.json?auth=tok.en-1") == 0);

  // Buffer pequeno: snprintf trunca e devolve o tamanho necessário (o firmware compara com o buffer).
  char curto[10];
  n = montar_payload(curto, sizeof(curto), 1795000000UL, 36.4f, 31.0f, 1);
  CHECK(n >= (int)sizeof(curto));
}

static void teste_fila() {
  Fila f;
  fila_init(&f);
  Leitura l;
  CHECK(!fila_frente(&f, &l));
  fila_pop(&f);   // pop em fila vazia não pode quebrar
  CHECK(f.n == 0);

  for (uint32_t i = 1; i <= 3; i++) {
    Leitura x = {(uint32_t)(1795000000UL + i), 30.0f, 50.0f, (int)i};
    CHECK(!fila_push(&f, x));
  }
  CHECK(f.n == 3);
  CHECK(fila_frente(&f, &l) && l.ts == 1795000001UL);
  fila_pop(&f);
  CHECK(fila_frente(&f, &l) && l.ts == 1795000002UL && f.n == 2);

  // Estouro: com FILA_MAX itens, o próximo push descarta o mais antigo.
  fila_init(&f);
  for (int i = 1; i <= FILA_MAX; i++) {
    Leitura x = {(uint32_t)(1795000000UL + (uint32_t)i), 30.0f, 50.0f, i};
    CHECK(!fila_push(&f, x));
  }
  CHECK(f.n == FILA_MAX);
  Leitura extra = {1795009999UL, 30.0f, 50.0f, 999};
  CHECK(fila_push(&f, extra));   // descartou
  CHECK(f.n == FILA_MAX);
  CHECK(fila_frente(&f, &l) && l.ts == 1795000002UL);   // o ts ...001 foi descartado
  CHECK(f.itens[FILA_MAX - 1].ts == 1795009999UL);      // o novo ficou no fim

  // Esvazia na ordem.
  uint32_t anterior = 0;
  int contados = 0;
  while (fila_frente(&f, &l)) {
    CHECK(l.ts > anterior);
    anterior = l.ts;
    fila_pop(&f);
    contados++;
  }
  CHECK(contados == FILA_MAX && f.n == 0);
}

int main() {
  teste_json();
  teste_leituras();
  teste_textos();
  teste_fila();
  if (falhas == 0) {
    printf("TUDO OK\n");
    return 0;
  }
  printf("%d falha(s)\n", falhas);
  return 1;
}
