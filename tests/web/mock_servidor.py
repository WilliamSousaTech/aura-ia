"""Servidor de mentira só para testar web/index.html. NÃO é o servidor do projeto.

Uso: python tests/web/mock_servidor.py 8765
"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
PAGINA_CAMINHO = RAIZ / "web" / "index.html"
ESTADO = {
    "modo": "normal",          # normal | falha | lento | xss | velho | sem_leitura | vazio
    "atividade": "faculdade",
    "origem": "rotina",
    "chamadas": [],
}
BLOCOS = [
    {"inicio": "00:00", "fim": "05:00", "atividade": "dormir"},
    {"inicio": "08:00", "fim": "11:00", "atividade": "trabalho"},
    {"inicio": "11:00", "fim": "13:00", "atividade": "almoco_livre"},
    {"inicio": "13:00", "fim": "14:00", "atividade": "se_arrumar"},
    {"inicio": "14:00", "fim": "18:00", "atividade": "faculdade"},
    {"inicio": "20:00", "fim": "22:00", "atividade": "academia"},
    {"inicio": "22:00", "fim": "24:00", "atividade": "jantar_dormir"},
]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, codigo, obj):
        corpo = json.dumps(obj).encode()
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(corpo)))
        self.end_headers()
        self.wfile.write(corpo)

    def _corpo(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path.split("?")[0] == "/":
            pagina = PAGINA_CAMINHO.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(pagina)))
            self.end_headers()
            self.wfile.write(pagina)
        elif self.path == "/estado":
            m = ESTADO["modo"]
            if m == "falha_estado":
                return self._json(500, {"detalhe": "Firebase fora do ar."})
            leitura = {"ts": 1795500000, "temp_c": 27.4, "umid_pct": 52.0, "ldr": 0, "ha_segundos": 20}
            if m == "velho":
                leitura["ha_segundos"] = 3 * 3600
            if m == "sem_leitura":
                leitura = None
            if m == "lacunas":
                leitura = {"ts": 1, "temp_c": None, "umid_pct": None, "ldr": None, "ha_segundos": None}
            ctx = {"hora_local": "15:30", "atividade": ESTADO["atividade"], "origem": ESTADO["origem"],
                   "proxima": "academia", "minutos_ate_proxima": 270}
            blocos = [] if m == "vazio" else BLOCOS
            self._json(200, {"leitura": leitura, "contexto": ctx, "linha_do_dia": blocos,
                             "atividades": ["trabalho", "faculdade", "academia", "estudo", "projeto", "freela",
                                            "descanso", "dormir", "compromisso"]})
        elif self.path == "/__chamadas":
            self._json(200, ESTADO["chamadas"])
        else:
            self._json(404, {"detalhe": "nada aqui"})

    def do_POST(self):
        corpo = self._corpo()
        if self.path == "/__modo":
            ESTADO["modo"] = corpo["modo"]
            ESTADO["chamadas"] = []
            ESTADO["atividade"], ESTADO["origem"] = "faculdade", "rotina"
            return self._json(200, {"ok": True})
        ESTADO["chamadas"].append({"caminho": self.path, "corpo": corpo})
        m = ESTADO["modo"]
        if self.path == "/perguntar":
            if m == "falha":
                return self._json(503, {"detalhe": "Modelo indisponível."})
            if m == "lento":
                time.sleep(1.5)
            if m == "xss":
                return self._json(200, {"resposta": '<img src=x onerror="window.__xss=1"><b>negrito</b>',
                                        "origem_resposta": "provisorio",
                                        "incerteza": '<script>window.__xss=2</script>erro típico ±2 °C'})
            if m == "sem_texto":
                return self._json(200, {"resposta": "   ", "origem_resposta": "modelo"})
            return self._json(200, {"resposta": "Está quente: 27,4 °C. Beba água.", "origem_resposta": "provisorio",
                                    "incerteza": "Sensor DHT11: erro típico de ±2 °C."})
        if self.path == "/atividade":
            if m == "falha":
                return self._json(500, {"detalhe": "Não consegui gravar."})
            ESTADO["atividade"], ESTADO["origem"] = corpo.get("atividade"), "aviso"
            return self._json(200, {"ok": True})
        self._json(404, {"detalhe": "nada aqui"})


if __name__ == "__main__":
    porta = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    ThreadingHTTPServer(("127.0.0.1", porta), H).serve_forever()
