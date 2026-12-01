"""Testes de servidor/respostas_modelo.py: limiares, reserva por regras e carga preguiçosa do modelo."""
import json
import logging
from pathlib import Path

import numpy as np
import pytest
import yaml

from ia import contexto as c
from ia import texto as tx
from ia.vocab import construir_vocabulario
from servidor import respostas_modelo as rm
from servidor import respostas_regras as rr

RAIZ = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
VOCAB = construir_vocabulario(["estudo", "faculdade", "academia"], ["oi", "estou", "estudando", "agora", "como", "esta", "a", "umidade",
                                                                  "mais", "tarde", "vou", "para", "igreja", "meu",
                                                                  "professor", "de", "e", "o", "quem", "quais",
                                                                  "aulas", "tenho", "na", "semana"],
                              ["a", "umidade", "está", "em", "cerca", "de", "<umid>", "por", "cento", ".", "entendi", ",",
                               "você", "estudando", "bons", "estudos", "!", "<temp>", "anotado", ":", "<evento>",
                               "<fato>", "<info>", "aprendi", "olha"])


class Falso:
    """'Modelo' de mentira: segue um roteiro de tokens (valor pode ser um token ou uma tupla de tokens empatados)."""

    def __init__(self, falas, quebra=False):
        self.falas, self.quebra = falas, quebra

    def notas(self, ids):
        if self.quebra:
            raise RuntimeError("falhou")
        n = np.full(len(VOCAB), -5.0)
        alvo = self.falas.get(len(ids))
        for t in ((alvo,) if isinstance(alvo, str) else (alvo or ())):
            n[VOCAB.id(t)] = 10.0
        return n


def roteiro(fala, intencao, atividade, palavras, eos=True, ficha=()):
    base = 11 + len(tx.tokens_usuario(fala))         # <bos> + 8 de contexto + <usuario> + fala + <intencao>
    f = {base: f"i_{intencao}", base + 2: atividade if isinstance(atividade, tuple) else f"a_{atividade}"}
    pos = base + 4                                   # depois de <ficha>: os tokens da ficha e então <resposta>
    for t in ficha:
        f[pos] = t
        pos += 1
    f[pos] = "<resposta>"
    pos += 1
    for p in palavras:
        f[pos] = p
        pos += 1
    if eos:
        f[pos] = "<eos>"
    return f


def estado(sensor=True, hora="10:07"):
    leitura = {"ha_segundos": 20, "temp_c": 27.44, "umid_pct": 40.2, "ldr": 2000} if sensor else None
    return {"leitura": leitura, "contexto": {"dia_semana": "qua", "hora_local": hora}}


def regra_de_reserva(texto, est, cfg):
    return {"resposta": "RESERVA", "origem_resposta": "provisorio", "incerteza": "", "intencao": "desconhecida"}


def responder_com(falas, **kw):
    return rm.criar_responder(Falso(falas, **kw), VOCAB, fallback=regra_de_reserva)


def test_resposta_do_modelo_troca_marcador_e_mostra_incerteza():
    fala = "como esta a umidade"
    r = responder_com(roteiro(fala, "umidade", "estudo", ["a", "umidade", "está", "em", "cerca", "de", "<umid>", "por", "cento", "."]))(fala, estado(), CFG)
    assert r["resposta"] == "A umidade está em cerca de 40,2 por cento."
    assert r["origem_resposta"] == "modelo" and r["intencao"] == "umidade"
    assert "Protótipo em calibração" in r["incerteza"] and "DHT11" in r["incerteza"] and "±5 %" in r["incerteza"]
    assert "Não tenho certeza" not in r["incerteza"]       # intenção com 100 % de confiança: sem aviso extra
    assert "atividade_relatada" not in r and "Atividade estimada" not in r["incerteza"]


def test_relato_com_confianca_pede_para_registrar_e_mostra_a_atividade():
    fala = "oi estou estudando agora"
    r = responder_com(roteiro(fala, "relato", "estudo", ["entendi", ",", "você", "estudando", "."]))(fala, estado(), CFG)
    assert r["atividade_relatada"] == "estudo" and r["atividade_estimada"] == "estudo"
    assert "Atividade estimada: estudo (confiança 100 %)" in r["incerteza"]


def test_relato_com_intencao_pouco_certa_nao_registra():
    fala = "oi estou estudando agora"
    f = roteiro(fala, "relato", "estudo", ["entendi", "."])
    f[11 + len(tx.tokens_usuario(fala))] = ("i_relato", "i_saudacao")           # 50 % de confiança na intenção: abaixo de 60 %
    r = responder_com(f)(fala, estado(), CFG)
    assert r["origem_resposta"] == "modelo" and r["intencao"] == "relato" and "atividade_relatada" not in r


@pytest.mark.parametrize("atividade, motivo", [("a_livre", "livre nunca é registrada"),
                                                (("a_estudo", "a_faculdade"), "confiança de 50 % é pouca")])
def test_relato_sem_confianca_ou_livre_nao_registra(atividade, motivo):
    fala = "oi estou estudando agora"
    f = roteiro(fala, "relato", "estudo", ["entendi", "."])
    base = 11 + len(tx.tokens_usuario(fala))
    f[base + 2] = atividade
    r = responder_com(f)(fala, estado(), CFG)
    assert r["origem_resposta"] == "modelo" and "atividade_relatada" not in r, motivo


def test_sem_leitura_nao_cita_dht11_e_marcador_nunca_aparece():
    fala = "como esta a umidade"
    r = responder_com(roteiro(fala, "umidade", "estudo", ["a", "umidade", "<umid>", "."]))(fala, estado(sensor=False), CFG)
    assert "<" not in r["resposta"] and "DHT11" not in r["incerteza"]


@pytest.mark.parametrize("texto", ["", "   ", "???", None])
def test_pergunta_vazia_vai_para_as_regras(texto):
    assert responder_com({})(texto, estado(), CFG)["resposta"] == "RESERVA"


@pytest.mark.parametrize("est", [None, {}, {"contexto": {"dia_semana": "xx", "hora_local": "10:00"}}])
def test_estado_invalido_vai_para_as_regras(est):
    assert responder_com({})("oi", est, CFG)["resposta"] == "RESERVA"


def test_confianca_baixa_na_intencao_vai_para_as_regras():
    fala = "como esta a umidade"
    f = roteiro(fala, "umidade", "estudo", ["a", "umidade", "."])
    f[11 + len(tx.tokens_usuario(fala))] = ("i_umidade", "i_temperatura", "i_luz")      # 3 intenções empatadas: 33 % cada
    assert responder_com(f)(fala, estado(), CFG)["resposta"] == "RESERVA"


def test_confianca_media_na_intencao_ainda_usa_o_modelo():
    fala = "como esta a umidade"
    f = roteiro(fala, "umidade", "estudo", ["a", "umidade", "."])
    f[11 + len(tx.tokens_usuario(fala))] = ("i_umidade", "i_temperatura")                # 2 empatadas: 50 %
    r = responder_com(f)(fala, estado(), CFG)
    assert r["origem_resposta"] == "modelo" and r["confianca_intencao"] == 0.5
    assert "Não tenho certeza de ter entendido a pergunta (confiança 50 %)" in r["incerteza"]


def test_geracao_que_nao_termina_ou_sai_vazia_vai_para_as_regras():
    fala = "como esta a umidade"
    assert responder_com(roteiro(fala, "umidade", "estudo", ["a", "umidade"], eos=False))(fala, estado(), CFG)["resposta"] == "RESERVA"
    assert responder_com(roteiro(fala, "umidade", "estudo", []))(fala, estado(), CFG)["resposta"] == "RESERVA"


def test_erro_inesperado_no_modelo_vai_para_as_regras_e_e_registrado(caplog):
    with caplog.at_level(logging.ERROR, logger="servidor.respostas_modelo"):
        r = responder_com({}, quebra=True)("oi tudo bem", estado(), CFG)
    assert r["resposta"] == "RESERVA"
    assert "oi tudo bem" not in caplog.text            # a pergunta não vai para o log


def test_resposta_do_modelo_tem_as_chaves_do_contrato():
    fala = "como esta a umidade"
    r = responder_com(roteiro(fala, "umidade", "estudo", ["a", "umidade", "."]))(fala, estado(), CFG)
    assert {"resposta", "origem_resposta", "incerteza", "intencao"} <= set(r)
    assert isinstance(r["resposta"], str) and r["resposta"][0].isupper()


# ------------------------------------------------------------------ ResponderPadrao
def test_nao_le_nada_ao_criar_e_sem_pasta_usa_as_regras(tmp_path, caplog):
    padrao = rm.ResponderPadrao(tmp_path / "nao_existe", fallback=regra_de_reserva)
    assert padrao._responder is None
    with caplog.at_level(logging.WARNING, logger="servidor.respostas_modelo"):
        assert padrao("oi", estado(), CFG)["resposta"] == "RESERVA"
    assert padrao.motivo_sem_modelo == "FileNotFoundError" and "usando respostas por regras" in caplog.text


def test_pasta_vem_da_variavel_de_ambiente(tmp_path):
    padrao = rm.ResponderPadrao(env={"MODELO_DIR": str(tmp_path / "x")}, fallback=regra_de_reserva)
    assert padrao._pasta_do_modelo() == tmp_path / "x"
    assert rm.ResponderPadrao(env={}, fallback=regra_de_reserva)._pasta_do_modelo() == rm.PASTA_PADRAO


@pytest.mark.parametrize("config", ["{nao e json", json.dumps({"arquitetura": {}}), json.dumps([])])
def test_pasta_estragada_usa_as_regras(tmp_path, config):
    (tmp_path / "config.json").write_text(config, encoding="utf-8")
    padrao = rm.ResponderPadrao(tmp_path, fallback=regra_de_reserva)
    assert padrao("oi", estado(), CFG)["resposta"] == "RESERVA"
    assert padrao.motivo_sem_modelo is not None


def test_pesos_estragados_usam_as_regras(pasta_treinada, tmp_path):
    import shutil
    for nome in ("config.json", "vocab.json"):
        shutil.copy(pasta_treinada / nome, tmp_path / nome)
    (tmp_path / "pesos.npz").write_bytes((pasta_treinada / "pesos.npz").read_bytes()[:200])    # arquivo cortado no meio
    padrao = rm.ResponderPadrao(tmp_path, fallback=regra_de_reserva)
    assert padrao("oi", estado(), CFG)["resposta"] == "RESERVA" and padrao.motivo_sem_modelo == "ValueError"


def test_padrao_sem_pasta_no_repositorio_responde_pelas_regras():
    r = rm.ResponderPadrao(RAIZ / "pasta_que_nao_existe")("oi", estado(), CFG)
    assert r["origem_resposta"] == rr.ORIGEM


# ------------------------------------------------------------------ com um modelo de verdade (PyTorch)
@pytest.fixture(scope="module")
def pasta_treinada(tmp_path_factory):
    pytest.importorskip("torch")
    import math
    from datetime import datetime, timezone
    from coleta import rotina as ro
    from coleta.baixar_firebase import Leitura
    from ia import treinar as tr
    t0 = int(datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc).timestamp())
    leit = [Leitura(t0 + i * 60, 27 + 5 * math.sin(i / 200), 40 + 15 * math.sin(i / 90), int(2000 + 1500 * math.sin(i / 300)))
            for i in range(48 * 60)]
    pasta = tmp_path_factory.mktemp("modelo")
    tr.executar(leit, CFG, ro.ler_rotina(str(RAIZ / "rotina.yaml")), [], pasta, passos=800, lote=32, semente=1,
                n_embd=64, n_layer=2, n_head=4, dropout=0.0, n_treino=4000, n_validacao=120, n_teste=120,
                n_cobertura=400, n_geracao=10, log=lambda s: None)
    return pasta


def test_modelo_treinado_responde_pergunta_de_umidade(pasta_treinada):
    padrao = rm.ResponderPadrao(pasta_treinada, semente=3, fallback=regra_de_reserva)
    r = padrao("como esta a umidade", estado(), CFG)
    assert r["origem_resposta"] == "modelo" and r["intencao"] == "umidade"
    assert "40,2" in r["resposta"] and "<" not in r["resposta"]


def test_modelo_treinado_entende_relato_e_pede_registro(pasta_treinada):
    padrao = rm.ResponderPadrao(pasta_treinada, semente=3, fallback=regra_de_reserva)
    r = padrao("oi estou estudando agora", estado(), CFG)
    assert r["origem_resposta"] == "modelo" and r["intencao"] == "relato" and r["atividade_estimada"] == "estudo"
    # o modelo pequeno do teste nem sempre passa do limiar: o que importa é registrar SÓ quando passa
    registrou, conf = r.get("atividade_relatada") == "estudo", r["confianca_atividade"]     # conf vem arredondada
    assert conf >= rm.LIMIAR_REGISTRO if registrou else conf <= rm.LIMIAR_REGISTRO


def test_modelo_treinado_nao_inventa_numero_sem_leitura(pasta_treinada):
    padrao = rm.ResponderPadrao(pasta_treinada, semente=3, fallback=regra_de_reserva)
    for fala in ("como esta a umidade", "qual a temperatura", "como esta o ambiente", "oi estou estudando agora"):
        r = padrao(fala, estado(sensor=False), CFG)
        sem_siglas = r["resposta"].replace("ESP32", "").replace("DHT11", "")   # siglas têm números; valores medidos não podem aparecer
        assert not any(ch.isdigit() for ch in sem_siglas) and "<" not in r["resposta"], (fala, r["resposta"])


def test_mesma_pergunta_mesma_semente_mesma_resposta(pasta_treinada):
    a = rm.ResponderPadrao(pasta_treinada, semente=9, fallback=regra_de_reserva)("como esta o ambiente", estado(), CFG)
    b = rm.ResponderPadrao(pasta_treinada, semente=9, fallback=regra_de_reserva)("como esta o ambiente", estado(), CFG)
    assert a == b


# ------------------------------------------------------------------ perguntas que não são relato e fora do assunto
@pytest.mark.parametrize("fala, esperado", [("hoje a noite tenho compromisso?", True), ("o que eu faço amanhã", True),
                                             ("qual minha proxima atividade", True), ("quando vou para a academia", True),
                                             ("estou estudando agora", False), ("cheguei na faculdade", False), ("vou para a academia agora", False), ("", False)])
def test_eh_pergunta(fala, esperado):
    assert rm.eh_pergunta(fala) is esperado


def test_pergunta_com_intencao_de_relato_nunca_registra():
    fala = "estou estudando agora?"
    r = responder_com(roteiro(fala, "relato", "estudo", ["entendi", "."]))(fala, estado(), CFG)
    assert r["origem_resposta"] == "modelo" and "atividade_relatada" not in r


def test_frase_quase_toda_desconhecida_vai_para_as_regras():
    fala = "quem ganhou a copa do mundo de futebol"          # só "a" está no vocabulário de teste
    assert responder_com(roteiro(fala, "umidade", "estudo", ["a", "umidade", "."]))(fala, estado(), CFG)["resposta"] == "RESERVA"


def test_frase_curta_ou_conhecida_nao_dispara_a_rede_de_seguranca():
    fala = "como esta a umidade"
    r = responder_com(roteiro(fala, "umidade", "estudo", ["a", "umidade", "."]))(fala, estado(), CFG)
    assert r["origem_resposta"] == "modelo"


def test_pergunta_geral_com_palavras_vazias_conhecidas_ainda_cai_na_rede():
    fala = "o que e redes neurais"                       # "o", "que", "e" não contam: só "redes" e "neurais"
    assert responder_com(roteiro(fala, "conselho", "estudo", ["a", "umidade", "."]))(fala, estado(), CFG)["resposta"] == "RESERVA"
    assert "Google" in rr.responder(fala, estado(), CFG)["resposta"]



# ------------------------------------------------------------------ memória da Aura (versão 3)
def estado_mem(memoria=None):
    e = estado()
    e.update({"hoje": "2026-11-25", "agora_ts": 1795000000, "memoria": memoria or {},
              "semana_rotina": {"qua": [{"inicio": "19:00", "fim": "22:30", "atividade": "faculdade"}]}})
    return e


def test_plano_vira_proposta_com_a_palavra_original():
    fala = "Mais tarde vou para a Igreja"
    r = responder_com(roteiro(fala, "plano", "estudo", ["anotado", ":", "<evento>", "."],
                              ficha=("f_dia_hoje", "f_oque", "<c5>")))(fala, estado_mem(), CFG)
    assert r["origem_resposta"] == "modelo" and r["resposta"] == "Anotado: Igreja, hoje."
    assert r["memoria_proposta"] == {"tipo": "eventos", "item": {"oque": "Igreja", "data": "2026-11-25", "periodo": None,
                                                                "hora": None, "criado_ts": 1795000000}}
    assert r["ficha"] == ["f_dia_hoje", "f_oque", "<c5>"]


def test_ensinar_professor_vira_proposta():
    fala = "meu professor de MLOps e o Gabriel"
    r = responder_com(roteiro(fala, "ensinar", "estudo", ["aprendi", ":", "<fato>", "."],
                              ficha=("f_materia", "<c3>", "f_prof", "<c6>")))(fala, estado_mem(), CFG)
    assert r["resposta"] == "Aprendi: o professor de MLOps é Gabriel." and r["memoria_proposta"]["tipo"] == "professores"


def test_ficha_sem_o_principal_vai_para_as_regras():
    fala = "mais tarde vou para a igreja"
    r = responder_com(roteiro(fala, "plano", "estudo", ["anotado", ":", "<evento>", "."], ficha=("f_dia_hoje",)))(
        fala, estado_mem(), CFG)
    assert r["resposta"] == "RESERVA"


def test_consulta_usa_a_memoria_e_quando_nao_sabe_diz_como_ensinar():
    fala = "quem e o professor de mlops"
    rot = roteiro(fala, "perguntar_fato", "estudo", ["olha", ":", "<info>", "."], ficha=("f_materia", "<c5>"))
    mem = {"professores": {"-a": {"materia": "MLOps", "prof": "Gabriel"}}}
    r = responder_com(rot)(fala, estado_mem(mem), CFG)
    assert r["resposta"] == "Olha: o professor de MLOps é Gabriel." and "memoria_proposta" not in r
    r = responder_com(rot)(fala, estado_mem(), CFG)
    assert r["resposta"].startswith("Ainda não sei isso") and r["origem_resposta"] == "modelo"


def test_semana_junta_rotina_e_aulas_ensinadas():
    fala = "quais aulas tenho na semana"
    mem = {"aulas": {"-a": {"materia": "Cálculo", "dia": "qua", "periodo": None, "hora": 19}}}
    r = responder_com(roteiro(fala, "semana", "estudo", ["olha", ":", "<info>", "."]))(fala, estado_mem(mem), CFG)
    assert "quarta: faculdade 19:00–22:30, aula de Cálculo quarta às 19h" in r["resposta"]


def test_plano_sem_o_que_vira_consulta_da_rotina_do_servidor():
    """Print de 01/12: "Fale a rotina de hoje" -> modelo disse plano com o que = "hoje". Agora: consulta do dia."""
    from datetime import date
    from types import SimpleNamespace
    from servidor import memoria as mem
    estado = {"memoria": {}, "semana_rotina": {"seg": [{"atividade": "academia", "inicio": "20:00", "fim": "22:00"}]}}
    ger = SimpleNamespace(intencao="plano", prob_intencao=0.69, ficha=("f_dia_hoje", "f_oque", "<c4>"))
    fala = ["fale", "a", "rotina", "de", "hoje"]
    assert mem.proposta("plano", ger.ficha, "Fale a rotina de hoje", date(2026, 11, 30), 1) is None
    r = rm._consulta_de_reserva(ger, fala, "Fale a rotina de hoje", estado, date(2026, 11, 30))
    assert r["origem_resposta"] == "consulta" and r["intencao"] == "semana"
    assert r["resposta"] == "Pelo que eu sei, hoje você tem: academia 20:00–22:00."
    relato = SimpleNamespace(intencao="plano", prob_intencao=0.9, ficha=("f_oque", "<c0>"))
    assert rm._consulta_de_reserva(relato, ["igreja"], "igreja", estado, date(2026, 11, 30)) is None
