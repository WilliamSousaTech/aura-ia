"""Testes de servidor/respostas_regras.py. Nenhum usa o relógio de verdade: cada teste escolhe o instante."""
import copy
import json
from datetime import datetime

import pytest

from coleta import regras
from coleta import rotina as ro
from coleta.baixar_firebase import Leitura
from coleta.rotina import carregar_rotina
from servidor import estado as es
from servidor import respostas_regras as rr

CFG = {
    "temperatura_c": {"limites": [26, 31]},
    "umidade_pct": {"limites": [30, 60]},
    "luz": {"invertido": False, "limites": [1200, 2800]},
}


def bloco(dias, ini, fim, atividade):
    return {"dias": dias, "inicio": ini, "fim": fim, "atividade": atividade}


ROTINA = carregar_rotina({"blocos": [bloco("seg-sex", "14:00", "18:00", "faculdade"),
                                     bloco("seg-sex", "20:00", "22:00", "academia")]})


def em(h, m=0):
    return datetime(2026, 11, 23, h, m, tzinfo=ro.FUSO_LOCAL)   # segunda-feira


def est(temp=27.4, umid=52.0, ldr=2000, atras=20, agora=None, rotina=ROTINA, avisos=(), leitura="padrao"):
    agora = agora or em(15, 30)
    lei = Leitura(int(agora.timestamp()) - atras, temp, umid, ldr) if leitura == "padrao" else leitura
    return es.montar_estado(lei, rotina, avisos, agora, CFG)


def resp(pergunta, estado=None, **kw):
    return rr.responder(pergunta, estado if estado is not None else est(**kw), CFG)


def txt(pergunta, **kw):
    return resp(pergunta, **kw)["resposta"]


# ======================================================================================
# Normalização e intenção
# ======================================================================================
@pytest.mark.parametrize("entrada,esperado", [
    ("Está CALOR?!", "esta calor"), ("  almoço\te   JANTAR\n", "almoco e jantar"), ("São Paulo", "sao paulo"),
    ("a-b_c", "a b c"), ("", ""), ("???", ""), ("ÇÃÕ", "cao"), ("Ünïcödé", "unicode"),
    ("a1b", "a1b"), ("27 graus!", "27 graus"), ("2026-11-23", "2026 11 23"), ("a9b", "a9b"), ("a0b", "a0b"),
])
def test_normalizar(entrada, esperado):
    assert rr.normalizar(entrada) == esperado


@pytest.mark.parametrize("nao_texto", [None, 5, 1.5, [], {}, b"calor", True])
def test_normalizar_nao_texto_vira_vazio(nao_texto):
    assert rr.normalizar(nao_texto) == ""
    assert rr.detectar_intencao(nao_texto) == "vazio"


@pytest.mark.parametrize("pergunta,intencao", [
    # vazio
    ("", "vazio"), ("   ", "vazio"), ("???", "vazio"), ("!!!", "vazio"),
    # saudação
    ("oi", "saudacao"), ("Olá!", "saudacao"), ("Bom dia", "saudacao"), ("boa tarde", "saudacao"), ("opa", "saudacao"),
    # histórico
    ("Resumo do dia", "historico"), ("Isso é normal para esta hora?", "historico"), ("como foi ontem", "historico"),
    ("qual a média de hoje?", "historico"), ("vai esquentar amanhã?", "historico"), ("previsão do tempo", "historico"),
    ("o que costuma acontecer?", "historico"),
    # conselho
    ("O que devo fazer agora?", "conselho"), ("me dá uma dica", "conselho"), ("o que você recomenda?", "conselho"),
    ("posso abrir a janela?", "conselho"), ("Está calor, o que faço?", "conselho"), ("o que você sugere?", "conselho"),
    ("preciso de algum cuidado?", "conselho"), ("me sugira algo", "conselho"),
    # rotina
    ("Qual a próxima atividade?", "rotina"), ("o que tenho depois?", "rotina"), ("Qual o meu horário?", "rotina"),
    ("quando é a aula?", "rotina"), ("Tenho aula hoje?", "rotina"), ("e a academia?", "rotina"),
    ("Qual minha rotina?", "rotina"),
    # temperatura
    ("Está calor?", "temperatura"), ("ta quente aqui", "temperatura"), ("qual a temperatura?", "temperatura"),
    ("quantos graus?", "temperatura"), ("está frio?", "temperatura"), ("Tá abafado?", "temperatura"),
    # umidade
    ("Qual a umidade?", "umidade"), ("o ar está seco?", "umidade"), ("tá úmido?", "umidade"),
    # luz
    ("Está escuro?", "luz"), ("tem luz?", "luz"), ("Está claro aqui?", "luz"), ("tá iluminado?", "luz"),
    ("tem sol?", "luz"), ("tem claridade?", "luz"), ("Qual a luminosidade?", "luz"),
    # ambiente
    ("Como está o ambiente?", "ambiente"), ("como esta o quarto", "ambiente"), ("tudo bem?", "ambiente"),
    ("status", "ambiente"), ("me mostre os dados", "ambiente"), ("como tá?", "ambiente"),
    ("calor e umidade", "ambiente"), ("Está calor e escuro?", "ambiente"), ("umidade e luz", "ambiente"),
    # desconhecida
    ("blablabla", "desconhecida"), ("quem é você?", "desconhecida"), ("qual a capital da França?", "desconhecida"),
    ("conte uma piada", "desconhecida"),
])
def test_intencao(pergunta, intencao):
    assert rr.detectar_intencao(pergunta) == intencao


@pytest.mark.parametrize("pergunta,intencao", [
    ("oi está calor?", "temperatura"),                    # sensor vence a saudação
    ("Oi, como está o ambiente?", "ambiente"),
    ("Está calor, o que faço?", "conselho"),              # conselho vence o sensor
    ("Tenho aula quando estiver calor?", "rotina"),       # palavra forte de rotina vence o sensor
    ("A faculdade está quente?", "temperatura"),          # palavra fraca de rotina perde para o sensor
    ("o que tenho na academia depois?", "rotina"),
    ("vai estar calor amanhã?", "historico"),             # histórico vence tudo
    ("ESTÁ CALOR???", "temperatura"), ("está   calor\n", "temperatura"), ("Está-calor", "temperatura"),
    ("ESTA CALOR", "temperatura"), ("esta calor", "temperatura"),
    ("vai esquentar amanhã, o que devo fazer?", "historico"),      # histórico vence conselho
    ("o que devo fazer depois?", "conselho"),                      # conselho vence rotina forte
    ("oi pessoal como vai", "saudacao"), ("bom dia pessoal", "saudacao"),
    ("oi pessoal como vai você", "desconhecida"),                  # saudação só com até 4 palavras
    ("medicamento", "desconhecida"), ("paranormal", "desconhecida"), ("satisfazer", "desconhecida"),
    ("recalor", "desconhecida"), ("xumido", "desconhecida"),       # a raiz casa só o começo da palavra
])
def test_prioridades_e_variacoes(pergunta, intencao):
    assert rr.detectar_intencao(pergunta) == intencao


def test_so_a_primeira_parte_da_pergunta_conta():
    assert rr.detectar_intencao("x " * 200 + "calor") == "desconhecida"       # "calor" passa de 300 caracteres
    assert rr.detectar_intencao("calor " + "x" * 10_000) == "temperatura"
    assert rr.LIMITE_PERGUNTA == 300


def test_palavra_exata_sol_nao_casa_com_solucao():
    assert rr.detectar_intencao("qual a solução?") == "desconhecida"
    assert rr.detectar_intencao("tem sol?") == "luz"


def test_toda_intencao_e_alcancavel_e_responde():
    exemplos = {"vazio": "", "saudacao": "oi", "historico": "resumo do dia", "conselho": "o que devo fazer?",
                "rotina": "qual a próxima atividade?", "temperatura": "está calor?", "umidade": "qual a umidade?",
                "luz": "está escuro?", "ambiente": "como está o ambiente?", "desconhecida": "blablabla"}
    assert set(exemplos) == set(rr.INTENCOES)
    for intencao, pergunta in exemplos.items():
        saida = resp(pergunta)
        assert saida["intencao"] == intencao
        assert isinstance(saida["resposta"], str) and saida["resposta"].strip()


# ======================================================================================
# Formatação
# ======================================================================================
@pytest.mark.parametrize("minutos,esperado", [
    (0, "0 minutos"), (1, "1 minuto"), (2, "2 minutos"), (59, "59 minutos"), (60, "1 hora"), (61, "1 hora e 1 minuto"),
    (90, "1 hora e 30 minutos"), (120, "2 horas"), (135, "2 horas e 15 minutos"), (270, "4 horas e 30 minutos"),
])
def test_duracao_min(minutos, esperado):
    assert rr._duracao_min(minutos) == esperado


@pytest.mark.parametrize("segundos,esperado", [
    (1, "1 segundo"), (2, "2 segundos"), (59, "59 segundos"), (60, "1 minuto"), (119, "1 minuto"), (600, "10 minutos"),
    (3600, "1 hora"), (3960, "1 hora e 6 minutos"),
])
def test_duracao_s(segundos, esperado):
    assert rr._duracao_s(segundos) == esperado


@pytest.mark.parametrize("valor,esperado", [
    (27.0, "27"), (27.44, "27,4"), (0.0, "0"), (-3.0, "-3"), (-3.5, "-3,5"), (100, "100"), (52.04, "52"),
])
def test_dec(valor, esperado):
    assert rr._dec(valor) == esperado


@pytest.mark.parametrize("itens,esperado", [(["a"], "a"), (["a", "b"], "a e b"), (["a", "b", "c"], "a, b e c")])
def test_juntar(itens, esperado):
    assert rr._juntar(itens) == esperado


def test_nome_atividade():
    assert rr.nome_atividade("se_arrumar") == "se arrumar"
    assert rr.nome_atividade("faculdade") == "faculdade"
    assert rr.nome_atividade("minha_coisa_nova") == "minha coisa nova"
    for vazio in (None, "", 5):
        assert rr.nome_atividade(vazio) == "tempo livre"


def test_todo_botao_padrao_tem_nome_falado():
    assert all(a in rr.NOMES_ATIVIDADE for a in es.ATIVIDADES_PADRAO)


# ======================================================================================
# Temperatura
# ======================================================================================
def test_temperatura_amena():
    t = txt("Está calor?", temp=24.0)
    assert t == "A temperatura está em cerca de 24 °C, agradável."


def test_temperatura_quente():
    assert txt("Está calor?", temp=28.0) == "A temperatura está em cerca de 28 °C, quente. Vale ventilar o ambiente e beber água."


def test_temperatura_muito_quente():
    t = txt("Está calor?", temp=33.5)
    assert t == "A temperatura está em cerca de 33,5 °C, muito quente. Vale ligar o ventilador e beber água."
    assert t.count("beber água") == 1


@pytest.mark.parametrize("temp,categoria", [(25.9, "agradável"), (26.0, "quente"), (30.9, "quente"), (31.0, "muito quente")])
def test_temperatura_nos_limites(temp, categoria):
    assert f", {categoria}." in txt("temperatura", temp=temp)


def test_temperatura_so_fala_de_temperatura():
    t = txt("Está calor?", temp=28.0, umid=70.0, ldr=100)
    assert "janela" not in t and "luz" not in t.lower() and "umidade" not in t


def test_sensor_de_temperatura_falhou():
    t = txt("Está calor?", temp=float("nan"))
    assert t == "O sensor não mandou a temperatura na última leitura."


# ======================================================================================
# Umidade
# ======================================================================================
def test_umidade_seca():
    assert txt("Qual a umidade?", umid=25.0) == "A umidade está em cerca de 25 %, o ar está seco. Vale beber água."


def test_umidade_confortavel_sem_conselho():
    assert txt("Qual a umidade?", umid=50.0) == "A umidade está em cerca de 50 %, está confortável."


def test_umidade_alta():
    assert txt("Qual a umidade?", umid=70.0) == "A umidade está em cerca de 70 %, o ar está úmido. Vale abrir uma janela."


@pytest.mark.parametrize("umid,trecho", [(29.9, "seco"), (30.0, "confortável"), (59.9, "confortável"), (60.0, "úmido")])
def test_umidade_nos_limites(umid, trecho):
    assert trecho in txt("umidade", umid=umid)


def test_umidade_nao_mistura_conselho_de_calor():
    t = txt("Qual a umidade?", temp=33.0, umid=25.0)
    assert t == "A umidade está em cerca de 25 %, o ar está seco. Vale beber água."


def test_sensor_de_umidade_falhou():
    assert txt("umidade", umid=None) == "O sensor não mandou a umidade na última leitura."


# ======================================================================================
# Luz
# ======================================================================================
def test_luz_baixa():
    assert txt("Está escuro?", ldr=100) == "Está pouco iluminado. Vale acender uma luz."


def test_luz_media():
    assert txt("Está escuro?", ldr=2000) == "A luz está moderada."


def test_luz_alta_com_calor_sugere_cortina():
    assert txt("Está escuro?", ldr=3500, temp=28.0) == "Está bem iluminado. Vale fechar a cortina."


def test_luz_alta_sem_calor_nao_sugere_cortina():
    assert txt("Está escuro?", ldr=3500, temp=24.0) == "Está bem iluminado."


def test_luz_alta_sem_temperatura_nao_sugere_cortina():
    assert txt("Está escuro?", ldr=3500, temp=None) == "Está bem iluminado."


def test_luz_nao_mistura_conselho_de_calor():
    t = txt("Está escuro?", ldr=100, temp=33.0, umid=25.0).lower()
    assert t == "está pouco iluminado. vale acender uma luz."
    assert "ventila" not in t and "água" not in t


@pytest.mark.parametrize("ldr,trecho", [(1199, "pouco iluminado"), (1200, "moderada"), (2799, "moderada"), (2800, "bem iluminado")])
def test_luz_nos_limites(ldr, trecho):
    assert trecho in txt("luz", ldr=ldr)


def test_sensor_de_luz_falhou():
    assert txt("luz", ldr=None) == "O sensor de luz não mandou valor na última leitura."


# ======================================================================================
# Ambiente
# ======================================================================================
def test_ambiente_completo():
    t = txt("Como está o ambiente?", temp=27.44, umid=52.0, ldr=100)
    assert t == ("O ambiente está assim: 27,4 °C (quente), umidade de 52 % (confortável) e luz baixa. "
                 "Vale ventilar o ambiente, acender uma luz e beber água.")


def test_ambiente_tudo_bem():
    t = txt("Como está o ambiente?", temp=24.0, umid=50.0, ldr=2000)
    assert t == "O ambiente está assim: 24 °C (agradável), umidade de 50 % (confortável) e luz moderada."


def test_ambiente_com_campo_faltando():
    t = txt("Como está o ambiente?", temp=None, umid=50.0, ldr=2000)
    assert t == "O ambiente está assim: umidade de 50 % (confortável) e luz moderada. O sensor não mandou: temperatura."


def test_ambiente_com_dois_campos_faltando():
    t = txt("Como está o ambiente?", temp=None, umid=None, ldr=2000)
    assert "O sensor não mandou: temperatura e umidade." in t


def test_ambiente_sem_nenhum_valor():
    assert txt("Como está o ambiente?", temp=None, umid=None, ldr=None) == "O sensor não mandou nenhum valor na última leitura."


def test_pergunta_com_dois_assuntos_vira_ambiente():
    assert resp("calor e umidade")["intencao"] == "ambiente"


# ======================================================================================
# Conselho
# ======================================================================================
def test_conselho_com_calor_e_aula_chegando():
    t = txt("O que devo fazer agora?", temp=28.0, umid=52.0, ldr=2000, agora=em(13, 20))
    assert t == "Pelo ambiente, vale ventilar o ambiente e beber água. Daqui a 40 minutos: faculdade."


def test_conselho_ambiente_tranquilo_e_rotina_agora():
    t = txt("O que devo fazer agora?", temp=24.0, umid=50.0, ldr=2000, agora=em(15, 30))
    assert t == "O ambiente está tranquilo, não vejo nada para ajustar. Pela rotina, agora é faculdade."


def test_conselho_com_aviso_do_usuario():
    agora = em(15, 30)
    avisos = [(int(em(15, 20).timestamp()), "estudo")]
    t = txt("O que devo fazer agora?", temp=24.0, umid=50.0, ldr=2000, agora=agora, avisos=avisos)
    assert "Você avisou que está em estudo." in t and "Pela rotina" not in t


@pytest.mark.parametrize("hora,minuto,aparece", [(13, 0, True), (12, 59, False), (13, 20, True), (12, 0, False), (13, 59, True)])
def test_lembrete_so_ate_60_minutos(hora, minuto, aparece):
    t = txt("O que devo fazer agora?", agora=em(hora, minuto))
    assert ("Daqui a" in t) is aparece


def test_lembrete_de_exatamente_uma_hora():
    assert "Daqui a 1 hora: faculdade." in txt("O que devo fazer agora?", agora=em(13, 0))


def test_lembrete_na_hora_exata():
    e = est(agora=em(13, 20))
    e["contexto"]["minutos_ate_proxima"] = 0
    assert "Está na hora: faculdade." in resp("O que devo fazer agora?", e)["resposta"]


def test_minutos_negativos_viram_zero():
    e = est(agora=em(13, 20))
    e["contexto"]["minutos_ate_proxima"] = -5
    assert "Está na hora: faculdade." in resp("O que devo fazer agora?", e)["resposta"]
    assert resp("próxima atividade", e)["resposta"].endswith("Depois: faculdade em 0 minutos.")


def test_lembrete_nao_aparece_se_proxima_some_mesmo_com_minutos():
    e = est(agora=em(13, 20))
    e["contexto"]["proxima"] = None                      # contexto inconsistente: há minutos, mas não há atividade
    assert e["contexto"]["minutos_ate_proxima"] == 40
    assert "Daqui a" not in resp("O que devo fazer agora?", e)["resposta"]


def test_lembrete_nao_aparece_sem_minutos():
    e = est(agora=em(13, 20))
    e["contexto"]["minutos_ate_proxima"] = None
    assert "Daqui a" not in resp("O que devo fazer agora?", e)["resposta"]


def test_lembrete_nao_aparece_sem_proxima():
    e = est(agora=em(13, 20))
    e["contexto"]["proxima"], e["contexto"]["minutos_ate_proxima"] = None, None
    assert "Daqui a" not in resp("O que devo fazer agora?", e)["resposta"]


def test_conselho_sem_leitura_ainda_fala_da_rotina():
    t = txt("O que devo fazer agora?", leitura=None, agora=em(13, 20))
    assert t == "Ainda não chegou nenhuma leitura do ESP32. Confira se ele está ligado e com Wi-Fi. Daqui a 40 minutos: faculdade."


def test_conselho_com_sensor_incompleto():
    t = txt("O que devo fazer agora?", temp=None, umid=50.0, ldr=2000, agora=em(15, 30))
    assert "O sensor não mandou: temperatura." in t


def test_conselho_com_leitura_velha_avisa_a_idade():
    t = txt("O que devo fazer agora?", atras=600, agora=em(15, 30))
    assert "Atenção: esta leitura tem 10 minutos." in t


def test_conselho_sem_contexto_so_fala_do_ambiente():
    e = est(temp=24.0, umid=50.0, ldr=2000)
    del e["contexto"]
    assert resp("O que devo fazer agora?", e)["resposta"] == "O ambiente está tranquilo, não vejo nada para ajustar."


def test_conselho_com_ambiente_quente_umido_e_escuro():
    t = txt("O que devo fazer agora?", temp=33.0, umid=70.0, ldr=100, agora=em(15, 30))
    assert t.startswith("Pelo ambiente, vale ligar o ventilador, beber água")
    assert "abrir uma janela" in t and "acender uma luz" in t


# ======================================================================================
# Rotina
# ======================================================================================
def test_rotina_pela_rotina():
    assert txt("Qual a próxima atividade?", agora=em(15, 30)) == "Pela rotina, agora é faculdade. Depois: academia em 4 horas e 30 minutos."


def test_rotina_tempo_livre():
    assert txt("Qual a próxima atividade?", agora=em(13, 20)) == "Agora não há nada na rotina: tempo livre. Depois: faculdade em 40 minutos."


def test_rotina_com_aviso():
    avisos = [(int(em(15, 20).timestamp()), "academia")]
    t = txt("Qual a próxima atividade?", agora=em(15, 30), avisos=avisos)
    assert t.startswith("Você avisou que está em academia.")


@pytest.mark.parametrize("minutos,esperado", [(1, "1 minuto"), (60, "1 hora"), (90, "1 hora e 30 minutos"), (120, "2 horas")])
def test_rotina_formata_o_tempo(minutos, esperado):
    e = est(agora=em(15, 30))
    e["contexto"]["minutos_ate_proxima"] = minutos
    assert resp("próxima atividade", e)["resposta"].endswith(f"Depois: academia em {esperado}.")


def test_rotina_sem_proxima():
    e = est(agora=em(15, 30))
    e["contexto"]["proxima"], e["contexto"]["minutos_ate_proxima"] = None, None
    assert resp("próxima atividade", e)["resposta"] == "Pela rotina, agora é faculdade. Não há nada previsto nos próximos dias."


def test_rotina_proxima_sem_minutos_nao_inventa_tempo():
    e = est(agora=em(15, 30))
    e["contexto"]["minutos_ate_proxima"] = None
    assert "Depois:" not in resp("próxima atividade", e)["resposta"]


def test_rotina_nao_precisa_de_leitura():
    t = txt("Qual a próxima atividade?", leitura=None, agora=em(15, 30))
    assert t.startswith("Pela rotina, agora é faculdade.")


def test_rotina_sem_contexto():
    assert resp("próxima atividade", {})["resposta"] == "Não tenho informação da sua rotina agora."


def test_rotina_usa_nome_falado_da_atividade():
    r = carregar_rotina({"blocos": [bloco("seg-sex", "13:00", "14:00", "se_arrumar")]})
    assert txt("Qual a próxima atividade?", agora=em(12, 30), rotina=r).endswith("Depois: se arrumar em 30 minutos.")


# ======================================================================================
# Sem leitura, leitura velha, leitura estranha
# ======================================================================================
@pytest.mark.parametrize("pergunta", ["Está calor?", "Qual a umidade?", "Está escuro?", "Como está o ambiente?"])
def test_sem_leitura_nao_inventa_numero(pergunta):
    saida = resp(pergunta, leitura=None)
    assert saida["resposta"] == "Ainda não chegou nenhuma leitura do ESP32. Confira se ele está ligado e com Wi-Fi."
    assert "DHT11" not in saida["incerteza"]


@pytest.mark.parametrize("estado", [{}, None, {"leitura": None}, {"leitura": "texto"}, {"leitura": []}])
def test_estado_sem_leitura_utilizavel(estado):
    assert rr.responder("Está calor?", estado, CFG)["resposta"].startswith("Ainda não chegou nenhuma leitura")


def test_leitura_muito_velha_nao_da_numero():
    saida = resp("Está calor?", temp=28.0, atras=3960)
    assert saida["resposta"] == ("A última leitura é de há 1 hora e 6 minutos, então não dá para dizer como está agora. "
                                 "Confira se o ESP32 está ligado e com Wi-Fi.")
    assert "28" not in saida["resposta"] and "DHT11" not in saida["incerteza"]


@pytest.mark.parametrize("atras,vale", [(1799, True), (1800, True), (1801, False), (3600, False)])
def test_fronteira_da_leitura_muito_velha(atras, vale):
    assert ("28" in txt("Está calor?", temp=28.0, atras=atras)) is vale


@pytest.mark.parametrize("atras,aviso", [(0, False), (180, False), (181, True), (600, True), (1800, True)])
def test_fronteira_do_aviso_de_idade(atras, aviso):
    assert ("Atenção: esta leitura tem" in txt("Está calor?", atras=atras)) is aviso


@pytest.mark.parametrize("pergunta", ["Está calor?", "Qual a umidade?", "Está escuro?", "Como está o ambiente?"])
def test_aviso_de_idade_em_toda_resposta_com_sensor(pergunta):
    assert "Atenção: esta leitura tem 5 minutos." in txt(pergunta, atras=300)
    assert "Atenção" not in txt(pergunta, atras=60)


def test_aviso_de_idade_usa_a_unidade_certa():
    assert "Atenção: esta leitura tem 3 minutos." in txt("Está calor?", atras=181)
    assert "Atenção: esta leitura tem 30 minutos." in txt("Está calor?", atras=1800)


def test_idade_ausente_nao_derruba():
    e = est()
    e["leitura"]["ha_segundos"] = None
    assert "cerca de 27,4 °C" in resp("Está calor?", e)["resposta"]


@pytest.mark.parametrize("estranho", [True, "abc", float("nan"), -50])
def test_idade_estranha_nao_derruba(estranho):
    e = est()
    e["leitura"]["ha_segundos"] = estranho
    assert "cerca de 27,4 °C" in resp("Está calor?", e)["resposta"]


def test_leitura_sem_campos_nao_derruba():
    e = {"leitura": {}, "contexto": None}
    assert rr.responder("Está calor?", e, CFG)["resposta"] == "O sensor não mandou a temperatura na última leitura."
    assert rr.responder("Como está o ambiente?", e, CFG)["resposta"] == "O sensor não mandou nenhum valor na última leitura."


@pytest.mark.parametrize("ruim", [float("nan"), float("inf"), True, "27", None])
def test_valor_invalido_do_sensor_vira_falha_de_sensor(ruim):
    assert txt("Está calor?", temp=ruim) == "O sensor não mandou a temperatura na última leitura."


def test_luz_invertida_no_config():
    cfg = {**CFG, "luz": {"invertido": True, "limites": [1200, 2800]}}
    e = est(ldr=100, temp=24.0)
    assert rr.responder("está escuro?", e, cfg)["resposta"] == "Está bem iluminado."   # 4095 - 100 = 3995


# ======================================================================================
# Histórico, saudação, desconhecida, vazio
# ======================================================================================
def test_historico_e_honesto_sobre_o_que_nao_sabe():
    saida = resp("Isso é normal para esta hora?")
    assert "Ainda não sei" in saida["resposta"] and "histórico" in saida["resposta"]
    assert "DHT11" not in saida["incerteza"]


def test_historico_funciona_sem_leitura():
    assert "Ainda não sei" in resp("resumo do dia", leitura=None)["resposta"]


def test_saudacao_ensina_o_que_perguntar():
    t = txt("oi")
    assert t.startswith("Oi!") and "está calor?" in t and "o que devo fazer agora?" in t


def test_desconhecida_lista_o_que_sabe():
    t = txt("conte uma piada")
    assert t.startswith("Essa pergunta foge") and "Google" in t
    assert all(p in t for p in ("temperatura", "umidade", "luz", "rotina"))


def test_vazio_pede_pergunta():
    assert txt("") == 'Digite ou fale uma pergunta, por exemplo: "está calor?".'


# ======================================================================================
# Contrato, incerteza e segurança
# ======================================================================================
def test_contrato_da_saida():
    saida = resp("Está calor?")
    assert set(saida) == {"resposta", "origem_resposta", "incerteza", "intencao"}
    assert saida["origem_resposta"] == "provisorio"
    assert all(isinstance(saida[c], str) and saida[c] for c in saida)
    json.dumps(saida, allow_nan=False)


@pytest.mark.parametrize("pergunta", ["Está calor?", "Qual a umidade?", "Está escuro?", "Como está o ambiente?", "O que devo fazer agora?"])
def test_incerteza_do_sensor_acompanha_respostas_com_numeros(pergunta):
    inc = resp(pergunta)["incerteza"]
    assert inc == "Resposta por regras, não pelo modelo treinado. DHT11: erro típico de ±2 °C e ±5 % de umidade."


@pytest.mark.parametrize("pergunta", ["Qual a próxima atividade?", "resumo do dia", "oi", "blablabla", ""])
def test_incerteza_sem_sensor_e_so_o_aviso_de_regras(pergunta):
    assert resp(pergunta)["incerteza"] == "Resposta por regras, não pelo modelo treinado."


def test_conselho_sem_leitura_nao_cita_o_sensor():
    assert "DHT11" not in resp("O que devo fazer agora?", leitura=None)["incerteza"]


def test_deterministico():
    e = est(temp=33.0, umid=25.0, ldr=100, agora=em(13, 20))
    primeira = [rr.responder(p, e, CFG) for p in ("calor", "o que devo fazer", "ambiente", "rotina")]
    segunda = [rr.responder(p, e, CFG) for p in ("calor", "o que devo fazer", "ambiente", "rotina")]
    assert primeira == segunda


def test_nao_altera_as_entradas():
    e, cfg = est(temp=33.0, agora=em(13, 20)), copy.deepcopy(CFG)
    antes_e, antes_cfg = copy.deepcopy(e), copy.deepcopy(cfg)
    for p in ("calor", "o que devo fazer", "ambiente", "rotina", "umidade", "luz"):
        rr.responder(p, e, cfg)
    assert e == antes_e and cfg == antes_cfg


@pytest.mark.parametrize("pergunta", [
    "calor <script>alert(1)</script>", "calor {{7*7}} ${jndi:ldap://x}", "calor '; DROP TABLE x;--",
    "calor ‮⁦texto", "calor %s %d {0}",
])
def test_a_pergunta_nunca_volta_na_resposta(pergunta):
    saida = resp(pergunta)
    assert saida["intencao"] == "temperatura"
    corpo = saida["resposta"] + saida["incerteza"]
    for pedaco in ("script", "alert", "jndi", "DROP", "7*7", "{0}", "%s", "‮"):
        assert pedaco not in corpo


def test_pergunta_gigante_nao_trava_nem_volta():
    saida = resp("calor " + "ab" * 50_000)
    assert saida["intencao"] == "temperatura" and len(saida["resposta"]) < 400


# ======================================================================================
# Coerência com coleta/regras.py
# ======================================================================================
@pytest.mark.parametrize("temp_cat", [None, *regras.TEMP_NOMES])
@pytest.mark.parametrize("umid_cat", [None, *regras.UMID_NOMES])
@pytest.mark.parametrize("luz_cat", [None, *regras.LUZ_NOMES])
def test_acoes_incluem_as_de_regras_sem_repetir(temp_cat, umid_cat, luz_cat):
    acoes = rr._acoes(temp_cat, umid_cat, luz_cat)
    assert len(acoes) == len(set(acoes))
    de_regras = regras.acoes_recomendadas(temp_cat or "amena", umid_cat or "confortavel", luz_cat or "media")
    esperadas = {parte for item in de_regras for parte in item.split(" e ")}
    assert esperadas <= set(acoes)
    if temp_cat in ("quente", "muito_quente"):
        assert "beber água" in acoes
    assert all(" e " not in a for a in acoes)    # o "e" da frase só junta itens


def test_calor_sempre_sugere_agua():
    for temp in (26.0, 30.9, 31.0, 40.0):
        assert "beber água" in txt("calor", temp=temp)
    assert "beber água" not in txt("calor", temp=25.9)


def test_acoes_sem_repeticao_mesmo_se_regras_repetir(monkeypatch):
    monkeypatch.setattr(regras, "acoes_recomendadas",
                        lambda *a: ["beber água", "ligar o ventilador e beber água", "beber água"])
    assert rr._acoes("muito_quente", "seca", "media") == ["beber água", "ligar o ventilador"]
