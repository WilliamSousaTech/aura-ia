"""Testes da rotina. Nenhum usa o relógio de verdade: cada teste escolhe o instante."""
from datetime import datetime, timedelta, timezone

import pytest
import yaml

from coleta import baixar_firebase as bf
from coleta import rotina as ro
from coleta.rotina import carregar_rotina

SEG = datetime(2026, 11, 23)   # segunda-feira, hora local


def em(dias, h=0, m=0, s=0):
    """Instante local (sem fuso) a `dias` da segunda-feira 23/11/2026."""
    return (SEG + timedelta(days=dias)).replace(hour=h, minute=m, second=s)


def ts(dt):
    """ts em UTC de um instante local (sem fuso)."""
    return int(dt.replace(tzinfo=ro.FUSO_LOCAL).timestamp())


def bloco(dias, ini, fim, atividade):
    return {"dias": dias, "inicio": ini, "fim": fim, "atividade": atividade}


def montar(*blocos, validade=4):
    return carregar_rotina({"aviso_validade_h": validade, "blocos": list(blocos)})


@pytest.fixture
def aula():
    return montar(bloco("seg-sex", "13:00", "14:00", "se_arrumar"), bloco("seg-sex", "14:00", "18:00", "faculdade"))


# ---------- dias e horas ----------
def test_fuso_igual_ao_do_modulo_de_download():
    assert ro.FUSO_LOCAL.utcoffset(None) == bf.FUSO_LOCAL.utcoffset(None) == timedelta(hours=-3)


@pytest.mark.parametrize("entrada,esperado", [
    ("seg-sex", [0, 1, 2, 3, 4]),
    ("sab,dom", [5, 6]),
    (["seg", "qua-sex"], [0, 2, 3, 4]),
    ("sab-seg", [0, 5, 6]),          # dá a volta na semana
    ("SÁB", [5]),
    ("sex-sex", [4]),
    ("seg, seg", [0]),
])
def test_parse_dias_valido(entrada, esperado):
    assert ro.parse_dias(entrada) == esperado


@pytest.mark.parametrize("entrada", ["xyz", "", [], 5, ["seg", 3], "seg-xyz", "seg-ter-qua", None])
def test_parse_dias_invalido(entrada):
    with pytest.raises(ValueError):
        ro.parse_dias(entrada)


@pytest.mark.parametrize("texto,minutos", [("00:00", 0), ("8:05", 485), ("13:30", 810), ("23:59", 1439)])
def test_parse_hora_valida(texto, minutos):
    assert ro.parse_hora(texto) == minutos


def test_parse_hora_24_so_quando_permitido():
    assert ro.parse_hora("24:00", permitir_24=True) == 1440
    for ruim in ("24:00", "24:01", "25:00", "12:60", "1230", "", "ab:cd", "-1:00"):
        with pytest.raises(ValueError):
            ro.parse_hora(ruim, permitir_24=True if ruim == "24:01" else False)


@pytest.mark.parametrize("ruim", [810, 13.5, None, True])
def test_parse_hora_recusa_o_que_nao_e_texto_e_pede_aspas(ruim):
    with pytest.raises(ValueError, match="aspas"):
        ro.parse_hora(ruim)


def test_yaml_sem_aspas_e_recusado_em_vez_de_virar_horario_errado():
    # PyYAML lê 13:30 como o número 810: sem esta proteção a rotina ficaria errada em silêncio.
    dados = yaml.safe_load("blocos:\n  - {dias: seg, inicio: 13:30, fim: \"14:00\", atividade: x}\n")
    with pytest.raises(ValueError, match="aspas"):
        carregar_rotina(dados)


# ---------- carregar / validar ----------
def test_rotina_vazia_e_valida():
    assert carregar_rotina({}).blocos == ()
    assert carregar_rotina({"blocos": []}).aviso_validade_h == 4.0


@pytest.mark.parametrize("dados", [None, [], "texto", 5])
def test_conteudo_que_nao_e_dicionario(dados):
    with pytest.raises(ValueError):
        carregar_rotina(dados)


@pytest.mark.parametrize("validade", [0, -1, 49, True, "4", None])
def test_validade_do_aviso_invalida(validade):
    with pytest.raises(ValueError, match="aviso_validade_h"):
        carregar_rotina({"aviso_validade_h": validade, "blocos": []})


def test_blocos_precisa_ser_lista():
    with pytest.raises(ValueError, match="lista"):
        carregar_rotina({"blocos": {"dias": "seg"}})


@pytest.mark.parametrize("campo", ["dias", "inicio", "fim", "atividade"])
def test_campo_ausente_aponta_o_numero_do_bloco(campo):
    item = bloco("seg", "08:00", "09:00", "x")
    del item[campo]
    with pytest.raises(ValueError, match=rf"bloco 2: falta o campo '{campo}'"):
        carregar_rotina({"blocos": [bloco("seg", "06:00", "07:00", "y"), item]})


@pytest.mark.parametrize("nome", ["Faculdade", "se arrumar", "academia ", "aula_é", "", 5, None])
def test_nome_de_atividade_invalido(nome):
    with pytest.raises(ValueError, match="atividade"):
        montar(bloco("seg", "08:00", "09:00", nome))


def test_bloco_que_nao_e_dicionario_e_inicio_igual_ao_fim():
    with pytest.raises(ValueError, match="bloco 1"):
        carregar_rotina({"blocos": ["seg 8h"]})
    with pytest.raises(ValueError, match="iguais"):
        montar(bloco("seg", "08:00", "08:00", "x"))


def test_sobreposicao_e_recusada_mas_blocos_colados_nao():
    with pytest.raises(ValueError, match=r"sobrep.em na seg: a \(08:00-10:00\) e b \(09:00-11:00\)"):
        montar(bloco("seg", "08:00", "10:00", "a"), bloco("seg", "09:00", "11:00", "b"))
    montar(bloco("seg", "08:00", "10:00", "a"), bloco("seg", "10:00", "11:00", "b"))   # não levanta


def test_bloco_que_atravessa_a_meia_noite_vira_dois_pedacos():
    r = montar(bloco("sex", "22:00", "05:00", "dormir"))
    assert r.blocos == (ro.Bloco(4, 0 + 1320, 1440, "dormir"), ro.Bloco(5, 0, 300, "dormir"))
    # domingo para segunda dá a volta na semana
    assert montar(bloco("dom", "23:00", "01:00", "x")).blocos == (ro.Bloco(0, 0, 60, "x"), ro.Bloco(6, 1380, 1440, "x"))


def test_pedaco_da_madrugada_tambem_entra_na_checagem_de_sobreposicao():
    with pytest.raises(ValueError, match="sobrep"):
        montar(bloco("sex", "22:00", "05:00", "dormir"), bloco("sab", "03:00", "04:00", "outro"))


def test_inicio_nao_pode_ser_24_00_mas_o_fim_pode():
    with pytest.raises(ValueError, match="fora do intervalo"):
        montar(bloco("seg", "24:00", "02:00", "x"))
    montar(bloco("seg", "22:00", "24:00", "x"))   # não levanta


def test_fim_00_00_significa_meia_noite():
    assert montar(bloco("seg", "22:00", "00:00", "x")).blocos == (ro.Bloco(0, 1320, 1440, "x"),)
    assert montar(bloco("seg", "22:00", "24:00", "x")).blocos == (ro.Bloco(0, 1320, 1440, "x"),)


# ---------- período do dia e atividade na rotina ----------
@pytest.mark.parametrize("h,m,esperado", [
    (0, 0, "madrugada"), (4, 59, "madrugada"), (5, 0, "manha"), (11, 59, "manha"),
    (12, 0, "tarde"), (17, 59, "tarde"), (18, 0, "noite"), (23, 59, "noite"),
])
def test_periodo_do_dia(h, m, esperado):
    assert ro.periodo_do_dia(em(0, h, m)) == esperado


def test_inicio_do_bloco_e_inclusivo_e_o_fim_e_exclusivo(aula):
    assert ro.atividade_na_rotina(aula, em(0, 12, 59, 59)) is None
    assert ro.atividade_na_rotina(aula, em(0, 13, 0, 0)) == "se_arrumar"
    assert ro.atividade_na_rotina(aula, em(0, 13, 59, 59)) == "se_arrumar"
    assert ro.atividade_na_rotina(aula, em(0, 14, 0, 0)) == "faculdade"
    assert ro.atividade_na_rotina(aula, em(0, 17, 59, 59)) == "faculdade"
    assert ro.atividade_na_rotina(aula, em(0, 18, 0, 0)) is None


def test_fim_de_semana_sem_bloco_e_none(aula):
    assert ro.atividade_na_rotina(aula, em(5, 15)) is None   # sábado


def test_fuso_instante_com_fuso_e_convertido_para_utc_menos_3(aula):
    utc = timezone.utc
    assert ro.atividade_na_rotina(aula, datetime(2026, 11, 23, 16, 20, tzinfo=utc)) == "se_arrumar"   # 13:20 local
    assert ro.atividade_na_rotina(aula, datetime(2026, 11, 23, 15, 20, tzinfo=utc)) is None           # 12:20 local
    sabado_noite = montar(bloco("sab", "23:00", "24:00", "x"))
    # domingo 02:30 em UTC ainda é sábado 23:30 em Fortaleza
    assert ro.atividade_na_rotina(sabado_noite, datetime(2026, 11, 29, 2, 30, tzinfo=utc)) == "x"
    assert ro.periodo_do_dia(datetime(2026, 11, 23, 2, 0, tzinfo=utc)) == "noite"   # 23:00 do dia anterior


# ---------- próxima atividade ----------
def test_proxima_arredonda_minutos_para_cima(aula):
    assert ro.proxima_atividade(aula, em(0, 13, 35, 30)) == ("faculdade", 25)   # faltam 24,5 min
    assert ro.proxima_atividade(aula, em(0, 13, 59, 0)) == ("faculdade", 1)
    assert ro.proxima_atividade(aula, em(0, 13, 59, 59)) == ("faculdade", 1)


def test_proxima_e_sempre_depois_do_instante_atual(aula):
    # às 14:00:00 a faculdade já começou: a próxima é a de amanhã
    assert ro.proxima_atividade(aula, em(0, 14, 0, 0)) == ("se_arrumar", 23 * 60)
    assert ro.proxima_atividade(aula, em(0, 18, 30)) == ("se_arrumar", 18 * 60 + 30)


def test_proxima_pula_o_fim_de_semana(aula):
    assert ro.proxima_atividade(aula, em(4, 19, 0)) == ("se_arrumar", 66 * 60)   # sexta 19h -> segunda 13h


def test_proxima_sem_blocos_ou_fora_do_horizonte():
    assert ro.proxima_atividade(montar(), em(0, 10)) is None
    r = montar(bloco("seg", "08:00", "09:00", "x"))
    assert ro.proxima_atividade(r, em(0, 8, 30)) == ("x", 7 * 24 * 60 - 30)
    assert ro.proxima_atividade(r, em(0, 8, 30), horizonte_dias=6) is None


def test_proxima_nao_anuncia_a_continuacao_depois_da_meia_noite():
    r = montar(bloco("sex", "22:00", "05:00", "dormir"), bloco("sab", "08:00", "09:00", "academia"))
    # sexta 23:00: o 'início' de sábado 00:00 é a mesma noite de sono, não uma atividade nova
    assert ro.proxima_atividade(r, em(4, 23, 0)) == ("academia", 9 * 60)


def test_proxima_nao_anuncia_bloco_colado_da_mesma_atividade():
    r = montar(bloco("seg", "08:00", "10:00", "x"), bloco("seg", "10:00", "11:00", "x"), bloco("seg", "12:00", "13:00", "y"))
    assert ro.proxima_atividade(r, em(0, 8, 30)) == ("y", 210)


# ---------- atividade efetiva (aviso x rotina) ----------
def test_sem_avisos_vale_a_rotina_e_sem_rotina_e_livre(aula):
    assert ro.atividade_efetiva(aula, [], em(0, 15)) == ("faculdade", "rotina")
    assert ro.atividade_efetiva(aula, [], em(5, 15)) == ("livre", "livre")


def test_aviso_vale_ate_o_proximo_bloco_comecar(aula):
    avisos = [(ts(em(0, 11, 30)), "estudo")]
    assert ro.atividade_efetiva(aula, avisos, em(0, 12, 0)) == ("estudo", "aviso")
    assert ro.atividade_efetiva(aula, avisos, em(0, 12, 59, 59)) == ("estudo", "aviso")
    # às 13:00 começa "se_arrumar": a rotina volta, mesmo o aviso tendo só 1h30
    assert ro.atividade_efetiva(aula, avisos, em(0, 13, 0, 0)) == ("se_arrumar", "rotina")
    assert ro.atividade_efetiva(aula, avisos, em(0, 13, 10)) == ("se_arrumar", "rotina")


def test_aviso_dado_no_meio_de_um_bloco_vale_por_cima_dele(aula):
    avisos = [(ts(em(0, 15, 0)), "freela")]   # a faculdade começou às 14h, antes do aviso
    assert ro.atividade_efetiva(aula, avisos, em(0, 16, 30)) == ("freela", "aviso")


def test_aviso_expira_pela_idade_com_limite_inclusivo(aula):
    avisos = [(ts(em(5, 9, 0)), "estudo")]   # sábado 09:00, validade 4 h
    assert ro.atividade_efetiva(aula, avisos, em(5, 13, 0, 0)) == ("estudo", "aviso")
    assert ro.atividade_efetiva(aula, avisos, em(5, 13, 0, 1)) == ("livre", "livre")


def test_validade_menor_expira_antes():
    r = montar(bloco("seg", "18:00", "19:00", "x"), validade=1)
    avisos = [(ts(em(0, 10, 0)), "estudo")]
    assert ro.atividade_efetiva(r, avisos, em(0, 10, 59)) == ("estudo", "aviso")
    assert ro.atividade_efetiva(r, avisos, em(0, 11, 10)) == ("livre", "livre")


def test_aviso_do_futuro_e_ignorado(aula):
    avisos = [(ts(em(0, 16, 0)), "freela")]
    assert ro.atividade_efetiva(aula, avisos, em(0, 15, 0)) == ("faculdade", "rotina")


def test_o_aviso_mais_recente_vence_mesmo_fora_de_ordem(aula):
    avisos = [(ts(em(5, 10, 0)), "b"), (ts(em(5, 9, 0)), "a"), (ts(em(5, 11, 0)), "c")]
    assert ro.atividade_efetiva(aula, avisos, em(5, 11, 30)) == ("c", "aviso")


def test_aviso_dado_no_mesmo_instante_do_inicio_do_bloco_vale(aula):
    avisos = [(ts(em(0, 14, 0, 0)), "freela")]
    assert ro.atividade_efetiva(aula, avisos, em(0, 14, 30)) == ("freela", "aviso")


def test_aviso_atravessa_a_meia_noite_se_nenhum_bloco_comecou(aula):
    avisos = [(ts(em(4, 23, 0)), "editando_video")]   # sexta 23h
    assert ro.atividade_efetiva(aula, avisos, em(5, 1, 0)) == ("editando_video", "aviso")   # sábado 01h


def test_aviso_longo_atravessa_o_fim_de_semana_ate_o_bloco_de_segunda():
    r = montar(bloco("seg-sex", "13:00", "14:00", "se_arrumar"), validade=48)
    avisos = [(ts(em(6, 20, 0)), "editando_video")]   # domingo 20h
    assert ro.atividade_efetiva(r, avisos, em(7, 1, 0)) == ("editando_video", "aviso")          # segunda 01h
    assert ro.atividade_efetiva(r, avisos, em(7, 12, 59)) == ("editando_video", "aviso")        # 17h depois, ainda sem bloco
    assert ro.atividade_efetiva(r, avisos, em(7, 13, 0)) == ("se_arrumar", "rotina")            # começou outro bloco


def test_instante_com_fuso_tambem_funciona_em_atividade_efetiva(aula):
    utc = timezone.utc
    assert ro.atividade_efetiva(aula, [], datetime(2026, 11, 23, 18, 0, tzinfo=utc)) == ("faculdade", "rotina")   # 15:00 local


# ---------- contexto para o modelo ----------
def test_contexto_tem_os_campos_esperados(aula):
    ctx = ro.contexto_rotina(aula, [], em(0, 13, 20))
    assert ctx == {
        "dia_semana": "seg", "hora_local": "13:20", "periodo": "tarde",
        "atividade": "se_arrumar", "origem": "rotina",
        "proxima": "faculdade", "minutos_ate_proxima": 40,
    }


def test_contexto_sem_proxima_atividade():
    ctx = ro.contexto_rotina(montar(), [], em(5, 8, 5))
    assert ctx["proxima"] is None and ctx["minutos_ate_proxima"] is None
    assert ctx["atividade"] == "livre" and ctx["periodo"] == "manha" and ctx["dia_semana"] == "sab"


# ---------- o arquivo rotina.yaml de verdade ----------
@pytest.fixture(scope="module")
def real():
    return ro.ler_rotina("rotina.yaml")


@pytest.mark.parametrize("dt,atividade,proxima,minutos", [
    (em(0, 9), "trabalho", "almoco_livre", 120),
    (em(2, 10, 59), "trabalho", "almoco_livre", 1),
    (em(3, 9), "manha_livre", "almoco_livre", 120),      # quinta
    (em(0, 12), "almoco_livre", "se_arrumar", 60),
    (em(0, 13, 20), "se_arrumar", "faculdade", 40),
    (em(0, 15), "faculdade", "academia", 300),
    (em(0, 21), "academia", "jantar_dormir", 60),
    (em(4, 22, 30), "jantar_dormir", "dormir", 90),      # sexta 22:30 -> sábado 00:00
    (em(5, 0, 30), "dormir", "dormir", 23 * 60 + 30),    # sábado 00:30: o próximo 'dormir' é domingo 00:00
    (em(5, 15), "livre", "dormir", 9 * 60),              # sábado livre
    (em(6, 23, 0), "livre", "dormir", 60),               # domingo à noite não tem jantar_dormir
    (em(1, 2), "dormir", "trabalho", 6 * 60),            # terça 02:00 -> 08:00
])
def test_rotina_yaml_real(real, dt, atividade, proxima, minutos):
    assert ro.atividade_efetiva(real, [], dt)[0] == atividade
    assert ro.proxima_atividade(real, dt) == (proxima, minutos)


def test_rotina_yaml_real_aviso_de_freela_durante_o_dia(real):
    avisos = [(ts(em(1, 9, 0)), "freela")]   # terça 09:00, durante o trabalho
    assert ro.atividade_efetiva(real, avisos, em(1, 10, 0)) == ("freela", "aviso")
    assert ro.atividade_efetiva(real, avisos, em(1, 11, 0)) == ("almoco_livre", "rotina")   # 11h começa outro bloco


# ---------- ler arquivo ----------
def test_ler_rotina_erros_mencionam_o_arquivo(tmp_path):
    ruim = tmp_path / "r.yaml"
    ruim.write_text("blocos:\n  - {dias: seg, inicio: 13:30, fim: \"14:00\", atividade: x}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"r\.yaml: bloco 1: .*aspas"):
        ro.ler_rotina(str(ruim))
    quebrado = tmp_path / "q.yaml"
    quebrado.write_text("blocos: [\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"q\.yaml: YAML inv"):
        ro.ler_rotina(str(quebrado))
    with pytest.raises(FileNotFoundError):
        ro.ler_rotina(str(tmp_path / "nao_existe.yaml"))
