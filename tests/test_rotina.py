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
