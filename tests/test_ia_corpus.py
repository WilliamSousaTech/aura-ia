"""Testes de ia/sequencia.py e ia/gerador_corpus.py (gramática, exemplos, divisão cronológica, relatos)."""
import copy
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from coleta import rotina as ro
from coleta.baixar_firebase import Leitura, escrever_csv
from ia import contexto as c
from ia import gerador_corpus as gc
from ia import sequencia as sq
from ia import texto as tx

RAIZ = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
ROTINA = ro.ler_rotina(str(RAIZ / "rotina.yaml"))
ATIVS = gc.atividades_do_modelo(ROTINA)
G = gc.carregar_gramatica(ATIVS)
T0 = int(datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc).timestamp())   # segunda 09:00 em Fortaleza


def leituras(horas=48, passo=60):
    import math
    out = []
    for i in range(horas * 3600 // passo):
        ts = T0 + i * passo
        out.append(Leitura(ts, 27 + 5 * math.sin(i / 200), 40 + 15 * math.sin(i / 90), int(2000 + 1500 * math.sin(i / 300))))
    return out


@pytest.fixture(scope="module")
def corpus():
    return gc.construir_corpus(leituras(), CFG, ROTINA, G, semente=7, n_treino=1500, n_validacao=300, n_teste=300,
                               n_cobertura=700)


# ------------------------------------------------------------------ sequencia
def test_sequencia_completa_formato():
    seq, ini = sq.sequencia_completa(("d_qua", "h10", "s_ok", "t_amena", "u_seca", "l_media"), ("oi",), "relato",
                                     "estudo", ("ok", "."))
    assert seq == ["<bos>", "d_qua", "h10", "s_ok", "t_amena", "u_seca", "l_media", "<usuario>", "oi", "<intencao>",
                   "i_relato", "<atividade>", "a_estudo", "<ficha>", "<resposta>", "ok", ".", "<eos>"]
    assert seq[ini] == "i_relato" and seq[ini - 1] == "<intencao>"


def test_sequencia_longa_demais_e_recusada():
    with pytest.raises(ValueError):
        sq.sequencia_completa(("a",) * 6, (), "relato", "estudo", ("x",) * (sq.MAX_RESPOSTA + 1))


# ------------------------------------------------------------------ gramática
def test_gramatica_real_e_valida_e_cobre_todas_as_atividades():
    for slug in ATIVS:
        grupo = G["resposta"]["grupo"][slug]
        assert slug in G["resposta"]["esta"] and (grupo in G["resposta"]["fecho"] or grupo == "periodo")


@pytest.mark.parametrize("quebrar, trecho", [
    (lambda g: g["usuario"].pop("umidade"), "usuario.umidade"),
    (lambda g: g["usuario"]["relato_padroes"].append("sem marcador"), "padrão de relato"),
    (lambda g: g["usuario"]["relato_atividades"].update({"inexistente": ["x"]}), "não existe na rotina"),
    (lambda g: g["resposta"]["esta"].pop("estudo"), "resposta.esta.estudo"),
    (lambda g: g["resposta"]["grupo"].update({"estudo": "grupo_que_nao_existe"}), "fecho que não existe"),
    (lambda g: g["resposta"]["umid_numero"].append("sem marcador"), "<umid>"),
    (lambda g: g["resposta"]["temp_numero"].append("sem marcador"), "<temp>"),
    (lambda g: g["resposta"]["resumo"].append("sem partes"), "{partes}"),
    (lambda g: g["resposta"]["partes_umid"].pop("seca"), "partes_umid"),
    (lambda g: g["resposta"]["acao"].update({"agua": []}), "acao.agua"),
    (lambda g: g["resposta"].pop("desconhecida"), "desconhecida"),
])
def test_gramatica_invalida_diz_o_que_falta(quebrar, trecho):
    g = copy.deepcopy(G)
    quebrar(g)
    with pytest.raises(ValueError, match=trecho.replace("{", r"\{").replace("}", r"\}") if "{" in trecho else trecho):
        gc.validar_gramatica(g, ATIVS)


def test_gramatica_que_nao_e_dicionario():
    with pytest.raises(ValueError):
        gc.validar_gramatica([], ATIVS)


# ------------------------------------------------------------------ frases
def _ex(intencao, ctx, atividade="faculdade", semente=1):
    return gc.gerar_exemplo(random.Random(semente), G, ctx, atividade, ["estudo", "faculdade"], "real", 0, intencao)


CTX_OK = c.construir(2, 10, 10, 32.0, 25.0, 1000, CFG)       # muito quente, seca, luz baixa
CTX_ND = c.construir(2, 10, None, None, None, None, CFG)


@pytest.mark.parametrize("intencao", c.INTENCOES)
def test_toda_intencao_gera_exemplo_valido(intencao):
    for s in range(30):
        e = _ex(intencao, CTX_OK, semente=s)
        seq, ini = e.sequencia()
        assert len(seq) <= sq.BLOCK_SIZE and e.intencao == intencao and len(e.resposta) >= 2


def test_pergunta_de_umidade_usa_marcador_e_conselho_de_agua():
    textos = {tx.juntar_resposta(_ex("umidade", CTX_OK, semente=s).resposta) for s in range(40)}
    assert all("<umid>" in t and ("água" in t or "hidrat" in t) for t in textos)
    assert len(textos) > 3          # há variação de frase


def test_pergunta_de_luz_nao_usa_numero():
    for s in range(20):
        assert not tx.marcadores_em(tx.juntar_resposta(_ex("luz", CTX_OK, semente=s).resposta))


@pytest.mark.parametrize("intencao", ["umidade", "temperatura", "luz", "ambiente", "conselho", "relato", "saudacao"])
def test_sem_leitura_nunca_tem_numero_nem_faixa(intencao):
    for s in range(30):
        resp = tx.juntar_resposta(_ex(intencao, CTX_ND, semente=s).resposta)
        assert not tx.marcadores_em(resp)
        assert "leitura" in resp.lower() or "sensor" in resp.lower()


def test_leitura_velha_avisa_a_idade():
    ctx = c.construir(2, 10, 600, 28.0, 45.0, 2000, CFG)
    textos = [tx.juntar_resposta(_ex("umidade", ctx, semente=s).resposta) for s in range(20)]
    assert all(("alguns minutos" in t) or ("não é de agora" in t) for t in textos)


def test_variavel_com_falha_diz_que_nao_conseguiu_ler():
    ctx = c.construir(2, 10, 10, None, 45.0, 2000, CFG)
    assert "Não consegui ler a temperatura" in tx.juntar_resposta(_ex("temperatura", ctx).resposta)


def test_conselho_de_ambiente_confortavel_diz_que_esta_tudo_certo():
    ctx = c.construir(2, 10, 10, 24.0, 45.0, 2000, CFG)
    texto = tx.juntar_resposta(_ex("ambiente", ctx).resposta)
    assert any(f in texto for f in ("tudo certo", "ajustar", "ótimo assim", "em ordem"))


def test_saudacao_segue_a_hora():
    manha = tx.juntar_resposta(_ex("saudacao", c.construir(2, 9, 0, 25, 40, 2000, CFG)).resposta)
    noite = tx.juntar_resposta(_ex("saudacao", c.construir(2, 21, 0, 25, 40, 2000, CFG)).resposta)
    assert "dia" in manha.split("!")[0] and "noite" in noite.split("!")[0]


def test_relato_menciona_a_atividade_dita():
    e = gc.gerar_exemplo(random.Random(3), G, CTX_OK, "faculdade", ["estudo"], "relato", 0, "relato", "estudo")
    assert e.atividade == "estudo" and "estudando" in tx.juntar_resposta(e.resposta)
    palavras = {w for f in G["usuario"]["relato_atividades"]["estudo"] for w in f.split()}
    assert palavras & set(e.usuario)


def test_intencao_invalida():
    with pytest.raises(ValueError):
        gc.compor_resposta(random.Random(1), G, "xyz", CTX_OK, "estudo")


def test_gramatica_so_com_frases_longas_demais_e_recusada():
    g = copy.deepcopy(G)
    g["resposta"]["desconhecida"] = [" ".join(["palavra"] * 80)]
    with pytest.raises(ValueError, match="encurte"):
        gc.gerar_exemplo(random.Random(1), g, CTX_OK, "estudo", ["estudo"], "real", 0, "desconhecida")


# ------------------------------------------------------------------ corpus
def test_corpus_tem_as_tres_partes_e_tamanhos(corpus):
    assert set(corpus) == {"treino", "validacao", "teste"}
    assert len(corpus["treino"]) == 1500 + 700 and len(corpus["validacao"]) == 300 and len(corpus["teste"]) == 300


def test_divisao_e_cronologica(corpus):
    ts = {p: [e.ts for e in corpus[p] if e.origem == "real"] for p in gc.PARTES}
    assert max(ts["treino"]) < min(ts["validacao"]) <= max(ts["validacao"]) < min(ts["teste"])


def test_cobertura_so_no_treino_e_cobre_semana_toda(corpus):
    assert all(e.origem != "cobertura" for e in corpus["validacao"] + corpus["teste"])
    assert sum(e.origem == "cobertura" for e in corpus["treino"]) == 700
    assert all(e.ts is None for e in corpus["treino"] if e.origem == "cobertura")
    vistos = {e.contexto[0] for e in corpus["treino"]}
    assert vistos == set(c.DIA_TOKENS)
    assert {e.contexto[1] for e in corpus["treino"]} == set(c.HORA_TOKENS)


def test_corpus_e_deterministico_e_muda_com_a_semente():
    a = gc.construir_corpus(leituras(), CFG, ROTINA, G, semente=1, n_treino=50, n_validacao=20, n_teste=20, n_cobertura=10)
    b = gc.construir_corpus(leituras(), CFG, ROTINA, G, semente=1, n_treino=50, n_validacao=20, n_teste=20, n_cobertura=10)
    d = gc.construir_corpus(leituras(), CFG, ROTINA, G, semente=2, n_treino=50, n_validacao=20, n_teste=20, n_cobertura=10)
    assert a == b and a != d


def test_toda_sequencia_cabe_no_modelo(corpus):
    maior = 0
    for exemplos in corpus.values():
        for e in exemplos:
            seq, _ = e.sequencia()
            maior = max(maior, len(seq))
    assert maior <= sq.BLOCK_SIZE


def test_marcador_so_aparece_quando_ha_valor_no_contexto(corpus):
    for exemplos in corpus.values():
        for e in exemplos:
            marcadores = set(m for m in e.resposta if m in c.MARCADORES)
            if c.MARCADOR_TEMP in marcadores:
                assert e.contexto[5] != "t_nd" and e.contexto[4] != "s_nd"
            if c.MARCADOR_UMID in marcadores:
                assert e.contexto[6] != "u_nd" and e.contexto[4] != "s_nd"


def test_parte_dos_exemplos_simula_sensor_sem_leitura_e_velho(corpus):
    sensores = [e.contexto[4] for e in corpus["teste"]]
    assert 0.02 < sensores.count("s_nd") / len(sensores) < 0.16
    assert 0.01 < sensores.count("s_velha") / len(sensores) < 0.12


def test_rotulo_de_atividade_segue_a_rotina_quando_nao_e_relato(corpus):
    for e in corpus["teste"]:
        if e.intencao == "relato" or e.origem != "real" or e.contexto[3] != "r_nenhum":
            continue                       # com aviso (real ou simulado) a atividade é a avisada
        dt = datetime.fromtimestamp(e.ts, tz=ro.FUSO_LOCAL)
        assert e.atividade == ro.atividade_efetiva(ROTINA, (), dt)[0]


def test_relato_tem_atividade_que_a_pessoa_disse(corpus):
    formas = G["usuario"]["relato_atividades"]
    n = 0
    for e in corpus["treino"]:
        if e.intencao == "relato":
            n += 1
            assert e.atividade in formas
            palavras = {w for f in formas[e.atividade] for w in f.split()}
            assert palavras & set(e.usuario)
    assert n > 100


def test_todas_as_intencoes_aparecem_no_treino(corpus):
    assert {e.intencao for e in corpus["treino"]} == set(c.INTENCOES)


def test_relatos_reais_entram_na_parte_do_tempo_deles():
    rel = [(T0 + 3600, "academia"), (T0 + 47 * 3600, "estudo"), (T0 + 10, "atividade_inexistente")]
    corp = gc.construir_corpus(leituras(), CFG, ROTINA, G, rel, n_treino=20, n_validacao=20, n_teste=20, n_cobertura=5)
    ex = {p: [e for e in corp[p] if e.origem == "relato"] for p in gc.PARTES}
    assert [e.atividade for e in ex["treino"]] == ["academia"] * 3
    assert [e.atividade for e in ex["teste"]] == ["estudo"] * 3
    assert ex["validacao"] == []
    assert all(e.intencao == "relato" and e.contexto[4] == "s_ok" for e in ex["treino"] + ex["teste"])


def test_relato_sem_leitura_proxima_fica_sem_sensor():
    rel = [(T0 + 400 * 3600, "estudo")]           # muito depois da última leitura
    corp = gc.construir_corpus(leituras(), CFG, ROTINA, G, rel, n_treino=20, n_validacao=20, n_teste=20, n_cobertura=5)
    relatos = [e for e in corp["teste"] if e.origem == "relato"]
    assert len(relatos) == 3 and all(e.contexto[4] == "s_nd" for e in relatos)


def test_relato_muda_a_atividade_dos_exemplos_seguintes():
    # aviso "academia" na segunda 09:00 local: vale por 4 h, até um bloco começar; às 10h não começou nada novo
    rel = [(T0, "academia")]
    corp = gc.construir_corpus(leituras(), CFG, ROTINA, G, rel, n_treino=2000, n_validacao=20, n_teste=20, n_cobertura=0)
    depois = [e for e in corp["treino"] if e.origem == "real" and e.intencao != "relato"
              and T0 <= e.ts < T0 + 3600]
    assert depois and all(e.atividade == "academia" for e in depois)


def test_poucas_leituras_e_recusado():
    with pytest.raises(ValueError, match="poucas leituras"):
        gc.construir_corpus(leituras(horas=1)[:50], CFG, ROTINA, G)


def test_buraco_grande_deixa_uma_parte_vazia_e_e_recusado():
    base = leituras(horas=3)
    sozinha = [Leitura(T0 + 30 * 24 * 3600, 25, 40, 2000)]
    # 3 horas de dados concentrados no começo e 1 leitura no fim: validação e teste ficam sem leituras
    with pytest.raises(ValueError, match="parte"):
        gc.construir_corpus(base + sozinha, CFG, ROTINA, G, minimo_por_parte=5)


@pytest.mark.parametrize("fracoes", [(0.0, 0.5), (0.9, 0.2), (0.5, 0.5), (-0.1, 0.3)])
def test_fracoes_invalidas(fracoes):
    with pytest.raises(ValueError, match="frações"):
        gc.construir_corpus(leituras(), CFG, ROTINA, G, fracoes=fracoes)


def test_palavras_do_corpus_so_do_conjunto_dado(corpus):
    u, r = gc.palavras_do_corpus(corpus["treino"][:5])
    assert u and r and all(isinstance(p, str) for p in u | r)


def test_estatisticas_somam_o_total(corpus):
    est = gc.estatisticas(corpus)
    for parte, dados in est.items():
        assert sum(dados["por_intencao"].values()) == dados["exemplos"] == len(corpus[parte])


# ------------------------------------------------------------------ arquivos e linha de comando
def test_ler_relatos_csv(tmp_path):
    arq = tmp_path / "a.csv"
    arq.write_text("ts_utc,atividade\n1700000100,estudo\nxx,estudo\n1700000200,naoexiste\n1700000300,academia\n,\n",
                   encoding="utf-8")
    assert gc.ler_relatos_csv(arq, ATIVS) == [(1700000100, "estudo"), (1700000300, "academia")]
    assert gc.ler_relatos_csv(tmp_path / "nao_existe.csv", ATIVS) == []


def test_linha_de_comando_mostra_e_salva(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(RAIZ)
    csv_leituras = tmp_path / "l.csv"
    escrever_csv(str(csv_leituras), leituras())
    saida = tmp_path / "x" / "corpus.jsonl"
    assert gc.main(["--csv", str(csv_leituras), "--relatos", str(tmp_path / "nao.csv"), "--amostras", "2",
                    "--saida", str(saida)]) == 0
    out = capsys.readouterr().out
    assert "resposta:" in out and "Salvo em" in out
    linhas = [json.loads(x) for x in saida.read_text(encoding="utf-8").splitlines()]
    assert {l["parte"] for l in linhas} == set(gc.PARTES) and "resposta" in linhas[0]


def test_linha_de_comando_com_poucos_dados_da_erro_claro(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(RAIZ)
    csv_leituras = tmp_path / "l.csv"
    escrever_csv(str(csv_leituras), leituras(horas=1)[:20])
    assert gc.main(["--csv", str(csv_leituras), "--relatos", str(tmp_path / "nao.csv")]) == 1
    assert "poucas leituras" in capsys.readouterr().err



def test_aviso_simulado_vira_a_atividade_e_aparece_no_contexto(corpus):
    com_aviso = [e for e in corpus["treino"] if e.contexto[3] != "r_nenhum" and e.intencao != "relato"]
    assert len(com_aviso) > 0.15 * len(corpus["treino"])
    assert all(e.contexto[3] == f"r_{e.atividade}" for e in com_aviso)


def test_rotina_com_aviso_fala_do_aviso_e_nao_da_rotina():
    ctx = c.construir(3, 18, 10, 30, 40, 2000, CFG, aviso="compromisso", prox="academia", prox_min=60)
    for s in range(20):
        t = tx.juntar_resposta(_ex("rotina", ctx, semente=s, atividade="compromisso").resposta)
        assert "compromisso" in t and "rotina cadastrada" not in t


def test_agenda_usa_a_proxima_atividade():
    ctx = c.construir(3, 18, 10, 30, 40, 2000, CFG, prox="academia", prox_min=60)
    for s in range(20):
        t = tx.juntar_resposta(_ex("agenda", ctx, semente=s).resposta)
        assert "<prox>" in t and "<tempo>" in t


def test_outro_momento_diz_que_so_tem_a_leitura_de_agora():
    for s in range(20):
        t = tx.juntar_resposta(_ex("outro_momento", CTX_OK, semente=s).resposta).lower()
        assert "agora" in t or "atual" in t or "momento" in t


def test_na_faculdade_a_dica_e_ar_condicionado():
    quente = c.construir(2, 15, 10, 36, 25, 2000, CFG)
    for s in range(20):
        t = tx.juntar_resposta(_ex("temperatura", quente, semente=s, atividade="faculdade").resposta)
        assert "ventilador" not in t and "janela" not in t


def test_fecho_da_noite_nao_deseja_bom_dia():
    noite = c.construir(3, 21, 10, 28, 40, 2000, CFG)
    for s in range(20):
        t = tx.juntar_resposta(_ex("rotina", noite, semente=s, atividade="livre").resposta)
        assert "dia!" not in t and "manhã" not in t and "tarde!" not in t


def test_perguntas_fora_do_assunto_do_teste_nunca_aparecem_no_treino(corpus):
    vistas = {" ".join(e.usuario) for e in corpus["treino"]}
    for frase in G["usuario"]["desconhecida_teste"]:
        assert " ".join(tx.tokens_usuario(frase)) not in vistas
    no_teste = [e for e in corpus["teste"] if e.intencao == "desconhecida"]
    assert no_teste and all(" ".join(e.usuario).replace(" ?", "").split(" ", 1)[-1] for e in no_teste)


def test_desconhecida_teste_repetida_no_treino_e_recusada():
    g = copy.deepcopy(G)
    g["usuario"]["desconhecida_teste"].append(g["usuario"]["desconhecida"][0])
    with pytest.raises(ValueError, match="desconhecida_teste"):
        gc.validar_gramatica(g, ATIVS)


def test_mascara_de_desconhecidas_so_troca_palavras_de_assunto():
    rng = random.Random(0)
    fala = ["o", "que", "e", "redes", "neurais", "?"]
    vistas = [gc.mascarar_desconhecidas(rng, fala, "desconhecida") for _ in range(200)]
    assert all(v[:3] == ["o", "que", "e"] and v[-1] == "?" for v in vistas)
    assert 0.4 < sum(tx.DESCONHECIDA in v for v in vistas) / 200 < 0.8
    assert all(gc.mascarar_desconhecidas(rng, ["estou", "estudando"], "relato") == ["estou", "estudando"] for _ in range(100))
    comuns = [gc.mascarar_desconhecidas(rng, ["como", "esta", "a", "umidade"], "umidade") for _ in range(500)]
    assert all(v.count(tx.DESCONHECIDA) <= 1 for v in comuns)
    assert 0.02 < sum(tx.DESCONHECIDA in v for v in comuns) / 500 < 0.15


def test_unk_aparece_so_no_treino(corpus):
    assert any(tx.DESCONHECIDA in e.usuario for e in corpus["treino"] if e.intencao == "desconhecida")
    assert all(tx.DESCONHECIDA not in e.usuario for e in corpus["validacao"] + corpus["teste"])


def test_relato_depois_de_aviso_quase_sempre_muda_de_atividade():
    ctx = c.construir(3, 18, 10, 30, 40, 2000, CFG, aviso="estudo")
    rotulos = [gc.gerar_exemplo(random.Random(s), G, ctx, "estudo", ["estudo", "faculdade", "academia"], "real", 0,
                                "relato").atividade for s in range(200)]
    assert sum(a != "estudo" for a in rotulos) / 200 > 0.75



@pytest.mark.parametrize("intencao", ["plano", "ensinar", "semana", "perguntar_fato"])
def test_frases_de_memoria_tem_ficha_coerente(intencao):
    rng = random.Random(5)
    for _ in range(60):
        fala, ficha = gc.compor_memoria(rng, G, intencao, "treino")
        assert len(fala) <= tx.MAX_TOKENS_USUARIO + 1 and len(ficha) <= c.MAX_FICHA
        assert all(t in c.FICHA_TOKENS for t in ficha)
        for t in ficha:
            if t in c.COPIAS:
                assert c.COPIAS.index(t) < len(fala)                  # todo ponteiro aponta para uma palavra real
        if intencao in ("plano",):
            assert "f_oque" in ficha and any(t.startswith("f_dia_") for t in ficha)
        if intencao == "ensinar":
            assert "f_materia" in ficha


def test_nomes_do_teste_nunca_aparecem_no_treino():
    rng = random.Random(1)
    vistas = set()
    for _ in range(400):
        for it in ("plano", "ensinar", "perguntar_fato"):
            vistas |= set(gc.compor_memoria(rng, G, it, "treino")[0])
    for chave in ("oque_teste", "materias_teste", "professores_teste"):
        for nome in G["memoria"][chave]:
            assert not set(tx.tokens_usuario(nome)) - tx.PALAVRAS_VAZIAS <= vistas


def test_ponteiro_copia_a_palavra_certa_sem_mascara():
    rng = random.Random(9)
    for _ in range(80):
        fala, ficha = gc.compor_memoria(rng, G, "ensinar", "teste")      # teste: sem <unk>
        i = ficha.index("f_materia")
        copiadas = []
        for t in ficha[i + 1:]:
            if t not in c.COPIAS:
                break
            copiadas.append(fala[c.COPIAS.index(t)])
        assert " ".join(copiadas) in [" ".join(tx.tokens_usuario(m)) for m in G["memoria"]["materias_teste"]]
