"""Testes da engenharia de dados (RAW -> PROCESSED -> CURATED), do MLflow opcional e dos experimentos."""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pytest

from coleta import preparar as pr
from coleta.baixar_firebase import Leitura, escrever_csv, ler_csv
from ia import gerador_corpus as gc
from ia.rastreio import Rastreio

RAIZ = Path(__file__).resolve().parents[1]
T0 = int(datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc).timestamp())


def leituras(n=600):
    return [Leitura(T0 + i * 60, 27 + 4 * math.sin(i / 50), 45 + 10 * math.sin(i / 30), 2000) for i in range(n)]


def raw_com_problemas(pasta: Path, com_buraco: bool = True) -> Path:
    pasta.mkdir(parents=True, exist_ok=True)
    escrever_csv(str(pasta / "leituras.csv"), leituras())
    with open(pasta / "leituras.csv", "a", encoding="utf-8") as f:
        f.write(f"{T0},x,27.0,45.0,2000\n")                       # duplicada
        f.write(f"{T0 + 600 * 60},x,99.0,45.0,2000\n")            # temperatura impossível
        f.write(f"{T0 + 601 * 60},x,abc,45.0,2000\n")             # não numérica
        f.write(f"{T0 + 602 * 60},x,nan,45.0,2000\n")             # NaN
        if com_buraco:
            f.write(f"{T0 + 700 * 60},x,27.0,45.0,2000\n")        # depois de um buraco de ~97 min
    (pasta / "atividades.csv").write_text(f"ts_utc,atividade\n{T0 + 100},estudo\n{T0 + 100},estudo\n"
                                          f"{T0 + 200},atividade_inventada\n", encoding="utf-8")
    return pasta


def test_validacao_separa_o_que_e_aproveitavel(tmp_path):
    raw = raw_com_problemas(tmp_path / "raw")
    limpas, q = pr.validar_leituras(raw / "leituras.csv")
    assert q["esquema_ok"] and q["linhas_brutas"] == 605 and q["linhas_limpas"] == 601 == len(limpas)
    assert (q["duplicadas"], q["fora_de_faixa"], q["invalidas"], q["nao_numericas"]) == (1, 1, 1, 1)
    assert q["buracos"] == 1 and q["maior_buraco_s"] >= 90 * 60
    assert [x.ts for x in limpas] == sorted({x.ts for x in limpas})


def test_esquema_errado_para_tudo(tmp_path):
    (tmp_path / "leituras.csv").write_text("ts,temp\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="esquema"):
        pr.validar_leituras(tmp_path / "leituras.csv")


def test_relatos_invalidos_e_duplicados_saem(tmp_path):
    raw = raw_com_problemas(tmp_path / "raw")
    relatos, q = pr.validar_atividades(raw / "atividades.csv", ("estudo", "academia"))
    assert relatos == [(T0 + 100, "estudo")] and q["duplicadas"] == 1 and q["desconhecidas"] == 1


def test_preparar_gera_as_tres_camadas_sem_tocar_no_raw(tmp_path, monkeypatch):
    monkeypatch.chdir(RAIZ)
    raw = raw_com_problemas(tmp_path / "raw", com_buraco=False)
    antes = pr.sha256(raw / "leituras.csv")
    m = pr.preparar(raw, tmp_path / "processed", tmp_path / "curated",
                    {"n_treino": 300, "n_validacao": 60, "n_teste": 60, "n_cobertura": 100}, log=lambda s: None)
    assert pr.sha256(raw / "leituras.csv") == antes                           # RAW é imutável
    assert len(ler_csv(str(tmp_path / "processed" / "leituras.csv"))) == 600
    assert json.loads((tmp_path / "processed" / "qualidade.json").read_text(encoding="utf-8"))["leituras"]["fora_de_faixa"] == 1
    partes = {p: gc.ler_jsonl(tmp_path / "curated" / f"{p}.jsonl") for p in gc.PARTES}
    assert len(partes["treino"]) >= 400 and [len(partes[p]) for p in ("validacao", "teste")] == [60, 60]
    salvo = json.loads((tmp_path / "curated" / "manifest.json").read_text(encoding="utf-8"))
    assert salvo == m and m["raw"]["leituras.csv"]["sha256"] == antes
    assert set(m["cinco_vs"]) == {"volume", "velocidade", "variedade", "veracidade", "valor"}
    # split cronológico: nada do teste é mais antigo que o treino real
    reais = [e.ts for e in partes["treino"] if e.ts is not None]
    assert max(reais) <= min(e.ts for e in partes["teste"])


def test_jsonl_ida_e_volta(tmp_path):
    e = gc.Exemplo(10, ("d_qua",), ("oi",), "saudacao", "estudo", ("ola", "!"), "real")
    gc.salvar_jsonl([e], tmp_path / "x.jsonl")
    assert gc.ler_jsonl(tmp_path / "x.jsonl") == [e]
    (tmp_path / "ruim.jsonl").write_text('{"ts": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="linha 1"):
        gc.ler_jsonl(tmp_path / "ruim.jsonl")


def test_rastreio_desligado_nao_faz_nada(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with Rastreio("x", {"lr": 1}) as r:
        r.metricas({"perda": 1.0, "texto": "ignorado"}, 1)
        r.artefatos([tmp_path / "nao_existe.txt"])
    assert not r.ativo and r.run_id is None and not (tmp_path / "mlflow.db").exists()


def test_rastreio_ligado_registra_no_mlflow(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'm.db'}"
    (tmp_path / "a.txt").write_text("oi", encoding="utf-8")
    with Rastreio("teste", {"lr": 0.003}, uri=uri, ligado=True) as r:
        r.metricas({"perda_validacao": 0.5, "flag": True}, 1)
        r.artefatos([tmp_path / "a.txt"])
    run = mlflow.tracking.MlflowClient(uri).get_run(r.run_id)
    assert run.data.params["lr"] == "0.003" and run.data.metrics == {"perda_validacao": 0.5}


def test_experimentos_escolhem_pela_validacao_e_geram_evidencias(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    from ia import experimentos as ex
    monkeypatch.chdir(RAIZ)
    pr.preparar(raw_com_problemas(tmp_path / "raw", com_buraco=False), tmp_path / "processed", tmp_path / "curated",
                {"n_treino": 300, "n_validacao": 60, "n_teste": 60, "n_cobertura": 100}, log=lambda s: None)
    rel = ex.rodar(tmp_path / "curated", tmp_path / "modelo", tmp_path / "reports",
                   {"passos": 30, "lote": 16, "n_embd": 16, "n_layer": 1, "n_head": 2,
                    "experimentos": [{"nome": "a", "lr": 0.01}, {"nome": "b", "lr": 0.001}]}, log=lambda s: None)
    comparados = rel["experimento"]["comparados"]
    assert len(comparados) == 2
    assert rel["experimento"]["nome"] == min(comparados, key=lambda x: x["melhor_perda_validacao"])["nome"]
    assert {p.name for p in (tmp_path / "reports").iterdir()} == {"curvas.png", "experimentos.md", "erros.md",
                                                                  "metricas.json"}
    assert (tmp_path / "modelo" / "pesos.npz").exists()
    texto = (tmp_path / "reports" / "experimentos.md").read_text(encoding="utf-8")
    assert "Hipótese" in texto and "teste reservado" in texto and "✅" in texto


def test_conversas_confirmadas_viram_exemplos_de_treino(tmp_path, monkeypatch):
    monkeypatch.chdir(RAIZ)
    raw = raw_com_problemas(tmp_path / "raw", com_buraco=False)
    linhas = [{"fala": "mais tarde vou para a Igreja", "tipo": "eventos", "ficha": ["f_dia_hoje", "f_oque", "<c5>"],
               "ts": T0 + 300},
              {"fala": "oi", "tipo": "eventos", "ficha": ["f_oque", "<c7>"]},           # ponteiro fora da frase
              {"fala": "x", "tipo": "senhas", "ficha": ["f_rep"]}]
    (raw / "conversas.jsonl").write_text("\n".join(json.dumps(x) for x in linhas) + "\nlixo\n", encoding="utf-8")
    m = pr.preparar(raw, tmp_path / "processed", tmp_path / "curated",
                    {"n_treino": 300, "n_validacao": 60, "n_teste": 60, "n_cobertura": 100}, log=lambda s: None)
    assert m["qualidade_conversas"] == {"linhas_brutas": 4, "invalidas": 3, "linhas_limpas": 1}
    treino = gc.ler_jsonl(tmp_path / "curated" / "treino.jsonl")
    reais = [e for e in treino if e.origem == "conversa"]
    assert len(reais) == 3 and reais[0].intencao == "plano" and reais[0].ficha == ("f_dia_hoje", "f_oque", "<c5>")
    assert reais[0].usuario == ("mais", "tarde", "vou", "para", "a", "igreja")


def test_exportar_mlflow_gera_csv_e_json(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    from ia import exportar_mlflow as ex
    uri = f"sqlite:///{tmp_path / 'm.db'}"
    monkeypatch.chdir(tmp_path)
    for nome, lr, val in (("lr_1e-2", 0.01, 0.2), ("lr_3e-3", 0.003, 0.1)):
        with Rastreio(nome, {"lr": lr, "passos": 10}, uri=uri, ligado=True) as r:
            r.metricas({"perda_validacao": val + 0.1}, 1)
            r.metricas({"perda_validacao": val, "melhor_perda_validacao": val}, 2)
    assert ex.exportar(uri, tmp_path / "reports") == 2
    dados = json.loads((tmp_path / "reports" / "mlflow_runs.json").read_text(encoding="utf-8"))
    assert [r["nome"] for r in dados["runs"]] == ["lr_1e-2", "lr_3e-3"]
    assert dados["runs"][1]["curva_validacao"] == [{"passo": 1, "valor": 0.2}, {"passo": 2, "valor": 0.1}]
    linhas = (tmp_path / "reports" / "mlflow_runs.csv").read_text(encoding="utf-8").splitlines()
    assert linhas[0].startswith("nome,run_id") and len(linhas) == 3
    with pytest.raises(ValueError, match="não encontrado"):
        ex.exportar(f"sqlite:///{tmp_path / 'vazio.db'}", tmp_path / "r2")


def test_conversa_confirmada_com_lixo_nao_vira_treino():
    """Confirmações erradas (o que = "hoje") voltariam ao treino com peso 3 e ensinariam o erro."""
    boa = {"tipo": "eventos", "fala": "hoje a tarde vou na igreja", "ficha": ["f_dia_hoje", "f_per_tarde", "f_oque", "<c5>"]}
    lixo = {"tipo": "eventos", "fala": "Fale a rotina de hoje", "ficha": ["f_dia_hoje", "f_oque", "<c4>"]}
    sem_o_que = {"tipo": "eventos", "fala": "hoje a tarde", "ficha": ["f_dia_hoje", "f_per_tarde"]}
    assert gc.conversa_valida(boa) and not gc.conversa_valida(lixo) and not gc.conversa_valida(sem_o_que)
