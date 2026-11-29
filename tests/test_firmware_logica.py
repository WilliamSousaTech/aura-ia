"""Compila e roda o teste em C++ das funções puras do firmware (firmware/coletor_wifi/logica.h).

Precisa de g++ (ou c++) no PC. Sem compilador, o teste é pulado em vez de falhar.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
COMPILADOR = shutil.which("g++") or shutil.which("c++")


@pytest.mark.skipif(COMPILADOR is None, reason="sem g++/c++ neste computador")
def test_logica_do_firmware_compila_e_passa(tmp_path):
    exe = tmp_path / "teste_logica"
    compilar = subprocess.run(
        [COMPILADOR, "-std=c++11", "-Wall", "-Wextra", "-Werror",
         f"-I{RAIZ / 'firmware' / 'coletor_wifi'}",
         str(RAIZ / "tests" / "native" / "teste_logica.cpp"), "-o", str(exe)],
        capture_output=True, text=True,
    )
    assert compilar.returncode == 0, compilar.stderr

    rodar = subprocess.run([str(exe)], capture_output=True, text=True)
    assert rodar.returncode == 0, rodar.stdout + rodar.stderr
    assert "TUDO OK" in rodar.stdout
