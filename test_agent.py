import os
import subprocess
import sys
import tempfile
from pathlib import Path

AGENT_DIR = str(Path(__file__).resolve().parent)


def load_env_file(env_path: Path) -> None:
    if not env_path.is_file():
        print(f"[AVISO] .env não encontrado em: {env_path}")
        return
    print(f"[OK] A carregar .env de: {env_path}")
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ[key] = value


def run_in_new_process(code: str, storage_dir: str, session_id: str) -> subprocess.CompletedProcess:
    # Executa cada cenário num processo separado para validar persistência em disco
    env = os.environ.copy()
    env["AGENT_STORAGE_DIR"] = storage_dir
    env["AGENT_SESSION_ID"] = session_id
    full_code = f"import sys; sys.path.insert(0, {AGENT_DIR!r})\n{code}"
    proc = subprocess.run(
        [sys.executable, "-c", full_code],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print("STDOUT:", proc.stdout)
        print("STDERR:", proc.stderr)
        proc.check_returncode()
    return proc


def main() -> None:
    here = Path(__file__).resolve().parent
    load_env_file(here.parent / ".env")
    load_env_file(here / ".env")
    print("OLLAMA_BASE_URL:", repr(os.environ.get("OLLAMA_BASE_URL")))
    print("OLLAMA_MODEL:", repr(os.environ.get("OLLAMA_MODEL")))

    with tempfile.TemporaryDirectory() as tmp_root:
        root = Path(tmp_root)
        docs_dir = root / "docs"
        (docs_dir / "sub").mkdir(parents=True)
        (docs_dir / "nota1.txt").write_text("O projeto secreto chama-se Aurora.", encoding="utf-8")
        (docs_dir / "sub" / "nota2.TXT").write_text("A senha do laboratório é 4299.", encoding="utf-8")

        empty_dir = root / "empty_docs"
        empty_dir.mkdir()

        missing_dir = root / "pasta_que_nao_existe"

        storage_s1 = str(root / "storage_s1")
        storage_s2 = str(root / "storage_s2")

        # 1. Testar ingest() com ficheiros em subpastas (.txt e .TXT) e repetição sem duplicar
        res_ingest = run_in_new_process(
            f"""
import agent
count1 = agent.ingest({str(docs_dir)!r})
count2 = agent.ingest({str(docs_dir)!r})
assert count1 == 2, f"Esperado 2 ficheiros, obtido {{count1}}"
assert count2 == 2, f"Esperado 2 ficheiros na repetição, obtido {{count2}}"
print("OK ingest:", count1)
""",
            storage_s1,
            "sessao_a",
        )
        print(res_ingest.stdout.strip())

        # 2. Testar answer() e persistência entre processos na mesma SESSION_ID
        res_t1 = run_in_new_process(
            """
import agent
r1 = agent.answer("Olá, o meu nome é Inês e gosto de robótica.")
assert isinstance(r1, str) and r1.strip()
print("Turno 1:", r1)
""",
            storage_s1,
            "sessao_a",
        )
        print(res_t1.stdout.strip())

        res_t2 = run_in_new_process(
            """
import agent
r2 = agent.answer("Qual é o meu nome e qual é a senha do laboratório?")
assert isinstance(r2, str) and r2.strip()
print("Turno 2 (novo processo, mesma sessão):", r2)
""",
            storage_s1,
            "sessao_a",
        )
        print(res_t2.stdout.strip())

        # 3. Testar isolamento noutra SESSION_ID / STORAGE_DIR
        res_s2 = run_in_new_process(
            """
import agent
r3 = agent.answer("Sabes qual é o meu nome?")
assert isinstance(r3, str) and r3.strip()
print("Outra sessão:", r3)
""",
            storage_s2,
            "sessao_b",
        )
        print(res_s2.stdout.strip())

        # 4. Testar reset(): limpa conversa mas mantém RAG
        res_reset = run_in_new_process(
            """
import agent
out = agent.reset()
assert out is None
r4 = agent.answer("Qual é o nome do projeto secreto?")
assert isinstance(r4, str) and r4.strip()
print("Após reset (RAG mantido):", r4)
""",
            storage_s1,
            "sessao_a",
        )
        print(res_reset.stdout.strip())

        # 5. Testar ingest() com pasta vazia -> devolve 0
        res_empty = run_in_new_process(
            f"""
import agent
count_empty = agent.ingest({str(empty_dir)!r})
assert count_empty == 0, f"Esperado 0, obtido {{count_empty}}"
print("OK pasta vazia:", count_empty)
""",
            storage_s1,
            "sessao_a",
        )
        print(res_empty.stdout.strip())

        # 6. Testar erro em ingest() com pasta inexistente -> deve levantar exceção
        res_missing = run_in_new_process(
            f"""
import agent
raised = False
try:
    agent.ingest({str(missing_dir)!r})
except Exception:
    raised = True
assert raised, "Esperava-se uma exceção para pasta inexistente"
print("OK erro em pasta inexistente (exceção levantada)")
""",
            storage_s1,
            "sessao_a",
        )
        print(res_missing.stdout.strip())


if __name__ == "__main__":
    main()
