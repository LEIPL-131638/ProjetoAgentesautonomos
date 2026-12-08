import sys
from pathlib import Path

from agent import SESSION_ID, STORAGE_DIR, answer, ingest, reset


def main() -> None:
    # Interface de linha de comandos sobre a API pública de agent.py
    print(f"Agente iniciado | Sessão: {SESSION_ID} | Armazenamento: {STORAGE_DIR}")
    print("Comandos: ingest <caminho_da_pasta> | reset | exit")

    while True:
        try:
            user_input = input("\nTu> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nA terminar...")
            break

        if not user_input:
            continue

        lower = user_input.lower()
        if lower in {"exit", "quit"}:
            print("A terminar...")
            break

        if lower == "reset":
            reset()
            print("[OK] Memória limpa (índice RAG preservado).")
            continue

        if lower == "ingest" or lower.startswith("ingest "):
            parts = user_input.split(maxsplit=1)
            raw_folder = parts[1].strip().strip('"').strip("'") if len(parts) >= 2 else ""
            if not raw_folder:
                print("[ERRO] Indica o caminho da pasta: ingest <caminho_da_pasta>")
                continue
            folder_path = str(Path(raw_folder).expanduser())
            try:
                count = ingest(folder_path)
                print(f"[OK] Ficheiros indexados: {count}")
            except Exception as exc:
                print(f"[ERRO] Falha na ingestão: {exc}", file=sys.stderr)
            continue

        try:
            response = answer(user_input)
            print(f"\nAgente> {response}")
        except Exception as exc:
            print(f"\n[ERRO] {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()