from src.init import init
from src.search import return_docs
from src.evaluation import evaluate_search

# ENGINES = {1: "BM25", 2: "Dense Retrieval", 3: "Hybrid Retrieval (RRF)", 4: "Hybrid + Cross-Encoder", 5: }

config = dict()

if __name__ == "__main__":
    init()

    while True:
        inp = input(">>> ").strip()
        if not inp:
            continue
        if inp[0] == "/":
            if inp == "/exit":
                break
            elif inp == "/engine":
                print(f"Не реализовано")
            elif inp == "/test":
                try:
                    sample_size = 100
                    seed = 20260605
                    report = evaluate_search(sample_size, seed)
                    print(f"Запросов: {report['num_queries']}, seed: {report['seed']}")
                    print(f"MAP и MRR по возвращённой выдаче (до {report['max_returned']} документов).")
                    for metric in ("nDCG@10", "MAP", "MRR"):
                        print(f"{metric}: {report[metric]:.4f}")
                except (ValueError, OSError) as exc:
                    print(f"Не удалось выполнить /test: {exc}")
            else:
                print("Команда не найдена")
        else:
            print(return_docs(inp))

                
