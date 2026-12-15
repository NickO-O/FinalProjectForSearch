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
            elif inp == "/testacc":
                configs = [ 
                    {"use_dbm25": True, "use_dense": True, "use_rerank": True},
                    {"use_dbm25": True, "use_dense": False, "use_rerank": True},
                    {"use_dbm25": True, "use_dense": True, "use_rerank": False},
                    {"use_dbm25": True, "use_dense": False, "use_rerank": False},
                ]
                for config in configs:
                    print(config)
                    seed = 20260605
                    report = evaluate_search(config)
                    print(f"Запросов: {report['num_queries']}, seed: {report['seed']}")
                    print(f"MAP и MRR по возвращённой выдаче (до {report['max_returned']} документов).")
                    for metric in ("nDCG@10", "MAP", "MRR"):
                        print(f"{metric}: {report[metric]:.4f}")
            else:
                print("Команда не найдена")
        else:
            print(return_docs(inp))

                
