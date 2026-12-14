import pandas as pdx    
from src.init import init
from src.search import return_docs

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
            else:
                print("Команда не найдена")
        else:
            print(return_docs(inp))

                
