import yaml

def read_config(filepath):
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print(cfg)          # dict / list structure
    print(cfg["model"]) # access keys