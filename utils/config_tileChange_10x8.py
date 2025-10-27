from config import get_config as base_config

def get_config():
    cfg = base_config()
    cfg["data_path"] = "/content/drive/MyDrive/FoV_Project/File For Google Colab/Dataset_TileChange_10x8"
    cfg["model_dir"] = "/content/drive/MyDrive/FoV_Project/File For Google Colab/scripts/saved_models"
    cfg["model_name"] = "best_model.h5"
    return cfg