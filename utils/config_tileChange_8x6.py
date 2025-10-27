from config import get_config as base_config

def get_config():
    cfg = base_config()

    # Updated dataset path (with tileChange_8x6 column)
    cfg["data_path"] = "/content/drive/MyDrive/FoV_Project/File For Google Colab/Dataset_TileChange_8x6"

    # Absolute path to trained model
    cfg["model_dir"] = "/content/drive/MyDrive/FoV_Project/File For Google Colab/scripts/saved_models"
    cfg["model_name"] = "best_model.h5"

    return cfg
