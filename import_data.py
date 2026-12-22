import kagglehub

# Download latest version
#/Users/<user_name>/.cache/kagglehub/datasets
#path = kagglehub.dataset_download("adisongoh/skin-moles-benign-vs-malignant-melanoma-isic19")

def get_data_path():
    """Downloads the HAM10000 dataset if not cached, and returns its local path."""
    return kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")

if __name__ == "__main__":
    path = get_data_path()
    