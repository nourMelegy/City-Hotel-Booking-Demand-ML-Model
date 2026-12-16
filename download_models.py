
from pathlib import Path
import gdown

# Google Drive folder containing the trained models
DRIVE_FOLDER_URL = (
    "https://drive.google.com/drive/folders/"
    "1g9M8ayy8Ah2HUKcWRTHguFnbENsug6ey"
)

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def download_models():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading trained models from Google Drive...")

    gdown.download_folder(
        url=DRIVE_FOLDER_URL,
        output=str(ARTIFACTS_DIR),
        quiet=False,
        use_cookies=False
    )

    # Check whether model files are available
    models = list(ARTIFACTS_DIR.glob("*.joblib"))

    if not models:
        raise RuntimeError(
            "No .joblib models found. Check the Google Drive "
            "sharing permissions and folder contents."
        )

    print(f"\nSuccessfully found {len(models)} model files:")

    for model in models:
        print(f"- {model.name}")

    print("\nModel download/check completed!")


if __name__ == "__main__":
    download_models()
