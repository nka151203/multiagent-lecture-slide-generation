import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:

    # LLM Configs
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME")
    LLM_BASE_URL = os.getenv("LLM_BASE_URL")
    SERPER_API_KEY = os.getenv("SERPER_API_KEY")
    VLM_BASE_URL = os.getenv("VLM_BASE_URL")
    VLM_API_KEY = os.getenv("VLM_API_KEY")
    VLM_MODEL_NAME = os.getenv("VLM_MODEL_NAME")

    EVAL_LANGUAGE_MODEL = os.getenv("EVAL_LANGUAGE_MODEL")
    EVAL_VISION_MODEL = os.getenv("EVAL_VISION_MODEL")
    EVAL_BASE_URL = os.getenv("EVAL_BASE_URL")
    EVAL_API_KEY = os.getenv("EVAL_API_KEY")
    
    BASE_DIR = Path(__file__).parent.parent.parent
    DATA_DIR = BASE_DIR / "data"
    OUTPUT_DIR = BASE_DIR / "output"
    RAW_DIR = DATA_DIR / "raw"
    ASSETS_DIR = DATA_DIR / "assets"
    CONTEXT_DIR = DATA_DIR / "context"
    LECTURES_DIR = DATA_DIR / "lectures"
    THEME_PATH = DATA_DIR / "theme" / "theme.json"
    
    # Vision Configs
    VISION_MAX_TOKENS = 2000
    VISION_TEMPERATURE = 0.3

    # IMAGE Configs
    DEFAULT_IMAGE_FORMAT = "png"
    MAX_IMAGE_SIZE = (2048, 2048)
    MIN_WH_RATIO_IMAGE_DOWNLOAD = 0.556

    FEEDBACK_INTERATION_NUMBER = 1

    SLIDE_IMAGE_WIDTH_STEP = 5
    SLIDE_IMPROVING_MAX_ITERATION = 3

    # OUTLINE Configs
    MAX_OUTLINE_RETRIES = 3
    MAX_OUTLINE_MAJOR_SECTIONS = 4
    MAX_OUTLINE_TOTAL_SLIDES = 15
    

    @classmethod
    def validate(cls):
        if not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not found in environment")
        cls.RAW_DIR.mkdir(parents=True, exist_ok=True)
        cls.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        cls.CONTEXT_DIR.mkdir(parents=True, exist_ok=True)
        cls.LECTURES_DIR.mkdir(parents=True, exist_ok=True)

config = Config()

