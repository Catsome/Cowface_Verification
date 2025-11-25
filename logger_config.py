import os
import logging

output_dir = 'kaggle/working/cowface-verification'

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(output_dir, 'training.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
