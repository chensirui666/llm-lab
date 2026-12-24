"""预训练语料的流式采样、清洗、打包与读取。"""

from .memmap import MemmapTokenDataset, TokenMemmap

__all__ = ["MemmapTokenDataset", "TokenMemmap"]
