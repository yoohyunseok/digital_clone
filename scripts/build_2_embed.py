"""3단계-a: option_nodes를 bge-m3로 임베딩한다.

입력: data/interim/option_nodes.csv
출력: data/interim/embeddings.npy         doc("질문: … / 선택지: …") 임베딩
      data/interim/embeddings_option.npy  option_text(선택지 문장만) 임베딩
        둘 다 1200 x 1024, L2 정규화, option_nodes 행 순서
      data/interim/embeddings_meta.json  (모델 이름, 커밋 해시, 라이브러리 버전, node_id 순서)
"""
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sentence_transformers
import torch
from huggingface_hub import model_info
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
NODES = ROOT / "data/interim/option_nodes.csv"
OUT_EMB = ROOT / "data/interim/embeddings.npy"
OUT_EMB_OPT = ROOT / "data/interim/embeddings_option.npy"
OUT_META = ROOT / "data/interim/embeddings_meta.json"

MODEL = "BAAI/bge-m3"


def main():
    nodes = pd.read_csv(NODES, encoding="utf-8-sig", keep_default_na=False)
    revision = model_info(MODEL).sha  # 실행 시점의 커밋으로 고정하고 기록
    model = SentenceTransformer(MODEL, revision=revision, device="cpu")

    def encode(texts):
        return model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)

    emb = encode(nodes["doc"].tolist())
    emb_opt = encode(nodes["option_text"].tolist())

    assert emb.shape[0] == emb_opt.shape[0] == len(nodes)
    np.save(OUT_EMB, emb)
    np.save(OUT_EMB_OPT, emb_opt)
    meta = {
        "model": MODEL,
        "revision": revision,
        "dim": int(emb.shape[1]),
        "max_seq_length": model.max_seq_length,
        "normalized": True,
        "inputs": {"embeddings.npy": "doc", "embeddings_option.npy": "option_text"},
        "sentence_transformers": sentence_transformers.__version__,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "node_ids": nodes["node_id"].tolist(),
    }
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {emb.shape} -> {OUT_EMB}, {OUT_EMB_OPT}  ({MODEL}@{revision})")


if __name__ == "__main__":
    main()
