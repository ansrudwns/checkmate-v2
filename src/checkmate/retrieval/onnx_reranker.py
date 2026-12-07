"""ONNX Runtime FP32 (graph-fused) & Dynamic INT8 export + length-sorted micro-batch reranker."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers import optimizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from checkmate.schemas.retrieval import LegalChunk


class _SequenceClassifierWrapper(torch.nn.Module):
    """Thin wrapper ensuring tuple-free logits tensor output for torch.onnx.export."""

    def __init__(self, model: torch.nn.Module, use_token_type_ids: bool = False) -> None:
        super().__init__()
        self.model = model
        self.use_token_type_ids = use_token_type_ids

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_token_type_ids and token_type_ids is not None:
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
        else:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out.logits


def export_onnx_reranker(
    model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    output_dir: Path | str = Path("data/index/onnx"),
    quantize_int8: bool = True,
    max_length: int = 512,
) -> tuple[Path, Path | None]:
    """Export CrossEncoder to ORT-fused FP32 ONNX and optionally Dynamic INT8 ONNX."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "_reranker_raw_fp32.onnx"
    fp32_path = out_dir / "reranker_fp32.onnx"
    int8_path = out_dir / "reranker_int8.onnx"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    model.to("cpu")

    use_tti = "token_type_ids" in tokenizer.model_input_names
    wrapper = _SequenceClassifierWrapper(model, use_token_type_ids=use_tti)
    wrapper.eval()

    dummy = tokenizer(
        [("임대차 대항력 요건", "주택의 인도와 주민등록을 마친 때에는 효력이 생긴다.")],
        padding=True,
        truncation=True,
        max_length=min(64, max_length),
        return_tensors="pt",
    )

    input_names = ["input_ids", "attention_mask"]
    args: tuple[torch.Tensor, ...] = (dummy["input_ids"], dummy["attention_mask"])
    dynamic_axes: dict[str, dict[int, str]] = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    if use_tti and "token_type_ids" in dummy:
        input_names.append("token_type_ids")
        args = (*args, dummy["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            args,
            str(raw_path),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    num_heads = int(getattr(model.config, "num_attention_heads", 12))
    hidden_size = int(getattr(model.config, "hidden_size", 384))
    fused = optimizer.optimize_model(
        str(raw_path),
        model_type="bert",
        num_heads=num_heads,
        hidden_size=hidden_size,
        opt_level=99,
    )
    fused.save_model_to_file(str(fp32_path))
    if raw_path.exists():
        raw_path.unlink()

    tokenizer.save_pretrained(str(out_dir))

    quantized_out: Path | None = None
    if quantize_int8:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
            extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT},
        )
        quantized_out = int8_path

    return fp32_path, quantized_out


class OnnxCrossEncoderReranker:
    """CPU-optimized ONNX Runtime Cross-Encoder reranker matching CrossEncoderReranker API."""

    def __init__(
        self,
        onnx_path: Path | str,
        tokenizer_name_or_path: Path | str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        max_length: int = 512,
        num_threads: int | None = None,
        batch_size: int = 4,
        sort_by_length: bool = True,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX reranker model not found: {self.onnx_path}")
        self.tokenizer_name_or_path = str(tokenizer_name_or_path)
        self.max_length = max_length
        self.num_threads = num_threads or min(4, os.cpu_count() or 4)
        self.batch_size = batch_size
        self.sort_by_length = sort_by_length
        self._tokenizer: Any = None
        self._session: ort.InferenceSession | None = None
        self._session_input_names: set[str] = set()

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name_or_path)
        return self._tokenizer

    @property
    def session(self) -> ort.InferenceSession:
        if self._session is None:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = self.num_threads
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._session_input_names = {inp.name for inp in self._session.get_inputs()}
        return self._session

    def predict_scores(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Predict scalar relevance logits for a list of (query, passage) pairs."""
        if not pairs:
            return np.array([], dtype=np.float32)

        sess = self.session
        encoded = self.tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        feed = {
            name: np.asarray(encoded[name], dtype=np.int64)
            for name in self._session_input_names
            if name in encoded
        }
        logits = sess.run(["logits"], feed)[0]
        arr = np.asarray(logits, dtype=np.float32)
        if arr.ndim == 2:
            return arr[:, 0]
        return arr.reshape(-1)

    def rerank(
        self,
        query: str,
        candidates: list[tuple[int, LegalChunk]],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        """Return (chunk_index, reranker_score) sorted descending."""
        if not candidates:
            return []

        pairs = [(query, chunk.text[:1800]) for _, chunk in candidates]
        n = len(candidates)

        if not self.sort_by_length or n <= self.batch_size:
            raw_scores = self.predict_scores(pairs).tolist()
        else:
            # Sort by passage character length to minimize padding waste across short/long articles
            order = sorted(range(n), key=lambda pos: len(pairs[pos][1]))
            raw_scores = [0.0] * n
            for start in range(0, n, self.batch_size):
                batch_pos = order[start : start + self.batch_size]
                batch_pairs = [pairs[pos] for pos in batch_pos]
                batch_out = self.predict_scores(batch_pairs).tolist()
                for pos, score in zip(batch_pos, batch_out, strict=True):
                    raw_scores[pos] = float(score)

        scored = [
            (idx, float(score))
            for (idx, _), score in zip(candidates, raw_scores, strict=True)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


def main() -> None:
    from checkmate.config import get_settings

    cfg = get_settings()
    onnx_dir = cfg.index_dir / "onnx"
    fp32_path, int8_path = export_onnx_reranker(
        model_name=cfg.reranker_model,
        output_dir=onnx_dir,
        quantize_int8=True,
    )
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"Exported FP32 ONNX: {fp32_path} ({fp32_mb:.2f} MB)")
    if int8_path is not None:
        int8_mb = int8_path.stat().st_size / (1024 * 1024)
        print(f"Exported INT8 ONNX: {int8_path} ({int8_mb:.2f} MB)")


if __name__ == "__main__":
    main()
