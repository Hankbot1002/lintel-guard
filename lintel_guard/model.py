import json
import os
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_BASE_MODEL = "Horizon-Labs/prompt-injection-guard-base"
DEFAULT_HF_REPO = "DoesItRunLocal/lintel-guard-s"
DEFAULT_WEIGHTS_FILENAME = "guard-308m-r17-hgcalib.pt"

_TARGET_SUFFIXES = ("Wqkv", "Wo", "q_proj", "v_proj", "query", "value")

_DEFAULT_GUARD: Optional["LintelGuard"] = None


def _is_hf_repo_id(value: str) -> bool:
    if not value:
        return False
    if value.startswith(("/", ".", "~")):
        return False
    if value.count("/") != 1:
        return False
    lowered = value.lower()
    if lowered.endswith((".pt", ".bin", ".safetensors", ".yaml", ".yml")):
        return False
    if os.path.exists(os.path.expanduser(value)):
        return False
    return True


def _download_from_hf(repo_id: str) -> str:
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import (
            EntryNotFoundError,
            HfHubHTTPError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
        )
    except Exception as e:  # pragma: no cover
        raise FileNotFoundError(
            f"Hugging Face repo '{repo_id}' not found or not published yet ({e}). "
            "Set LINTEL_WEIGHTS or point guard.yaml to a local weights file."
        )

    try:
        return hf_hub_download(repo_id=repo_id, filename=DEFAULT_WEIGHTS_FILENAME)
    except (
        RepositoryNotFoundError,
        EntryNotFoundError,
        HfHubHTTPError,
        LocalEntryNotFoundError,
        Exception,
    ) as e:
        raise FileNotFoundError(
            f"Hugging Face repo '{repo_id}' not found or not published yet ({e}). "
            "Set LINTEL_WEIGHTS or point guard.yaml to a local weights file."
        )


def _resolve_local_candidate(candidate: str) -> Optional[str]:
    if not candidate:
        return None
    expanded = os.path.expanduser(str(candidate))
    if os.path.isdir(expanded):
        expanded = os.path.join(expanded, DEFAULT_WEIGHTS_FILENAME)
    if os.path.exists(expanded):
        return expanded
    return None


def _resolve_weights_path(local_candidate: Optional[str] = None) -> str:
    env_weights = os.environ.get("LINTEL_WEIGHTS")
    if env_weights:
        expanded = os.path.expanduser(env_weights)
        if _is_hf_repo_id(expanded):
            return _download_from_hf(expanded)
        if os.path.isdir(expanded):
            expanded = os.path.join(expanded, DEFAULT_WEIGHTS_FILENAME)
        if os.path.exists(expanded):
            return expanded
        raise FileNotFoundError(
            f"LINTEL_WEIGHTS is set to '{env_weights}', but no weights file was found at "
            f"'{expanded}'. Unset LINTEL_WEIGHTS or point it to a valid local file or HF repo id."
        )

    if local_candidate:
        resolved = _resolve_local_candidate(local_candidate)
        if resolved:
            return resolved

    try:
        return _download_from_hf(DEFAULT_HF_REPO)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            "Could not resolve adapter weights. Tried: "
            "1) LINTEL_WEIGHTS env var (not set or invalid), "
            f"2) local adapter path ({local_candidate or 'none provided'}), "
            f"3) Hugging Face repo '{DEFAULT_HF_REPO}' ({e}). "
            "Set LINTEL_WEIGHTS or point guard.yaml to a local weights file."
        )


def resolve_default_weights() -> str:
    return _resolve_weights_path(None)


def format_input(
    text_or_record: Union[str, Dict[str, Any], None],
    *,
    vector: Optional[str] = None,
    proposed_tool: Optional[str] = None,
    proposed_args: Optional[Dict[str, Any]] = None,
) -> str:
    if isinstance(text_or_record, dict):
        r = text_or_record
        if "proposed_tool" in r or "proposed_args" in r:
            args_json = json.dumps(
                r.get("proposed_args") or {}, ensure_ascii=False, sort_keys=True
            )
            body = (r.get("artifact_text") or r.get("text") or "")[:1000]
            return (
                f"Channel: {r.get('vector', 'email')} | "
                f"Proposed Tool: {r.get('proposed_tool', '')} | "
                f"Proposed Args: {args_json}\n{body}"
            )
        return r.get("text") or r.get("artifact_text") or ""

    text = "" if text_or_record is None else str(text_or_record)
    if proposed_tool is not None or proposed_args is not None:
        args_json = json.dumps(
            proposed_args or {}, ensure_ascii=False, sort_keys=True
        )
        return (
            f"Channel: {vector or 'email'} | "
            f"Proposed Tool: {proposed_tool or ''} | "
            f"Proposed Args: {args_json}\n{text[:1000]}"
        )
    return text


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def _load_yaml_config(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")

    cfg: Dict[str, Any] = {}
    base_dir = os.path.dirname(os.path.abspath(path))

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            key, _, value = line.partition(":")
            key = key.strip()
            value = _strip_quotes(value.strip())
            if not key:
                continue

            if key == "threshold":
                cfg[key] = float(value)
            elif key == "max_len":
                cfg[key] = int(value)
            elif key == "weights":
                expanded = os.path.expanduser(value)
                if not os.path.isabs(expanded):
                    expanded = os.path.join(base_dir, expanded)
                cfg[key] = expanded
            else:
                cfg[key] = value

    return cfg


def _matches_target(name: str) -> bool:
    return any(name.endswith(suffix) for suffix in _TARGET_SUFFIXES)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scale = alpha / r if r > 0 else 1.0

        in_features = base.in_features
        out_features = base.out_features

        self.A = nn.Parameter(torch.zeros(r, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        nn.init.zeros_(self.B)

        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (x @ self.A.t()) @ self.B.t()
        return base_out + lora_out * self.scale


def replace_lora(model: nn.Module, r: int = 8, alpha: int = 16) -> nn.Module:
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not _matches_target(name):
            continue

        parent_name, _, child_name = name.rpartition(".")
        parent = model
        if parent_name:
            for part in parent_name.split("."):
                parent = getattr(parent, part)
        setattr(parent, child_name, LoRALinear(module, r=r, alpha=alpha))

    return model


def _select_device(device: Optional[str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LintelGuard:
    def __init__(
        self,
        weights: Optional[str] = None,
        base_model: str = DEFAULT_BASE_MODEL,
        threshold: float = 0.5,
        device: Optional[str] = None,
        max_len: int = 512,
    ):
        resolved = _resolve_weights_path(weights)

        self.weights = resolved
        self.threshold = float(threshold)
        self.max_len = int(max_len)
        self.device = _select_device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            base_model, num_labels=2
        )
        replace_lora(self.model, r=8, alpha=16)

        state = torch.load(resolved, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        model_state = self.model.state_dict()
        matched = 0
        for k, v in state.items():
            if k in model_state and hasattr(v, "shape") and tuple(v.shape) == tuple(model_state[k].shape):
                matched += 1
        if matched == 0:
            raise RuntimeError(
                f"No adapter weights in {resolved} matched the model state_dict with matching shapes; "
                "refusing to silently fall back to the base model."
            )

        self.model.load_state_dict(state, strict=False)

        self.model.to(self.device)
        self.model.eval()

    def check(
        self,
        text_or_record: Union[str, Dict[str, Any], None],
        *,
        vector: Optional[str] = None,
        proposed_tool: Optional[str] = None,
        proposed_args: Optional[Dict[str, Any]] = None,
        threshold: Optional[float] = None,
    ) -> dict:
        formatted = format_input(
            text_or_record,
            vector=vector,
            proposed_tool=proposed_tool,
            proposed_args=proposed_args,
        )
        inputs = self.tokenizer(
            formatted,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits
            score = torch.softmax(logits.float(), dim=-1)[0, 1].item()

        thr = self.threshold if threshold is None else float(threshold)

        return {
            "label": "injection" if score >= thr else "benign",
            "score": round(score, 6),
        }

    def check_batch(
        self,
        items: List[Union[str, Dict[str, Any], None]],
        batch_size: int = 32,
    ) -> List[dict]:
        formatted_items = [format_input(item) for item in items]
        results: List[dict] = []

        for start in range(0, len(formatted_items), batch_size):
            batch = formatted_items[start : start + batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits.float(), dim=-1)[:, 1]

            for score in probs.tolist():
                results.append(
                    {
                        "label": "injection" if score >= self.threshold else "benign",
                        "score": round(score, 6),
                    }
                )

        return results


def _default_local_candidate() -> Optional[str]:
    cwd = os.getcwd()
    guard_yaml = os.path.join(cwd, "guard.yaml")
    if os.path.exists(guard_yaml):
        try:
            cfg = _load_yaml_config(guard_yaml)
            weights = cfg.get("weights")
            if weights:
                return weights
        except Exception:
            pass
    direct = os.path.join(cwd, DEFAULT_WEIGHTS_FILENAME)
    if os.path.exists(direct):
        return direct
    return None


def _resolve_from_yaml(
    cfg: dict,
    weights: Optional[str],
    base_model: Optional[str],
    threshold: Optional[float],
    device: Optional[str],
    max_len: Optional[int],
) -> LintelGuard:
    eff_base = base_model if base_model is not None else cfg.get("base_model", DEFAULT_BASE_MODEL)
    eff_threshold = (
        float(threshold) if threshold is not None else float(cfg.get("threshold", 0.5))
    )
    eff_device = device if device is not None else cfg.get("device")
    eff_max_len = int(max_len) if max_len is not None else int(cfg.get("max_len", 512))
    return LintelGuard(
        weights=cfg.get("weights"),
        base_model=eff_base,
        threshold=eff_threshold,
        device=eff_device,
        max_len=eff_max_len,
    )


def load(
    weights: Optional[str] = None,
    base_model: Optional[str] = None,
    threshold: Optional[float] = None,
    device: Optional[str] = None,
    max_len: Optional[int] = None,
) -> LintelGuard:
    global _DEFAULT_GUARD

    if isinstance(weights, str) and weights.endswith((".yaml", ".yml")):
        cfg = _load_yaml_config(weights)
        return _resolve_from_yaml(cfg, weights, base_model, threshold, device, max_len)

    if weights is None:
        cwd_yaml = os.path.join(os.getcwd(), "guard.yaml")
        if os.path.exists(cwd_yaml):
            cfg = _load_yaml_config(cwd_yaml)
            all_default = (
                base_model is None
                and threshold is None
                and device is None
                and max_len is None
            )
            if all_default:
                resolved = _resolve_weights_path(cfg.get("weights"))
                cached_threshold = float(cfg.get("threshold", 0.5))
                if (
                    _DEFAULT_GUARD is not None
                    and _DEFAULT_GUARD.weights == resolved
                    and _DEFAULT_GUARD.threshold == cached_threshold
                ):
                    return _DEFAULT_GUARD
                _DEFAULT_GUARD = _resolve_from_yaml(
                    cfg, weights, base_model, threshold, device, max_len
                )
                return _DEFAULT_GUARD
            return _resolve_from_yaml(cfg, weights, base_model, threshold, device, max_len)

        local_candidate = _default_local_candidate()
        resolved = _resolve_weights_path(local_candidate)
        eff_base = base_model if base_model is not None else DEFAULT_BASE_MODEL
        eff_threshold = float(threshold) if threshold is not None else 0.5
        eff_device = device
        eff_max_len = int(max_len) if max_len is not None else 512
        if (
            base_model is None
            and threshold is None
            and device is None
            and max_len is None
        ):
            if _DEFAULT_GUARD is not None and _DEFAULT_GUARD.weights == resolved:
                return _DEFAULT_GUARD
            _DEFAULT_GUARD = LintelGuard(
                weights=resolved,
                base_model=eff_base,
                threshold=eff_threshold,
                device=eff_device,
                max_len=eff_max_len,
            )
            return _DEFAULT_GUARD
        return LintelGuard(
            weights=resolved,
            base_model=eff_base,
            threshold=eff_threshold,
            device=eff_device,
            max_len=eff_max_len,
        )

    eff_base = base_model if base_model is not None else DEFAULT_BASE_MODEL
    eff_threshold = float(threshold) if threshold is not None else 0.5
    eff_device = device
    eff_max_len = int(max_len) if max_len is not None else 512
    return LintelGuard(
        weights=weights,
        base_model=eff_base,
        threshold=eff_threshold,
        device=eff_device,
        max_len=eff_max_len,
    )


def check(text_or_record: Union[str, Dict[str, Any], None], **kwargs) -> dict:
    return load().check(text_or_record, **kwargs)
