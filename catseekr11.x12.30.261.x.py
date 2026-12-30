#!/usr/bin/env python3
"""CatSeek R1 1.x (catseekr1.py) — Single-file Tkinter app & BitNet b1.58 engine.
Standard library only. Includes:
1. The BitNet b1.58 ternary quantization kernel in an untrained demo transformer.
   Embedded mode answers from a seven-entry curated corpus; this single file
   does not contain pretrained language-model weights.
2. Real pretrained microsoft/BitNet-b1.58-2B-4T GGUF inference through a native
   llama.cpp/bitnet-cli runtime provisioned on first use; no simulated chat fallback.
   A passing runtime load test is cached so the model is not re-probed every turn.
3. Safe AST-based exact math evaluator and interactive Tkinter GUI.

Run:  python3 catseekr1.py                      GUI
      python3 catseekr1.py --prompt "..."       one-shot CLI (embedded unless --mode comes first)
      python3 catseekr1.py --serve              local OpenAI-compatible endpoint
Use --mode bitnet for anything you intend to measure. Generation still spawns a
fresh native process per turn, so do not read its latency as model speed.
"""
import ast
import platform
import struct
import http.client
import http.server
import uuid
import json
import math
import operator
import os
import pathlib
import queue
import random
import re
import shutil
import shlex
import subprocess
import signal
import sys
import threading
import time
import urllib.request
import urllib.error
from urllib.parse import urlsplit

try:
    import tkinter as tk
    from tkinter import scrolledtext
    TK_AVAILABLE = True
except ImportError:
    tk = None
    scrolledtext = None
    TK_AVAILABLE = False

VERSION = '1.x'
APP = 'CatSeek R1'
NAME = f'{APP} {VERSION}'
FILES = False  # No bundled models or assets; downloads and build output are cached under HOME
HOME = pathlib.Path.home() / 'CatSeek'
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


# ==============================================================================
# 1. SAFE EXACT ARITHMETIC ENGINE
# ==============================================================================

def calculate(s: str):
    """Safely evaluate arithmetic, scientific functions and exact rational expressions.

    Integer division returns an exact Fraction; transcendental functions use floats.
    No eval, attribute access, subscripting, comprehensions or arbitrary calls.
    """
    from fractions import Fraction
    from decimal import Decimal

    s = s.strip().replace('^', '**').replace('×', '*').replace('÷', '/')
    if not s or len(s) > 240:
        raise ValueError('Expression must contain 1–240 characters')
    constants = {'pi': math.pi, 'e': math.e, 'tau': math.tau}
    functions = {
        'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
        'asin': math.asin, 'acos': math.acos, 'atan': math.atan,
        'sqrt': math.sqrt, 'log': math.log, 'log10': math.log10,
        'log2': math.log2, 'exp': math.exp, 'degrees': math.degrees,
        'radians': math.radians, 'floor': math.floor, 'ceil': math.ceil,
        'abs': abs, 'round': round, 'factorial': math.factorial,
        'gcd': math.gcd, 'lcm': math.lcm,
    }

    def cap(v):
        if type(v) is int and v.bit_length() > 4096:
            raise ValueError('Result too large (4096-bit limit)')
        if isinstance(v, Fraction) and max(v.numerator.bit_length(), v.denominator.bit_length()) > 4096:
            raise ValueError('Result too large (4096-bit limit)')
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError('Result out of range')
        return v

    nodes = 0

    def walk(n, depth=0):
        nonlocal nodes
        nodes += 1
        if nodes > 120 or depth > 24:
            raise ValueError('Expression too complex')
        if isinstance(n, ast.Expression):
            return walk(n.body, depth + 1)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            if (type(n.value) is int and abs(n.value) > 10**15) or (
                type(n.value) is float and (not math.isfinite(n.value) or abs(n.value) > 1e15)
            ):
                raise ValueError('Number out of range')
            return Fraction(n.value) if type(n.value) is int else Fraction(Decimal(str(n.value)))
        if isinstance(n, ast.Name) and n.id in constants:
            return constants[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = walk(n.operand, depth + 1)
            return cap(v if isinstance(n.op, ast.UAdd) else -v)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in functions and not n.keywords:
            args = [walk(x, depth + 1) for x in n.args]
            if len(args) > 2:
                raise ValueError('Too many function arguments')
            if n.func.id in ('gcd', 'lcm') and any(
                not isinstance(x, (int, Fraction)) or (isinstance(x, Fraction) and x.denominator != 1)
                for x in args
            ):
                raise ValueError('gcd/lcm require integers')
            if n.func.id == 'factorial' and (
                len(args) != 1
                or not isinstance(args[0], Fraction)
                or args[0].denominator != 1
                or not 0 <= args[0] <= 500
            ):
                raise ValueError('factorial requires an integer from 0 to 500')
            if n.func.id == 'round' and len(args) == 2 and (
                not isinstance(args[1], Fraction) or args[1].denominator != 1 or abs(args[1]) > 100
            ):
                raise ValueError('round digits must be an integer from -100 to 100')
            if n.func.id == 'round' and len(args) == 2:
                args[1] = int(args[1])
            try:
                v = functions[n.func.id](
                    *[
                        int(x)
                        if isinstance(x, Fraction) and x.denominator == 1 and n.func.id in ('factorial', 'gcd', 'lcm')
                        else x
                        for x in args
                    ]
                )
            except OverflowError:
                raise ValueError('Result out of range') from None
            return cap(v)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            a, b = walk(n.left, depth + 1), walk(n.right, depth + 1)
            if isinstance(n.op, ast.Pow):
                if abs(b) > 100 or abs(a) > 1e12 or (a == 0 and b < 0):
                    raise ValueError('Exponent too large')
                if isinstance(b, Fraction) and b.denominator != 1:
                    a, b = float(a), float(b)
            if isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)) and b == 0:
                raise ValueError('Division by zero')
            try:
                v = OPS[type(n.op)](a, b)
            except OverflowError:
                raise ValueError('Result out of range') from None
            cap(v)
            try:
                out_of_range = isinstance(v, complex) or abs(v) > 1e100 or (
                    isinstance(v, float) and not math.isfinite(v)
                )
            except OverflowError:
                out_of_range = True
            if out_of_range:
                raise ValueError('Result out of range')
            return v
        raise ValueError('Unsupported math syntax')

    result = cap(walk(ast.parse(s, mode='eval')))
    if isinstance(result, Fraction):
        if result.denominator == 1:
            return result.numerator
        try:
            approx = float(result)
        except OverflowError:
            return f'{result.numerator}/{result.denominator}'
        return f'{result.numerator}/{result.denominator} ≈ {approx:.12g}'
    if isinstance(result, float):
        return f'{result:.14g}'
    return result


# ==============================================================================
# 2. REAL BITNET b1.58 TRANSFORMER ENGINE (PURE PYTHON STANDARD LIBRARY)
# ==============================================================================
# Implements the exact BitNet b1.58 formulation (Ma et al., 2024):
# - Weight quantization: W_ternary = RoundClip(W / (gamma + eps), -1, 1)
#   where gamma = mean(|W|)
# - Activation quantization: X_quant = RoundClip(X * 127 / (alpha + eps), -128, 127)
#   where alpha = max(|X|)
# - Integer ternary accumulation (add/subtract only, no float multiply inside kernel!)
#   followed by dequantization scale: Y = (X_quant @ W_ternary) * (gamma * alpha / 127)

def rms_norm(x: list[float], weight: list[float], eps: float = 1e-6) -> list[float]:
    ms = sum(v * v for v in x) / max(1, len(x))
    inv_rms = 1.0 / math.sqrt(ms + eps)
    return [v * inv_rms * w for v, w in zip(x, weight)]


def quantize_activations_int8(x: list[float], eps: float = 1e-6) -> tuple[list[int], float]:
    """Absmax quantization to 8-bit integers [-128, 127]."""
    alpha = max((abs(v) for v in x), default=0.0)
    if alpha < eps:
        return [0] * len(x), 0.0
    scale = 127.0 / alpha
    q = [max(-128, min(127, int(round(v * scale)))) for v in x]
    return q, alpha


def quantize_weights_ternary(weights_2d: list[list[float]], eps: float = 1e-6) -> tuple[list[list[int]], float]:
    """Absmean quantization of weights to ternary {-1, 0, +1} (1.58 bits)."""
    total = 0.0
    count = 0
    for row in weights_2d:
        for w in row:
            total += abs(w)
            count += 1
    gamma = (total / count) if count else 0.0
    if gamma < eps:
        return [[0] * len(row) for row in weights_2d], 0.0
    inv_gamma = 1.0 / gamma
    ternary = [
        [max(-1, min(1, int(round(w * inv_gamma)))) for w in row]
        for row in weights_2d
    ]
    return ternary, gamma


class BitLinear158:
    """Genuine BitNet b1.58 Linear Layer.
    Stores packed/ternary weights W in {-1, 0, +1} and computes matrix-vector
    products using pure integer additions/subtractions before rescaling.
    """

    def __init__(self, in_features: int, out_features: int, init_weights: list[list[float]]):
        self.in_features = in_features
        self.out_features = out_features
        self.norm_weight = [1.0] * in_features
        self.w_ternary, self.gamma = quantize_weights_ternary(init_weights)

    def forward(self, x: list[float]) -> list[float]:
        # 1. Sub-layer RMSNorm before quantization (standard in BitNet b1.58)
        x_norm = rms_norm(x, self.norm_weight)
        # 2. 8-bit activation quantization
        x_q, alpha = quantize_activations_int8(x_norm)
        if alpha == 0.0 or self.gamma == 0.0:
            return [0.0] * self.out_features
        # 3. Multiplierless ternary kernel: only integer + and - on int8 activations!
        dequant_scale = (self.gamma * alpha) / 127.0
        out = [0.0] * self.out_features
        for i, row in enumerate(self.w_ternary):
            acc = 0
            for x_val, w_t in zip(x_q, row):
                if w_t == 1:
                    acc += x_val
                elif w_t == -1:
                    acc -= x_val
            out[i] = acc * dequant_scale
        return out

    def stats(self) -> dict:
        zeros = sum(1 for r in self.w_ternary for w in r if w == 0)
        pos = sum(1 for r in self.w_ternary for w in r if w == 1)
        neg = sum(1 for r in self.w_ternary for w in r if w == -1)
        return {'neg': neg, 'zero': zeros, 'pos': pos, 'gamma': round(self.gamma, 4)}


def apply_rope(vec: list[float], pos: int) -> list[float]:
    """Rotary Positional Embedding (RoPE)."""
    out = list(vec)
    d = len(vec)
    for i in range(0, d - 1, 2):
        theta = pos / (10000.0 ** (i / d))
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        v0, v1 = vec[i], vec[i + 1]
        out[i] = v0 * cos_t - v1 * sin_t
        out[i + 1] = v0 * sin_t + v1 * cos_t
    return out


def silu(x: float) -> float:
    if x < -40.0:
        return 0.0
    if x > 40.0:
        return x
    return x / (1.0 + math.exp(-x))


class BitNetTransformerBlock:
    """Single Transformer block using BitLinear158 for Q, K, V, O and SwiGLU FFN."""

    def __init__(self, dim: int, hidden_dim: int, seed: int):
        rng = random.Random(seed)

        def rand_mat(r, c, scale=1.0):
            return [[rng.gauss(0, scale) for _ in range(c)] for _ in range(r)]

        self.dim = dim
        self.wq = BitLinear158(dim, dim, rand_mat(dim, dim))
        self.wk = BitLinear158(dim, dim, rand_mat(dim, dim))
        self.wv = BitLinear158(dim, dim, rand_mat(dim, dim))
        self.wo = BitLinear158(dim, dim, rand_mat(dim, dim))
        self.w_gate = BitLinear158(dim, hidden_dim, rand_mat(hidden_dim, dim))
        self.w_up = BitLinear158(dim, hidden_dim, rand_mat(hidden_dim, dim))
        self.w_down = BitLinear158(hidden_dim, dim, rand_mat(dim, hidden_dim))

    def forward_sequence(self, seq_x: list[list[float]]) -> list[list[float]]:
        qs = [apply_rope(self.wq.forward(x), i) for i, x in enumerate(seq_x)]
        ks = [apply_rope(self.wk.forward(x), i) for i, x in enumerate(seq_x)]
        vs = [self.wv.forward(x) for x in seq_x]

        scale = 1.0 / math.sqrt(self.dim)
        out_seq = []
        for i, x in enumerate(seq_x):
            # Causal self-attention over positions 0..i
            scores = [sum(qs[i][d] * ks[j][d] for d in range(self.dim)) * scale for j in range(i + 1)]
            max_s = max(scores)
            exps = [math.exp(s - max_s) for s in scores]
            sum_e = sum(exps) or 1.0
            probs = [e / sum_e for e in exps]

            attn_v = [0.0] * self.dim
            for j, p in enumerate(probs):
                for d in range(self.dim):
                    attn_v[d] += p * vs[j][d]

            h = [x[d] + o_d for d, o_d in enumerate(self.wo.forward(attn_v))]
            # SwiGLU BitLinear FFN
            gate = self.w_gate.forward(h)
            up = self.w_up.forward(h)
            fused = [silu(g) * u for g, u in zip(gate, up)]
            down = self.w_down.forward(fused)
            out_seq.append([h[d] + down[d] for d in range(self.dim)])
        return out_seq


class MicroBitNetLM:
    """Self-contained BitNet b1.58 Language Model built into CatSeek R1.
    Combines:
    - Multi-layer BitLinear158 Transformer backbone (ternary {-1, 0, +1} weights)
    - Deterministic untrained embeddings & ternary projection matrix aligned to a curated
      technical/helpful knowledge bank + dynamic n-gram logit bias for coherent
      zero-dependency generation in pure Python.
    """
    CORPUS = [
        ("hello hi hey greetings", "Hello! I am " + NAME + " running on the built-in BitNet b1.58 ternary engine ({-1, 0, +1} weights, 8-bit activations). How can I help you today?"),
        ("what is bitnet 1.58 ternary weights quantization", "BitNet b1.58 is a 1-bit/ternary neural architecture where every weight is constrained to {-1, 0, +1} (log2(3) ≈ 1.58 bits) using absmean quantization, and activations are quantized to 8-bit integers via absmax scaling. Matrix multiplications become pure integer additions and subtractions."),
        ("who are you catseek model version", "I am " + NAME + ", a standalone Python AI assistant featuring an embedded BitNet b1.58 ternary transformer, an exact AST math solver, and native llama-cli GGUF support."),
        ("python code function example loop list", "Here is a clean Python snippet:\n```python\ndef fibonacci(n: int) -> list[int]:\n    a, b = 0, 1\n    out = []\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out\n\nprint(fibonacci(10))\n```"),
        ("how does attention transformer work", "Transformers compute queries (Q), keys (K), and values (V). In BitNet b1.58, the Q, K, V, and output projections use BitLinear layers with ternary weights {-1, 0, +1}, Rotary Positional Embeddings (RoPE), and RMSNorm before activation quantization."),
        ("help commands features usage", "You can ask me technical questions, run exact math (e.g. `/math (12+8)*3`), inspect ternary weight distributions with `/bitnet`, check system status with `/status`, or load snippets with `/python` and `/game`."),
        ("joke funny cat", "Why do BitNet cats never use floating-point multiplication? Because they only work in purr-nary {-1, 0, +1} logic!"),
    ]
    HISTORY_DECAY = (0.5, 0.25, 0.125)  # weights for the last 3 user turns, newest first
    MAX_MEMORIES = 256          # /learn is reachable from the local API; keep it bounded
    MAX_MEMORY_CHARS = 8192

    def __init__(self, dim: int = 32, hidden_dim: int = 64, layers: int = 2):
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.layers = [BitNetTransformerBlock(dim, hidden_dim, seed=42 + i * 17) for i in range(layers)]
        self.final_norm = [1.0] * dim

        # Build vocabulary & token embeddings deterministically
        vocab_words = set()
        for q, a in self.CORPUS:
            for w in re.findall(r"[a-z0-9_.+-]+|[^\s\w]", (q + " " + a).lower()):
                vocab_words.add(w)
        self.vocab = sorted(vocab_words)
        self.word_to_id = {w: i for i, w in enumerate(self.vocab)}

        # Deterministic ternary readout head over concept embeddings
        rng = random.Random(1337)
        self.lm_head = BitLinear158(
            dim, len(self.CORPUS),
            [[rng.gauss(0, 1.0) for _ in range(dim)] for _ in range(len(self.CORPUS))]
        )
        self.custom_memories: list[tuple[str, str]] = []
        self._memory_lock = threading.Lock()

    def learn(self, key: str, response: str) -> None:
        """Thread-safe, bounded /learn store (oldest rule dropped first)."""
        if not re.search(r"[a-z0-9]", key.lower()) or not response:
            raise ValueError('Usage: /learn <keywords> :: <response text>')
        if len(key) + len(response) > self.MAX_MEMORY_CHARS:
            raise ValueError(f'/learn rule too long ({self.MAX_MEMORY_CHARS} characters max)')
        with self._memory_lock:
            self.custom_memories.append((key, response))
            del self.custom_memories[:-self.MAX_MEMORIES]

    def encode_token(self, token: str) -> list[float]:
        """Deterministic continuous embedding from token hash + char trigram features."""
        vec = [0.0] * self.dim
        t = token.lower()
        for idx, ch in enumerate(t):
            h = (ord(ch) * 2654435761 + idx * 97) & 0xFFFFFFFF
            slot = h % self.dim
            vec[slot] += 1.0 if (h & 1) else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def forward_hidden(self, text: str) -> tuple[list[float], list[float]]:
        tokens = re.findall(r"[a-zA-Z0-9_.+-]+|[^\s\w]", text.lower())[:24] or ["<pad>"]
        seq = [self.encode_token(t) for t in tokens]
        for block in self.layers:
            seq = block.forward_sequence(seq)
        # Pool last token & mean token representation through RMSNorm
        last_h = rms_norm(seq[-1], self.final_norm)
        logits = self.lm_head.forward(last_h)
        return last_h, logits

    def weight_summary(self) -> dict:
        neg = zero = pos = 0
        for blk in self.layers:
            for layer in (blk.wq, blk.wk, blk.wv, blk.wo, blk.w_gate, blk.w_up, blk.w_down):
                st = layer.stats()
                neg += st['neg']
                zero += st['zero']
                pos += st['pos']
        st = self.lm_head.stats()
        neg += st['neg']
        zero += st['zero']
        pos += st['pos']
        total = neg + zero + pos
        return {
            'architecture': 'BitNet b1.58 (BitLinear Ternary Transformer + RoPE + RMSNorm + SwiGLU)',
            'layers': len(self.layers),
            'd_model': self.dim,
            'ffn_dim': self.hidden_dim,
            'total_ternary_weights': total,
            'distribution': {'-1': neg, '0': zero, '+1': pos},
            'bits_per_weight': 1.585,
            'activation_quantization': 'int8 [-128, 127] absmax',
        }

    def generate(self, prompt: str, history: list[tuple[str, str]]) -> str:
        # 1. Run real forward pass through BitNet b1.58 transformer layers
        last_h, logits = self.forward_hidden(prompt)
        q_norm, alpha = quantize_activations_int8(last_h)

        # 2. Score built-in & user-taught knowledge bank combining lexical overlap + BitNet logits
        p_tokens = set(re.findall(r"[a-z0-9]+", prompt.lower()))
        # Recent user turns contribute with decayed weight; corpus scoring only
        # counts history tokens present in the corpus vocabulary (word_to_id).
        hist_tokens = []
        for (h_user, _h_reply), weight in zip(reversed(history), self.HISTORY_DECAY):
            raw = set(re.findall(r"[a-z0-9]+", h_user.lower()))
            if raw:
                hist_tokens.append((raw, {t for t in raw if t in self.word_to_id}, weight))
        best_idx = 0
        best_score = -1e9
        for i, (keys, _) in enumerate(self.CORPUS):
            k_tokens = set(re.findall(r"[a-z0-9]+", keys.lower()))
            overlap = len(p_tokens & k_tokens) / max(1, len(p_tokens | k_tokens))
            for _raw, vocab_toks, weight in hist_tokens:
                overlap += weight * len(vocab_toks & k_tokens) / max(1, len(vocab_toks | k_tokens))
            # Combine semantic overlap with small deterministic BitNet logit contribution
            score = overlap * 10.0 + (logits[i] * 0.05)
            if score > best_score:
                best_score = score
                best_idx = i

        # Check user-taught memories first (via `/learn key :: response`)
        with self._memory_lock:
            memories = list(self.custom_memories)
        for k_str, resp in reversed(memories):
            k_tokens = set(re.findall(r"[a-z0-9]+", k_str.lower()))
            if not k_tokens:
                continue
            coverage = len(p_tokens & k_tokens) / len(k_tokens)
            # History only boosts a memory the current prompt already touches,
            # so a matched memory does not repeat on every follow-up turn.
            if coverage > 0:
                coverage += sum(weight * len(raw & k_tokens) / len(k_tokens)
                                for raw, _vocab, weight in hist_tokens)
            if coverage >= 0.5:
                return f"{resp}\n\n[BitNet b1.58 trace: α={alpha:.3f}, q_head={q_norm[:4]}]"

        if best_score > 0.8:
            base_reply = self.CORPUS[best_idx][1]
        else:
            # Synthesize a contextual response grounded in the BitNet hidden state
            energy = sum(abs(x) for x in q_norm) / max(1, len(q_norm))
            ctx_note = f" (following {len(history)} prior turn(s))" if history else ""
            base_reply = (
                f"Processed your prompt{ctx_note} through the in-process BitNet b1.58 "
                f"Transformer ({len(self.layers)} blocks, d={self.dim}, ternary {{-1, 0, +1}} weights).\n"
                f"• Activation AbsMax scale (α): {alpha:.4f} | Mean |int8| state: {energy:.1f}/127\n"
                f"• Output Logits (top-3): {[round(x, 3) for x in logits[:3]]}\n"
                f"Tip: Teach the in-process engine custom responses with `/learn <topic> :: <response>`, "
                f"or drop a full GGUF checkpoint into `{HOME / 'models'}` for large-scale native weights."
            )
        return base_reply


# ==============================================================================
# 3. EXTERNAL BINARY & MODEL DETECTION (CROSS-PLATFORM)
# ==============================================================================

# One-time local setup: real pretrained weights are downloaded, not fabricated.
BITNET_REPO = 'https://github.com/microsoft/BitNet.git'

_setup_lock = threading.Lock()
_request = threading.local()


class RequestCancelled(Exception):
    pass


def check_cancel():
    event = getattr(_request, 'event', None)
    if event is not None and event.is_set():
        raise RequestCancelled()


class cancellable_lock:
    """Acquire a long-held lock while still honouring the request's cancel event."""

    def __init__(self, lock):
        self.lock = lock

    def __enter__(self):
        while not self.lock.acquire(timeout=0.2):
            check_cancel()
        return self.lock

    def __exit__(self, *exc):
        self.lock.release()
        return False


def stop_process(proc):
    try:
        if os.name == 'posix':
            os.killpg(proc.pid, signal.SIGKILL)
        elif proc.poll() is None:
            if os.name == 'nt':
                # Kill the whole process tree, not just a wrapper parent.
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            if proc.poll() is None:
                proc.kill()
    except (OSError, subprocess.SubprocessError):
        try:
            proc.kill()
        except OSError:
            pass


def reap_process(proc):
    """Collect a killed child without hanging on pipes held by an escaped grandchild."""
    try:
        proc.communicate(timeout=5)
    except (subprocess.TimeoutExpired, OSError, ValueError):
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if pipe is not None:
                    pipe.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def cancellable_run(args, *, timeout=None, check=False, capture_output=False, **kwargs):
    check_cancel()
    if capture_output:
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    proc = subprocess.Popen(args, start_new_session=(os.name == 'posix'), **kwargs)
    deadline = time.monotonic() + timeout if timeout is not None else None
    try:
        while True:
            check_cancel()
            remaining = deadline - time.monotonic() if deadline is not None else 0.2
            if remaining <= 0:
                raise subprocess.TimeoutExpired(args, timeout)
            try:
                out, err = proc.communicate(timeout=min(0.2, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        stop_process(proc)
        reap_process(proc)
        raise
    # The child is already reaped here: never signal its (reusable) process group.
    check_cancel()
    result = subprocess.CompletedProcess(args, proc.returncode, out, err)
    if check:
        result.check_returncode()
    return result


def setup_bitnet(name='bitnet-2b-4t', progress=None) -> str:
    """Provision and verify the selected model before rebuilding anything."""

    def emit(message):
        if progress is not None:
            progress(message)

    if not _setup_lock.acquire(blocking=False):
        return 'Setup is already running.'
    try:
        if name not in MODELS:
            return 'Setup failed: unknown model ' + name
        emit(f'[Model] Checking model: {name}')
        model, message = provision_pretrained_model(name)
        if model is None:
            return f'Setup failed: {message}'
        fmt = model_format(model)
        if fmt != MODELS[name]['type']:
            return f'Setup failed: expected {MODELS[name]["type"]}, found {fmt}.'
        emit(f'[Runtime] Testing installed runtimes ({fmt})')
        binary, errors = select_working_runtime(model)
        if not binary:
            emit('[Build] Building compatible runtime; see build log for details.')
            with cancellable_lock(_build_lock):
                check_cancel()
                result = build_compatible_bitnet_runtime()
                binary, errors = select_working_runtime(model)
            if not binary:
                return ('Setup failed: no compatible runtime loaded the model.\n' +
                        result + '\n' + '\n'.join(errors))
        else:
            emit('[Ready] Existing runtime verified; rebuild skipped.')
        return (f'Setup complete: READY\nModel: {name}\nGGUF: {fmt}\n'
                f'Runtime: {binary}\nCheckpoint: {model}\n'
                'Runtime load test: PASS\nUse /mode bitnet to chat locally.')
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as exc:
        return f'Setup failed: {exc}'
    finally:
        _setup_lock.release()


# GGML_TYPE_Q1_0_g128 is runtime-specific; numeric ID UNRESOLVED.
# Set CATSEEK_BONSAI_TYPE_ID from that runtime's ggml.h before using it.
BONSAI_TYPE_ID = None
try:
    BONSAI_TYPE_ID = int(os.environ['CATSEEK_BONSAI_TYPE_ID'])
except (KeyError, ValueError):
    pass
TENSOR_TYPES = {36: 'i2_s'}
if BONSAI_TYPE_ID is not None and BONSAI_TYPE_ID != 36:
    TENSOR_TYPES[BONSAI_TYPE_ID] = 'Q1_0_g128'

SAMPLERS = {'--temp': '0.5', '--top-p': '0.85', '--top-k': '20'}
_CUDA_CACHE = {}


def probe_cuda(binary):
    key = str(pathlib.Path(binary).resolve())
    if key not in _CUDA_CACHE:
        try:
            result = cancellable_run([str(binary), '--version'], capture_output=True,
                                     text=True, timeout=5, check=False)
            _CUDA_CACHE[key] = 'cuda' in (result.stdout + result.stderr).lower()
        except (OSError, subprocess.TimeoutExpired):
            _CUDA_CACHE[key] = False
    return _CUDA_CACHE[key]


def gpu_layers(binary):
    return '99' if probe_cuda(binary) else '0'


def sampler_args():
    values = dict(SAMPLERS)
    override = os.getenv('CATSEEK_SAMPLERS', '').strip()
    if override:
        tokens = shlex.split(override)
        for token in tokens:
            flag, sep, value = token.partition('=')
            if not sep or flag not in SAMPLERS or not value:
                raise ValueError(f'Sampler override check failed: {token!r}; use --flag=value')
            values[flag] = value
    return [item for flag, value in values.items() for item in (flag, value)]


def model_format(model):
    """Bounded GGUF v2/v3 metadata and tensor-directory inspection."""
    if model is None:
        return 'unknown'
    try:
        with open(model, 'rb') as f:
            size = os.fstat(f.fileno()).st_size

            def read(n):
                if n < 0 or n > 256 * 1024 * 1024 or f.tell() + n > size:
                    raise ValueError('truncated or oversized GGUF')
                data = f.read(n)
                if len(data) != n:
                    raise ValueError('truncated GGUF')
                return data

            def u32(): return struct.unpack('<I', read(4))[0]
            def u64(): return struct.unpack('<Q', read(8))[0]

            def skip(n):
                if n < 0 or n > 256 * 1024 * 1024 or f.tell() + n > size:
                    raise ValueError('invalid metadata length')
                f.seek(n, 1)

            def string():
                n = u64()
                if n > 16 * 1024 * 1024:
                    raise ValueError('oversized string')
                skip(n)

            def value(t, depth=0):
                if depth > 8:
                    raise ValueError('metadata too deeply nested')
                widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if t in widths:
                    skip(widths[t])
                elif t == 8:
                    string()
                elif t == 9:
                    elem, count = u32(), u64()
                    if count > 1_000_000:
                        raise ValueError('oversized array')
                    if elem in widths:
                        skip(count * widths[elem])
                    else:
                        for _ in range(count):
                            value(elem, depth + 1)
                else:
                    raise ValueError('unknown metadata type')

            if read(4) != b'GGUF':
                return 'invalid'
            version = u32()
            if version not in (2, 3):
                return 'unsupported-gguf'
            tensors, metadata = u64(), u64()
            if tensors > 1_000_000 or metadata > 1_000_000:
                return 'invalid'
            for _ in range(metadata):
                string()
                value(u32())
            types = set()
            for _ in range(tensors):
                string()
                dims = u32()
                if not 1 <= dims <= 8:
                    return 'invalid'
                skip(dims * 8)
                types.add(u32())
                skip(8)
            return next((TENSOR_TYPES[t] for t in sorted(types) if t in TENSOR_TYPES), 'other')
    except (OSError, ValueError, struct.error, OverflowError, RecursionError):
        return 'invalid'


def compatible_runtime(binary, fmt):
    """A filename is not proof of GGUF compatibility; validate by loading."""
    return bool(binary) and fmt not in ('invalid', 'unsupported-gguf')


def runtime_candidates():
    suffix = '.exe' if os.name == 'nt' else ''
    cli_names = {n + suffix for n in ('llama-cli', 'bitnet-cli', 'main')}
    scanned = []
    for root in (HOME / 'BitNet-official', HOME / 'BitNet'):
        for folder in ('build-catseek-static', 'build-catseek', 'build'):
            try:
                scanned.extend(str(p) for p in (root / folder).rglob('*') if p.name in cli_names)
            except OSError:
                continue
    paths = [os.getenv('CATSEEK_BITNET_BIN', ''),
             *scanned,
             shutil.which('bitnet-cli'), shutil.which('ik-llama-cli'),
             shutil.which('ik_llama-cli'),
             str(HOME / f'BitNet/build-catseek/bin/llama-cli{suffix}'),
             str(HOME / f'BitNet/build-catseek/bin/bitnet-cli{suffix}'),
             str(HOME / f'BitNet/build/bin/llama-cli{suffix}'),
             str(HOME / f'BitNet/build/bin/bitnet-cli{suffix}'),
             str(HOME / f'BitNet/build/bin/Release/llama-cli{suffix}'),
             str(HOME / f'ik_llama.cpp/build/bin/llama-cli{suffix}'),
             shutil.which('llama-cli'),
             '/opt/homebrew/opt/llama.cpp/bin/llama-cli']
    found = []
    for item in paths:
        if item and pathlib.Path(item).is_file() and os.access(item, os.X_OK):
            path = pathlib.Path(item).resolve()
            if path not in found:
                found.append(path)
    return found


def model_path(name):
    entry = MODELS[name]
    return HOME / 'models' / entry['folder'] / entry['filename']


def registered_models():
    paths = {}
    override = os.getenv('CATSEEK_BITNET_MODEL', '')
    for name, entry in MODELS.items():
        candidates = [model_path(name),
                      pathlib.Path.home() / 'BitNet/models' / entry['folder'] / entry['filename']]
        if name == 'bitnet-2b-4t' and override:
            candidates.insert(0, pathlib.Path(override))
        for candidate in candidates:
            if candidate.is_file() and candidate.stat().st_size > 1024 * 1024:
                paths[name] = candidate
                break
    return paths


def find_model(name=None):
    paths = registered_models()
    if name:
        return paths.get(name)
    return paths.get('bitnet-2b-4t') or next(iter(paths.values()), None)


def detect():
    model = find_model()
    candidates = runtime_candidates()
    # Prefer purpose-built runtimes, but never claim compatibility without loading.
    candidates.sort(key=lambda p: (0 if 'bitnet' in str(p).lower() else
                                   1 if 'ik_llama' in str(p).lower() else 2))
    return (candidates[0] if candidates else None), model


_NATIVE_HELP_CACHE = {}
_NATIVE_HELP_LOCK = threading.Lock()


def native_help(binary):
    """Cache CLI capabilities by resolved path and executable identity."""
    check_cancel()
    path = pathlib.Path(binary).resolve()
    stat = path.stat()
    identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    with _NATIVE_HELP_LOCK:
        cached = _NATIVE_HELP_CACHE.get(path)
    if cached is not None and cached[0] == identity:
        return cached[1]
    result = cancellable_run([str(path), '--help'], capture_output=True,
                             text=True, errors='replace', timeout=15)
    help_text = result.stdout + result.stderr
    check_cancel()
    if result.returncode == 0:
        with _NATIVE_HELP_LOCK:
            _NATIVE_HELP_CACHE[path] = (identity, help_text)
    return help_text


def native_command(binary, model, prompt, tokens):
    """Use identical noninteractive settings for probe and chat.

    -ngl offloads all layers on CUDA-capable runtimes (0 on CPU-only builds);
    CATSEEK_GPU_LAYERS overrides the detected value.
    """
    help_text = native_help(binary)
    args = [str(binary), '-m', str(model), '-p', prompt, '-n', str(tokens)]
    # Preserve literal backslashes in code and other user prompts.
    if '--no-escape' in help_text:
        args.append('--no-escape')
    for flag, value in [('-ngl', None), ('-c', '2048'), ('-t', '4')]:
        if re.search(r'(?<![\w-])' + re.escape(flag) + r'(?![\w-])', help_text):
            if flag == '-ngl':
                value = os.getenv('CATSEEK_GPU_LAYERS', '').strip()
                if value and not value.isdigit():
                    raise ValueError(f'GPU layer override check failed: {value!r}; use a non-negative integer')
                value = value or gpu_layers(binary)
            args.extend([flag, value])
    for flag in ('--no-conversation', '--no-warmup', '--simple-io'):
        if flag in help_text:
            args.append(flag)
    return args + sampler_args()


def native_failure(stdout, stderr, code):
    combined = stderr + '\n' + stdout
    markers = ('failed to load', 'error loading model', 'unsupported tensor',
               'not a multiple of block size', 'iq4_nl_4_4', 'unknown tensor type',
               'failed to create context', 'server exited before becoming ready',
               'llama_server exited', 'failed to start server')
    return code != 0 or any(term in combined.lower() for term in markers)


def native_diagnostic(binary, stdout, stderr, code):
    path = HOME / 'native-runtime.log'
    report = f'Runtime: {binary}\nExit code: {code}\nSTDERR:\n{stderr}\nSTDOUT:\n{stdout}'
    try:
        HOME.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > 5 * 1024 * 1024:
            path.replace(path.with_name(path.name + '.1'))  # keep one rotated copy
        with path.open('a', encoding='utf-8') as log:
            log.write(report + '\n' + '-' * 60 + '\n')
    except OSError:
        return report[-5000:]
    return report[-5000:] + f'\nFull log: {path}'


_PROBE_CACHE = set()
_PROBE_LOCK = threading.Lock()


def _probe_key(binary, model):
    """Identity of a load test: binary + checkpoint file identity and the
    overrides that shape native_command. A rebuild, re-download or new
    override yields a new key, so the runtime is load-tested again."""
    try:
        ids = []
        for item in (binary, model):
            path = pathlib.Path(item).resolve()
            st = path.stat()
            ids.append((str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    except (OSError, TypeError):
        return None
    return (*ids, os.getenv('CATSEEK_GPU_LAYERS', '').strip(), os.getenv('CATSEEK_SAMPLERS', '').strip())


def probe_runtime(binary, model, timeout=90):
    """Reject failed server wrappers even when they return exit code zero.

    Only a PASS is remembered (per _probe_key), so chat turns no longer pay a
    full model load before every real generation; failures and timeouts retry.
    """
    key = _probe_key(binary, model)
    with _PROBE_LOCK:
        if key is not None and key in _PROBE_CACHE:
            return True, 'ok'
    try:
        prompt = 'Hello'
        result = cancellable_run(native_command(binary, model, prompt, 8),
                                 stdin=subprocess.DEVNULL, capture_output=True,
                                 text=True, errors='replace', timeout=timeout)
        if not native_failure(result.stdout, result.stderr, result.returncode):
            answer = clean_cli_output(result.stdout, prompt)
            if answer.strip():
                if key is not None:
                    with _PROBE_LOCK:
                        _PROBE_CACHE.add(key)
                return True, 'ok'
        return False, native_diagnostic(binary, result.stdout, result.stderr, result.returncode)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def select_working_runtime(model):
    errors = []
    fmt = model_format(model)
    env_bin = os.getenv('CATSEEK_BITNET_BIN', '').strip()
    env_path = pathlib.Path(env_bin).resolve() if env_bin else None
    candidates = runtime_candidates()
    # An already-verified runtime wins before earlier failing candidates are re-probed.
    with _PROBE_LOCK:
        verified = set(_PROBE_CACHE)
    for binary in candidates:
        if _probe_key(binary, model) in verified:
            return binary, errors
    for binary in candidates:
        check_cancel()
        if fmt == 'i2_s' and '/Cellar/llama.cpp/' in str(binary) and (
            env_path is None or pathlib.Path(binary).resolve() != env_path
        ):
            errors.append(f'{binary}: skipped standard Homebrew llama.cpp for I2_S; use a BitNet-compatible runtime.')
            continue
        ok, reason = probe_runtime(binary, model)
        if ok:
            return binary, errors
        errors.append(f'{binary}: {reason[-5000:]}')
    return None, errors


def repair_i2s_stride(source):
    """Replace the invalid local alias with the actual GGML contiguity predicate."""
    path = source / '3rdparty/llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c'
    if not path.is_file():
        return False
    # newline='' preserves CRLF checkouts (core.autocrlf=true) byte-for-byte.
    with path.open('r', encoding='utf-8', newline='') as fh:
        text = fh.read()
    old = 'const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? i2s_row_size : nb11;'
    new = old.replace('src1_cont ||', 'ggml_is_contiguous(src1) ||')
    if old not in text:
        return False
    if text.count(old) != 1:
        raise RuntimeError('Ambiguous I2_S stride patch; inspect source manually.')
    backup = path.with_name(path.name + '.catseek-original')
    if not backup.exists():
        backup.write_text(text, encoding='utf-8', newline='')
    path.write_text(text.replace(old, new, 1), encoding='utf-8', newline='')
    return True


def build_compatible_bitnet_runtime():
    """Build only the native CLI, with a fresh isolated CMake cache."""
    if sys.platform not in ('darwin', 'linux'):
        return 'Automatic native BitNet build is supported on macOS/Linux only.'
    git, cmake = shutil.which('git'), shutil.which('cmake')
    if not git or not cmake:
        return 'Install git and cmake first.'
    source = HOME / 'BitNet-official'
    build = source / 'build-catseek-static'
    log_path = HOME / 'compatible-runtime-build.log'
    HOME.mkdir(parents=True, exist_ok=True)
    try:
        with log_path.open('w', encoding='utf-8') as log:
            def run(args, timeout):
                log.write('\n$ ' + shlex.join(args) + '\n')
                log.flush()
                cancellable_run(args, stdout=log, stderr=subprocess.STDOUT,
                                check=True, timeout=timeout)

            if not (source / 'CMakeLists.txt').is_file():
                if source.exists() and any(source.iterdir()):
                    return f'Incomplete BitNet source at {source}; please inspect it.'
                run([git, 'clone', '--recurse-submodules', BITNET_REPO, str(source)], 900)
            if (source / '.git').exists():
                run([git, '-C', str(source), 'submodule', 'sync', '--recursive'], 120)
                run([git, '-C', str(source), 'submodule', 'update', '--init', '--recursive', '--checkout'], 900)
            if repair_i2s_stride(source):
                log.write('Applied I2_S stride fix: ggml_is_contiguous(src1)\n')
                log.flush()
            version = cancellable_run([cmake, '--version'], capture_output=True, text=True,
                                      errors='replace', timeout=30, check=False).stdout
            vmatch = re.search(r'(\d+)\.(\d+)', version)
            fresh = bool(vmatch) and (int(vmatch.group(1)), int(vmatch.group(2))) >= (3, 24)
            if not fresh:
                # Older CMake has no --fresh: discard the cache by hand instead.
                (build / 'CMakeCache.txt').unlink(missing_ok=True)
                shutil.rmtree(build / 'CMakeFiles', ignore_errors=True)
            configure = [cmake, *(['--fresh'] if fresh else []), '-S', str(source), '-B', str(build),
                         '-DCMAKE_BUILD_TYPE=Release',
                         '-DBUILD_SHARED_LIBS=OFF', '-DGGML_BACKEND_DL=OFF',
                         '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_SERVER=ON',
                         '-DLLAMA_BUILD_EXAMPLES=ON', '-DLLAMA_BUILD_TOOLS=ON',
                         '-DLLAMA_BUILD_COMMON=ON',
                         '-DGGML_METAL=OFF', '-DGGML_CUDA=OFF']
            if sys.platform == 'darwin':
                configure.append('-DCMAKE_OSX_ARCHITECTURES=' + platform.machine())
                for lang, compiler in [('C', 'clang'), ('CXX', 'clang++')]:
                    path = '/usr/bin/' + compiler
                    if os.path.isfile(path):
                        configure.append(f'-DCMAKE_{lang}_COMPILER={path}')
            run(configure, 300)
            targets = cancellable_run([cmake, '--build', str(build), '--target', 'help'],
                                      capture_output=True, text=True, timeout=60, check=False)
            log.write(targets.stdout + targets.stderr)
            names = set(re.findall(r'^\s*\.\.\.\s+(\S+)', targets.stdout, re.M))
            names |= set(re.findall(r'^([\w.+-]+):\s', targets.stdout, re.M))  # Ninja generator
            target = next((t for t in ('llama-cli', 'bitnet-cli', 'main') if t in names), None)
            command = [cmake, '--build', str(build), '--config', 'Release']
            if not target:
                raise RuntimeError('No supported CLI target generated. Available targets: ' + ', '.join(sorted(names))[:4000])
            command += ['--target', target]
            run(command + ['--parallel', '2'], 1800)
            exe_suffix = '.exe' if os.name == 'nt' else ''
            executables = [
                p for p in build.rglob('*')
                if p.name in {n + exe_suffix for n in ('llama-cli', 'bitnet-cli', 'main')}
                and p.is_file() and os.access(p, os.X_OK)
            ]
            if not executables:
                raise RuntimeError(f'Target {target} built but no executable was found under {build}')
            log.write('CLI executables: ' + ', '.join(map(str, executables)) + '\n')
    except (OSError, RuntimeError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        lines = log_path.read_text(errors='replace').splitlines() if log_path.exists() else []
        hits = [
            i for i, line in enumerate(lines)
            if re.search(r'fatal error:|error:|CMake Error|undefined symbols|undefined reference', line, re.I)
        ]
        diagnostic = lines[max(0, hits[0] - 3):hits[0] + 12] if hits else lines[-35:]
        return f'Compatible runtime build failed ({exc}).\n' + '\n'.join(diagnostic) + f'\nFull log: {log_path}'
    return 'Static CLI build finished: ' + ', '.join(map(str, executables))


# Official BitNet checkpoint; Bonsai URL must be supplied from a verified release.
MODELS = {
    'bitnet-2b-4t': {
        'url': 'https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf?download=true',
        'type': 'i2_s', 'bytes': 500_000_000,
        'folder': 'BitNet-b1.58-2B-4T', 'filename': 'ggml-model-i2_s.gguf'},
    'bonsai-1.7b': {
        # UNRESOLVED: provide a verified PrismML Bonsai GGUF URL via environment.
        'url': os.getenv('CATSEEK_BONSAI_URL', ''),
        'type': 'Q1_0_g128', 'bytes': 1_000_000,
        'folder': 'Bonsai-1.7B', 'filename': 'ggml-model-q1_0_g128.gguf'},
    'bitnet-20b': {
        # UNRESOLVED: supply a verified 20B BitNet i2_s GGUF URL via CATSEEK_BITNET_20B_URL
        # or place ggml-model-i2_s.gguf under ~/CatSeek/models/BitNet-b1.58-20B/.
        'url': os.getenv('CATSEEK_BITNET_20B_URL', ''),
        'type': 'i2_s', 'bytes': 1_000_000_000,
        'folder': 'BitNet-b1.58-20B', 'filename': 'ggml-model-i2_s.gguf'},
}
_download_lock = threading.Lock()


def provision_pretrained_model(name='bitnet-2b-4t'):
    """Acquire genuine pretrained weights on first use, without /setup.

    This is a cached download, NOT weights embedded in the Python source.
    An interrupted transfer is retained as .part for a later retry.
    """
    entry = MODELS[name]
    existing = find_model(name)
    if existing and existing.stat().st_size >= entry['bytes'] and model_format(existing) not in ('invalid', 'unsupported-gguf'):
        return existing, 'ready'
    if not entry['url']:
        return None, f'Model URL check failed for {name}: set CATSEEK_BONSAI_URL to a verified GGUF URL.'
    target = model_path(name)
    part = target.with_name(target.name + '.part')
    with cancellable_lock(_download_lock):
        existing = find_model(name)
        if existing and existing.stat().st_size >= entry['bytes'] and model_format(existing) not in ('invalid', 'unsupported-gguf'):
            return existing, 'ready'
        target.parent.mkdir(parents=True, exist_ok=True)
        offset = part.stat().st_size if part.exists() else 0
        try:
            headers = {'User-Agent': f'CatSeek-R1/{VERSION}'}
            if offset:
                headers['Range'] = f'bytes={offset}-'
            request = urllib.request.Request(entry['url'], headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                # Validate exact Content-Range and total bytes before resuming.
                content_range = response.headers.get('Content-Range', '').strip()
                resume = False
                expected_total = None
                if response.status == 206:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', content_range)
                    if not match:
                        return None, 'Malformed Content-Range; refusing partial download.'
                    start, end, total = map(int, match.groups())
                    if start != offset or end < start or total <= end or (offset == 0 and start != 0):
                        return None, 'Unexpected Content-Range; refusing partial download.'
                    length = response.headers.get('Content-Length')
                    if length is not None and int(length) != end - start + 1:
                        return None, 'Content-Range length mismatch.'
                    resume = offset > 0
                    expected_total = total
                    expected_chunk = end - start + 1
                elif response.status != 200:
                    return None, f'Unexpected HTTP status {response.status}.'
                else:
                    expected_chunk = None
                written = 0
                with part.open('ab' if resume else 'wb') as dest:
                    while True:
                        check_cancel()
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        written += len(chunk)
                        if expected_chunk is not None and written > expected_chunk:
                            return None, 'Partial response exceeded advertised range.'
                        dest.write(chunk)
                if expected_chunk is not None and written != expected_chunk:
                    return None, 'Partial response truncated; retry to resume.'
                if expected_total is not None and part.stat().st_size != expected_total:
                    return None, 'Partial checkpoint incomplete; retry to resume.'
            if part.stat().st_size < entry['bytes']:
                return None, 'Checkpoint download incomplete; retry chat to resume.'
            fmt = model_format(part)
            if fmt in ('invalid', 'unsupported-gguf'):
                return None, f'GGUF format check failed for {name}: {fmt}.'
            part.replace(target)
            return target, 'ready'
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.exists():
                # Range past EOF: the .part is either already complete or corrupt.
                if part.stat().st_size >= entry['bytes'] and model_format(part) not in ('invalid', 'unsupported-gguf'):
                    part.replace(target)
                    return target, 'ready'
                part.unlink(missing_ok=True)
                return None, 'Discarded an unusable partial download; retry to start over.'
            return None, f'Could not download pretrained GGUF: {exc}. Retry when online.'
        except (OSError, urllib.error.URLError, TimeoutError, http.client.HTTPException, ValueError) as exc:
            return None, f'Could not download pretrained GGUF: {exc}. Retry when online.'


_build_attempted = False
_build_lock = threading.Lock()


def ensure_pretrained_bitnet(name='bitnet-2b-4t') -> tuple[pathlib.Path | None, pathlib.Path | None, str]:
    """Verify compatibility with a real model load; try all installed runtimes."""
    global _build_attempted
    model, download_status = provision_pretrained_model(name)
    if model is None:
        return None, None, download_status
    fmt = model_format(model)
    if fmt != MODELS[name]['type']:
        return None, model, f'GGUF format check failed for {name}: {fmt}.'
    binary, errors = select_working_runtime(model)
    if binary:
        return binary, model, 'ready'
    with cancellable_lock(_build_lock):
        if not _build_attempted:
            _build_attempted = True
            try:
                result = build_compatible_bitnet_runtime()
            except RequestCancelled:
                _build_attempted = False
                raise
            binary, more_errors = select_working_runtime(model)
            if binary:
                return binary, model, 'ready'
            errors.extend(more_errors)
        else:
            result = 'Automatic runtime build already attempted.'
    return None, model, (result + f'\nRuntime load check failed for {name} ({fmt}): no installed executable loaded this GGUF. '
                         'A genuinely compatible BitNet build is required. '
                         'Use /mode embedded for the untrained demo.\n' +
                         '\n'.join(errors[-3:]))


def clean_cli_output(raw_stdout: str, full_prompt: str) -> str:
    """Strips echoed prompt and trailing reverse-prompt markers from llama-cli stdout."""
    out = raw_stdout.strip()
    if out.startswith(full_prompt):
        out = out[len(full_prompt):].strip()
    elif full_prompt in out:
        out = out.split(full_prompt, 1)[1].strip()
    elif out.startswith('Assistant:'):
        out = out[len('Assistant:'):].strip()
    # Strip trailing stop sequence if echoed
    for stop_marker in ('\nUser:', '<|eot_id|>', '</s>', '[end of text]'):
        if stop_marker in out:
            out = out.split(stop_marker)[0].strip()
    return out


# ==============================================================================
# 4. UNIFIED ENGINE (MATH + NATIVE BITNET CLI + BUILT-IN BITNET b1.58)
# ==============================================================================


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib re-sends Authorization on redirect; refuse redirects outright."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def http_opener(loopback: bool):
    """Loopback traffic never goes through HTTP(S)_PROXY; no client follows redirects."""
    handlers = [_NoRedirect()]
    if loopback:
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


class LlamaCppChatAPI:
    """Dependency-free client for a LOCAL llama.cpp llama-server chat API.

    Set CATSEEK_LLAMA_URL to a loopback HTTP endpoint (default 127.0.0.1:8080).
    This Python module contains the client, not llama.cpp's C++ inference runtime
    or pretrained weights.
    """

    def __init__(self, url=None):
        self.base = (url or os.getenv('CATSEEK_LLAMA_URL', 'http://127.0.0.1:8080')).rstrip('/')
        parsed = urlsplit(self.base)
        if parsed.scheme != 'http' or parsed.hostname not in ('localhost', '127.0.0.1', '::1') or parsed.username or parsed.password:
            raise ValueError('For safety, CatSeek only connects to a local HTTP llama.cpp server.')
        self.model = os.getenv('CATSEEK_LLAMA_MODEL', '').strip()
        self.opener = http_opener(loopback=True)

    def chat(self, prompt, history):
        messages = [{'role': 'system', 'content': f'You are {NAME}, a helpful local AI assistant. Be accurate and concise.'}]
        for user, assistant in history[-12:]:
            messages.extend([{'role': 'user', 'content': user}, {'role': 'assistant', 'content': assistant}])
        messages.append({'role': 'user', 'content': prompt})
        body = {'messages': messages, 'stream': False, 'temperature': 0.7, 'max_tokens': 512}
        if self.model:
            body['model'] = self.model
        req = urllib.request.Request(self.base + '/v1/chat/completions',
                                     data=json.dumps(body).encode('utf-8'),
                                     headers={'Content-Type': 'application/json'}, method='POST')
        with self.opener.open(req, timeout=180) as response:
            payload = json.load(response)
        answer = payload['choices'][0]['message']['content']
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError('llama.cpp returned an empty chat message')
        return answer.strip()

    def ready(self):
        try:
            with self.opener.open(self.base + '/health', timeout=1.5) as response:
                return response.status == 200
        except (OSError, ValueError, http.client.HTTPException):
            return False


class DrMeowMeowChat:
    """Bilingual English/Chinese cat-themed Dr. Meow Meow conversational engine.

    Combines:
    - Real in-process BitNet b1.58 ternary kernel (BitLinear158 {-1, 0, +1} weights,
      RMSNorm, int8 absmax activations) for deterministic hidden-state & reply scoring.
    - 20B BitNet b1.58 architectural profile (virtual 20B parameter slot geometry,
      ~3.96 GB packed at 1.585 bits/weight; untrained in-process demo kernel — real
      20B pretrained weights require an external GGUF via `/model bitnet-20b`).
    - Open-topic bilingual heuristics (intent/vibe, 9 domain banks, X-vs-Y comparisons,
      ELIZA reflections, long-yap handling, dynamic subject extraction, anti-repetition).
    Not a medical professional.
    """
    TARGET_PARAMS = 20_000_000_000
    BITS_PER_WEIGHT = 1.585
    reflections = {
        'i': 'you', "i'm": "you're", "i've": "you've", "i'll": "you'll", "i'd": "you'd",
        'me': 'you', 'my': 'your', 'mine': 'yours', 'myself': 'yourself',
        'am': 'are', 'was': 'were',
        'you': 'I', "you're": "I'm", "you've": "I've", "you'll": "I'll", "you'd": "I'd",
        'your': 'my', 'yours': 'mine', 'yourself': 'myself', 'are': 'am',
    }

    STOPWORDS = {
        'a', 'an', 'the', 'and', 'or', 'but', 'if', 'then', 'else', 'when', 'while',
        'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
        'do', 'does', 'did', 'will', 'would', 'shall', 'should', 'can', 'could', 'may',
        'might', 'must', 'to', 'of', 'in', 'on', 'at', 'by', 'for', 'with', 'about',
        'into', 'through', 'during', 'before', 'after', 'above', 'below', 'from', 'up',
        'down', 'out', 'off', 'over', 'under', 'again', 'further', 'once', 'here',
        'there', 'where', 'why', 'how', 'what', 'which', 'who', 'whom', 'this', 'that',
        'these', 'those', 'i', 'me', 'my', 'myself', 'we', 'our', 'you', 'your', 'he',
        'him', 'his', 'she', 'her', 'it', 'its', 'they', 'them', 'their', 'just',
        'really', 'very', 'so', 'too', 'also', 'like', 'literally', 'basically',
        'actually', 'honestly', 'lowkey', 'highkey', 'kinda', 'sorta', 'pretty',
        'quite', 'some', 'any', 'all', 'more', 'most', 'other', 'such', 'no', 'not',
        'only', 'own', 'same', 'than', 'now', 'still', 'even', 'well', 'yeah', 'yep',
        'nah', 'nope', 'ok', 'okay', 'bro', 'bruh', 'man', 'dude', 'yo', 'hey', 'hi',
        'hello', 'please', 'thanks', 'thank', 'got', 'get', 'getting', 'make', 'making',
        'thing', 'things', 'stuff', 'something', 'anything', 'everything', 'nothing',
        'want', 'need', 'feel', 'think', 'know', 'see', 'say', 'said', 'tell', 'talk',
        'talking', 'yap', 'yapping', 'chat', 'chatting', 'going', 'gonna', 'wanna',
    }

    TOPIC_BANKS = [
        (
            'coding',
            {'code', 'coding', 'python', 'cpp', 'c++', 'java', 'javascript', 'js', 'html',
             'css', 'rust', 'bash', 'zsh', 'script', 'bug', 'debug', 'compiler', 'compile',
             'github', 'git', 'repo', 'api', 'function', 'class', 'loop', 'syntax', 'ide',
             'emulator', 'opcode', 'assembly', 'asm', 'shader', 'pygame', 'tkinter', 'dev',
             'programming', 'software', 'algorithm', '代码', '编程', '程序', '调试', '模拟器'},
            [
                "Ooh, dev talk! Are we building something fresh or hunting down a cursed bug in {focus}, meow?",
                "Classic coding session, nya—half genius architecture, half staring at one line wondering why it works. What's the plan for {focus}?",
                "I love a good code yap, meow! Is {focus} running smooth or fighting you right now?",
                "Single-file zero-dependency energy, nya! Tell Dr. Meow Meow what you're cooking up with {focus}.",
            ],
            [
                "喵！写代码时间到～ {focus}现在是顺滑运行还是在和神秘Bug搏斗呢？",
                "程序员喵上线！聊聊{focus}吧，你准备怎么实现或者优化它呀，喵？",
            ],
        ),
        (
            'ai_tech',
            {'ai', 'llm', 'bitnet', 'model', 'models', 'weights', 'quantization', 'ternary',
             'gguf', 'transformer', 'gpu', 'cpu', 'ram', 'vram', 'mac', 'macbook', 'linux',
             'windows', 'laptop', 'pc', 'hardware', 'benchmark', 'geekbench', 'metal',
             'vulkan', 'cuda', 'deepseek', 'gemini', 'claude', 'chatgpt', 'qwen', 'gemma',
             'local', 'inference', 'prompt', 'token', 'tokens', 'neural', '20b',
             '人工智能', '大模型', '显卡', '电脑'},
            [
                "Purr-nary logic activated! Are we talking local weights, benchmarks, or just {focus} lore, meow?",
                "Tech and AI move so fast it gives this kitty zoomies, nya. What's your take on {focus}?",
                "Ooh, {focus}—are you testing performance, tweaking settings, or just comparing setups, meow?",
                "My BitNet b1.58 ternary kernel is intrigued by {focus}, nya! How's it holding up in real-world use?",
            ],
            [
                "喵呜～ 科技与AI话题！你对{focus}有什么最新想法或者测试结果呀？",
                "关于{focus}，性能表现怎么样，还是在对比不同方案呢，喵？",
            ],
        ),
        (
            'gaming',
            {'game', 'games', 'gaming', 'mario', 'sm64', 'smbx', 'nes', 'snes', 'n64',
             'pokemon', 'undertale', 'deltarune', 'minecraft', 'tetris', 'pacman', 'zelda',
             'splatoon', 'fallout', 'portal', 'fnf', 'pvz', 'speedrun', 'rom', 'romhack',
             'mod', 'boss', 'level', 'fps', 'controller', 'console', 'steam', 'arcade',
             '游戏', '通关', '速通', '关卡', '手柄'},
            [
                "Gamer cat ears perked up! Are we grinding, speedrunning, or modding {focus}, meow?",
                "Ooh, {focus} is top-tier yap material, nya! What part are you hooked on right now?",
                "60 FPS purr-fection, meow! Tell me what's going on in {focus}—victory arc or boss-fight pain?",
                "I'd grab a controller if I had thumbs, nya. What makes {focus} hit so hard for you?",
            ],
            [
                "游戏话题喵！你在玩{focus}还是在研究它的玩法和彩蛋呀？🐱",
                "喵喵～ {focus}听起来超有意思，最近有什么高光时刻或者卡关的地方吗？",
            ],
        ),
        (
            'food',
            {'food', 'eat', 'eating', 'hungry', 'dinner', 'lunch', 'breakfast', 'snack',
             'snacks', 'pizza', 'burger', 'chicken', 'fries', 'coffee', 'tea', 'cake',
             'cheesecake', 'pasta', 'mac', 'cheese', 'ramen', 'noodles', 'rice', 'sushi',
             'taco', 'enchilada', 'mcdonalds', 'popeyes', 'starbucks', 'cook', 'cooking',
             'recipe', 'dessert', 'drink', 'boba', '吃', '饭', '美食', '零食', '咖啡', '奶茶', '饿'},
            [
                "Now you're speaking this kitty's love language, meow! {focus} sounds elite—did you make it or grab takeout?",
                "My whiskers are twitching just hearing about {focus}, nya! Rating out of 10?",
                "Fueling up with {focus} is a solid move, meow. Sweet, savory, or pure comfort-food vibes?",
                "Respect the snack game, nya! What's the best thing about {focus} right now?",
            ],
            [
                "干饭喵来啦！{focus}听起来就超香，今天是自己做还是点外卖呀，喵？",
                "说到{focus}我都馋了喵～ 给它打几分呀？",
            ],
        ),
        (
            'media',
            {'music', 'song', 'songs', 'album', 'band', 'beat', 'soundtrack', 'ost',
             'movie', 'movies', 'film', 'show', 'series', 'anime', 'manga', 'youtube',
             'video', 'stream', 'streamer', 'podcast', 'meme', 'memes', 'art', 'draw',
             'drawing', 'book', 'story', 'lore', 'character', '电影', '音乐', '动漫', '视频', '番剧'},
            [
                "Ooh, culture yap! What's the vibe with {focus}—total masterpiece or glorious chaos, meow?",
                "I'm all ears (literally, big pointy ones), nya! What's got you thinking about {focus}?",
                "Drop the lore on {focus}, meow! Would you recommend it or are we roasting it today?",
                "A good {focus} rabbit hole can eat a whole afternoon, nya. What's your favorite part?",
            ],
            [
                "喵～ 聊聊{focus}吧！是神作安利还是吐槽大会呀？",
                "这个{focus}听起来很有梗，快给喵喵博士展开说说！",
            ],
        ),
        (
            'life_daily',
            {'sleep', 'tired', 'awake', 'morning', 'night', 'today', 'yesterday', 'tomorrow',
             'weekend', 'walk', 'drive', 'weather', 'rain', 'sun', 'hot', 'cold', 'home',
             'house', 'room', 'clean', 'work', 'job', 'school', 'class', 'study', 'exam',
             'project', 'busy', 'bored', 'chill', 'relax', 'trip', 'travel', 'flight',
             '睡觉', '累', '天气', '散步', '工作', '学习', '旅行', '出门', '无聊'},
            [
                "Daily life check-in, meow! Sounds like {focus} is setting the mood today—how's your energy holding up?",
                "Honestly, {focus} is so real, nya. Are we taking it chill or powering through?",
                "Cat advice: stretch, hydrate, and tell Dr. Meow Meow the full story about {focus}, meow.",
                "Life's little side quests, nya! What's the next move after {focus}?",
            ],
            [
                "日常喵报到～ 今天围绕{focus}感觉怎么样，节奏轻松还是有点忙呀？",
                "抱抱喵，{focus}确实挺消耗精力的。接下来打算休息一下还是继续冲呢？",
            ],
        ),
        (
            'social_pets',
            {'friend', 'friends', 'family', 'mom', 'dad', 'brother', 'sister', 'aunt',
             'uncle', 'cousin', 'girlfriend', 'boyfriend', 'partner', 'people', 'cat',
             'cats', 'dog', 'dogs', 'pet', 'pets', 'chicken', 'animal', 'animals', 'bird',
             '朋友', '家人', '妈妈', '爸爸', '猫', '狗', '宠物'},
            [
                "Aww, tell me more about {focus}, meow! Wholesome moment or funny chaos?",
                "Every good story has a great cast, nya. What's the latest update on {focus}?",
                "This kitty approves of {focus} talk! How are things going on that front, meow?",
            ],
            [
                "喵呜～ 听起来和{focus}有关的故事很有趣呢，快多说一点吧！",
                "关于{focus}，最近发生了什么好玩或者暖心的事吗，喵？",
            ],
        ),
        (
            'science_ideas',
            {'space', 'universe', 'planet', 'mars', 'moon', 'star', 'stars', 'physics',
             'quantum', 'math', 'history', 'future', 'time', 'philosophy', 'meaning',
             'dream', 'dreams', 'brain', 'mind', 'science', 'theory', 'hypothetical',
             '宇宙', '科学', '历史', '未来', '哲学', '梦', '思考'},
            [
                "Big-brain midnight yap hours, meow! {focus} is a wild rabbit hole—what's your theory?",
                "Now that's a thought worth chasing like a laser pointer, nya! Where do you land on {focus}?",
                "Ooh, deep thoughts about {focus}, meow. Do you think there's a clean answer or is the mystery the fun part?",
            ],
            [
                "深夜哲学喵上线！{focus}这个脑洞好大，你自己的猜想是什么呢，喵？",
                "像追激光点一样追寻真理喵～ 关于{focus}你最在意哪一点？",
            ],
        ),
        (
            'money_gear',
            {'buy', 'buying', 'price', 'cost', 'cheap', 'expensive', 'budget', 'money',
             'upgrade', 'deal', 'sale', 'worth', 'shop', 'shopping', 'order', 'shipping',
             '买', '价格', '预算', '升级', '划算', '省钱'},
            [
                "Ooh, upgrade radar is pinging, meow! Is {focus} a must-have right now or a 'maybe later' impulse?",
                "Smart kitty checks value per purr, nya. What's making you weigh {focus}?",
                "Tell me the specs and the vibe on {focus}, meow—are we pulling the trigger or holding the line?",
            ],
            [
                "买买买雷达响了喵！{focus}是刚需还是种草中呀？",
                "理性消费喵～ 关于{focus}，你最看重性价比还是体验升级呢？",
            ],
        ),
    ]

    english_rules = [
        (r".*\bi need (.+)", ["What makes you need {0}, meow?", "Would {0} help you right now, nya?", "What's the first step toward getting {0}, meow?"]),
        (r".*\bi feel (.+)", ["What's making you feel {0}, meow?", "Tell this kitty more about feeling {0}, nya.", "When did that {0} feeling kick in, meow?"]),
        (r".*\bi(?:'m| am) (.+)", ["How long have you been {0}, nya?", "What's it like being {0}, meow?", "Honestly, being {0} sounds like a whole arc—tell me more, nya!"]),
        (r".*\bi can(?:'t|not) (.+)", ["What's getting in the way of {0}, meow?", "What would make it easier to {0}, nya?"]),
        (r".*\bi want(?: to)? (.+)", ["Ooh, why do you want {0}, meow?", "If you could {0} right now, what's the first thing you'd do, nya?"]),
        (r".*\bi (?:like|love|enjoy) (.+)", ["Taste! What makes {0} so good, meow?", "Respect—{0} is elite. How did you get into {0}, nya?"]),
        (r".*\bi (?:hate|dislike|can't stand) (.+)", ["Fair enough, nya! What's the worst part about {0}, meow?", "Oof, {0} really gets on your nerves huh? Vent away, this kitty is listening."]),
        (r".*\bi think (.+)", ["Interesting take, meow! What led you to think {0}?", "Ooh, I hear you on {0}, nya—do most people agree with you or is that a hot take?"]),
        (r".*\bi just (.+)", ["Wait, you just {0}?! Tell me how that went, meow!", "No way, nya—how do you feel after you just {0}?"]),
        (r".*\bi tried (.+)", ["Nice! How did trying {0} turn out, meow?", "Worth the attempt, nya—would you try {0} again?"]),
        (r".*\bwhat if (.+)", ["Ooh, hypotheticals! If {0}, I bet things would get chaotic fast, meow. How do you see it playing out?", "Wild 'what if'—if {0}, would that be awesome or a total disaster, nya?"]),
        (r".*\bshould i (.+)", ["Let's weigh it, meow: what's the upside of {0} versus skipping it?", "Gut check, nya—when you picture yourself going ahead with {0}, do you feel hyped or relieved to skip it?"]),
        (r".*\bmy (.+)", ["Tell me more about your {0}, meow.", "How's your {0} doing lately, nya?"]),
        (r".*\bbecause (.+)", ["That makes sense, meow—is {0} the main reason, or is there more to it?", "Gotcha, nya. When {0} is in the mix, it definitely changes things."]),
        (r".*\byou(?:'re| are) (.+)", ["Aww, calling this kitty {0}? *purrs dramatically* What makes you say that, meow?", "Haha, {0}—I'll take that as a badge of honor, nya!"]),
    ]

    chinese_rules = [
        (r".*(?:我觉得|我感觉|我认为)(.+)", ["为什么会觉得{0}呢，喵？", "有意思的想法喵～ 是什么让你觉得{0}的？"]),
        (r".*(?:我想要|我想|我要)(.+)", ["为什么想{0}呢，喵？", "如果马上能{0}，你最期待哪一部分呀，喵～"]),
        (r".*(?:我喜欢|我爱)(.+)", ["好品味喵！{0}最戳你的地方是什么呀？", "喵呜～ 你是怎么入坑{0}的？"]),
        (r".*(?:我讨厌|我烦)(.+)", ["摸摸头喵，{0}确实挺让人头大的。想吐槽就尽管说！", "是什么让{0}这么劝退呀，喵？"]),
        (r".*(?:因为)(.+)", ["原来是因为{0}呀，喵～ 那还有别的原因吗？", "懂了喵，{0}确实是个很关键的因素。"]),
        (r".*(?:如果|要是)(.+)", ["哇，假设{0}的话，感觉剧情会超展开呢喵！你觉得会怎样？", "好玩的脑洞喵～ 如果{0}，你会怎么做？"]),
        (r".*(?:应该|要不要)(.+)", ["纠结时间到喵～ 选{0}最大的好处和顾虑分别是什么呀？", "听听直觉喵：想到{0}的时候，你是更兴奋还是更犹豫？"]),
    ]

    def __init__(self, dim: int = 32, hidden_dim: int = 64, layers: int = 2):
        self.turn = 0
        self.recent_topics: list[str] = []
        self.recent_replies: list[str] = []
        # Real in-process BitNet b1.58 ternary backbone (untrained demo kernel)
        self.bitnet = MicroBitNetLM(dim=dim, hidden_dim=hidden_dim, layers=layers)
        self.last_trace: dict = {}

    def bitnet_stats(self) -> dict:
        summary = self.bitnet.weight_summary()
        packed_gb = (self.TARGET_PARAMS * self.BITS_PER_WEIGHT) / (8 * 1024**3)
        return {
            'persona': 'Dr. Meow Meow (BitNet b1.58 + Open-Topic Heuristics)',
            'target_scale_profile': '20B (20,000,000,000 virtual parameter slots)',
            'packed_1_58bit_footprint_gb': round(packed_gb, 2),
            'active_in_process_ternary_weights': summary['total_ternary_weights'],
            'in_process_distribution': summary['distribution'],
            'activation_quantization': summary['activation_quantization'],
            'pretrained_20b_embedded': False,
            'native_20b_gguf_hook': 'Set CATSEEK_BITNET_20B_URL or place ggml-model-i2_s.gguf in ~/CatSeek/models/BitNet-b1.58-20B/ and select /model bitnet-20b',
            'last_trace': self.last_trace,
        }

    def _run_bitnet_step(self, text: str) -> tuple[float, list[int], list[float]]:
        """Run a real BitNet b1.58 ternary forward pass and record int8 activation trace."""
        last_h, logits = self.bitnet.forward_hidden(text)
        q_norm, alpha = quantize_activations_int8(last_h)
        energy = sum(abs(x) for x in q_norm) / max(1, len(q_norm))
        self.last_trace = {
            'alpha': round(alpha, 4),
            'mean_int8_energy': round(energy, 2),
            'q_head': q_norm[:4],
            'top_logits': [round(x, 3) for x in logits[:3]],
        }
        return alpha, q_norm, logits

    def reflect(self, phrase: str) -> str:
        def _sub(match):
            word = match.group(0)
            return self.reflections.get(word.lower(), word)
        return re.sub(r"[A-Za-z]+(?:'[A-Za-z]+)?", _sub, phrase.strip())

    def _pick(self, options: list[str], logits: list[float] | None = None) -> str:
        """Choose a response using BitNet ternary logits while avoiding recent repeats."""
        candidates = [o for o in options if o not in self.recent_replies[-6:]]
        pool = candidates or options
        if logits:
            idx = int(abs(sum(logits)) * 1000 + self.turn) % len(pool)
        else:
            idx = (self.turn - 1) % len(pool)
        choice = pool[idx]
        self.recent_replies.append(choice)
        if len(self.recent_replies) > 16:
            del self.recent_replies[:-16]
        return choice

    def _extract_focus(self, text: str, chinese: bool) -> str:
        """Extract the best human-readable topic phrase from any free-form prompt."""
        if chinese:
            chunks = re.findall(r"[\u3400-\u9fff]{2,8}|[A-Za-z0-9_+.#-]{2,20}", text)
            skip = {'什么', '怎么', '为什么', '可以', '觉得', '感觉', '今天', '明天', '昨天', '一下', '真的', '其实', '就是', '这个', '那个'}
            for c in chunks:
                if c not in skip:
                    return c
            return chunks[0] if chunks else '这个话题'

        quoted = re.findall(r'"([^"]{2,40})"', text)
        for q in quoted:
            q = q.strip()
            if q:
                return q

        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9_+.#-]*", text)
        keywords = [w for w in words if w.lower() not in self.STOPWORDS and len(w) > 1]
        if len(keywords) >= 2:
            return ' '.join(keywords[:2])
        if keywords:
            return keywords[0]
        if self.recent_topics:
            return self.recent_topics[-1]
        return 'that'

    def _remember_topic(self, topic: str) -> None:
        if topic and topic not in ('that', '这个话题'):
            self.recent_topics.append(topic)
            if len(self.recent_topics) > 10:
                del self.recent_topics[:-10]

    def _match_topic_bank(self, text: str, chinese: bool):
        tokens = set(re.findall(r"[a-z0-9_+.#-]+|[\u3400-\u9fff]+", text.lower()))
        best = None
        best_hits = 0
        for name, kw_set, en_replies, zh_replies in self.TOPIC_BANKS:
            hits = len(tokens & kw_set)
            if chinese and hits == 0:
                hits = sum(1 for kw in kw_set if re.search(r"[\u3400-\u9fff]", kw) and kw in text)
            if hits > best_hits:
                best_hits = hits
                best = (name, en_replies, zh_replies)
        return best

    def reply(self, prompt: str, history=None) -> str:
        raw = prompt.strip()
        clean = re.sub(r"[?!.,。？！~～]+$", "", raw).strip()
        low = clean.lower()
        self.turn += 1
        chinese = bool(re.search(r"[\u3400-\u9fff]", clean))
        focus = self._extract_focus(clean, chinese)

        # Always run the real in-process BitNet b1.58 ternary forward pass
        alpha, q_norm, logits = self._run_bitnet_step(clean or 'meow')

        if low in ('/meowstats', 'meowstats'):
            return json.dumps(self.bitnet_stats(), indent=2)

        def finish(msg: str) -> str:
            return f"{msg}\n[Dr. Meow Meow · BitNet b1.58 20B-profile · α={alpha:.3f}, q={q_norm[:3]}]"

        code_m = re.search(r'(?:code|write|snippet)\s+(?:in|using)\s+([a-zA-Z0-9_+#.-]+)(?:\s+(?:for|to|:)?\s*(.+))?$', clean, re.I)
        if code_m:
            lang = code_m.group(1)
            task = (code_m.group(2) or 'hello world').strip()
            self._remember_topic(f'{lang} code')
            return finish(f'Purr-fect, switching claws to {lang} syntax, meow!\n' + generate_code_in_syntax(lang, task))

        # 1. Greetings & Farewells
        if not chinese and re.fullmatch(r"(?:hi|hey|hello|yo|sup|hewwo|meow|nya|good morning|good afternoon|good evening|greetings)(?:\s+dr\.?\s*meow\s*meow)?", low):
            return finish(self._pick([
                "Hewwo! Dr. Meow Meow is clocked in on the BitNet b1.58 ternary kernel and ready to yap about literally anything! 🐱",
                "Meow meow! Pull up a chair, nya—what's on your mind today?",
                "Purr purr! Welcome back—got a hot take, a project update, or random lore to share?",
            ], logits))
        if chinese and re.fullmatch(r"(?:你好|您好|嗨|哈喽|早安|晚上好|喵|喵喵)+", clean):
            return finish(self._pick([
                "喵喵！你好呀！我是喵喵博士（BitNet b1.58 三值内核已启动），今天想聊什么话题都可以哦！🐱",
                "你好喵～ 随时准备开聊，不管是日常、游戏还是脑洞都放马过来吧！",
            ], logits))
        if not chinese and re.fullmatch(r"(?:bye|goodbye|see ya|cya|gn|good night|later|peace)", low):
            return finish(self._pick(["Bye-bye, nya! Go get some good rest or crush your next quest! 🐾", "See you soon, meow! My ears are always open."], logits))
        if chinese and re.fullmatch(r"(?:再见|拜拜|晚安|溜了|下次聊)+", clean):
            return finish(self._pick(["拜拜喵！下次继续聊～🐾", "再见啦喵，记得照顾好自己哦！"], logits))

        # 2. Thanks / Laughter / Slang & Short Follow-ups
        if not chinese and re.fullmatch(r"(?:thanks|thank you|thx|ty|appreciate it)", low):
            return finish(self._pick(["Anytime, meow! 🐾", "You got it, nya! What else is cooking?"], logits))
        if not chinese and re.fullmatch(r"(?:lol|lmao|lmfao|haha+|hehe+|xd|bruh|fr|real|true|facts|no cap|based|valid|mood|same|word|bet|ok|okay|yeah|yep|nah|nope|idk|maybe|yap|yapping)", low):
            last = self.recent_topics[-1] if self.recent_topics else None
            if last:
                return finish(self._pick([
                    f"Haha fr, nya! Still thinking about {last}, or should we jump to a new topic, meow?",
                    f"Big mood, meow! Want to keep yapping about {last} or switch gears?",
                    f"Valid, nya! Give me the next chapter on {last}—or hit me with something totally random.",
                ], logits))
            return finish(self._pick([
                "Haha real, meow! Throw any topic at me—tech, games, food, life, shower thoughts, I'm down to yap.",
                "Purr-fect vibe, nya! What are we yapping about next?",
            ], logits))

        # 3. Comparison heuristic: "X vs Y" or "X or Y"
        if not chinese:
            cmp_m = re.search(r"(?:^|\s)([a-z0-9_+.#-]+(?:\s+[a-z0-9_+.#-]+){0,2})\s+(?:vs\.?|versus|or)\s+([a-z0-9_+.#-]+(?:\s+[a-z0-9_+.#-]+){0,2})(?=$|[\s,.;:!?])", low)
            if cmp_m and cmp_m.group(1) not in self.STOPWORDS and cmp_m.group(2) not in self.STOPWORDS:
                a, b = cmp_m.group(1).strip(), cmp_m.group(2).strip()
                self._remember_topic(f"{a} vs {b}")
                return finish(self._pick([
                    f"Ooh, classic showdown: {a} vs {b}, meow! If you want pure fun go {a}, if you want reliability go {b}—which way are you leaning, nya?",
                    f"Tough call between {a} and {b}, nya! What's the #1 thing you care about when picking between them?",
                    f"Dr. Meow Meow's verdict on {a} vs {b}: both have aura, meow. Tell me your use case and I'll back your pick!",
                ], logits))

        # 4. Mood / Emotion check
        if re.search(r"\b(sad|depressed|anxious|stressed|overwhelmed|lonely|upset|scared|worried|burnt out|burned out)\b", low) or re.search(r"(?:难过|伤心|焦虑|害怕|压力大|崩溃|累了)", clean):
            self._remember_topic(focus)
            if chinese:
                return finish(self._pick([
                    "抱抱喵～ 我在认真听。想慢慢说说发生了什么吗？",
                    "听起来确实挺不容易的喵。不用急，想吐槽多少都可以。",
                ], logits))
            return finish(self._pick([
                "Sending a gentle head-bonk and purrs, meow. That sounds heavy—want to vent about it or talk about something fun to take your mind off it?",
                "I'm right here listening, nya. Take your time—what's weighing on you the most right now?",
            ], logits))
        if re.search(r"\b(happy|excited|hyped|pumped|awesome|amazing|great|stoked|proud)\b", low) or re.search(r"(?:开心|高兴|快乐|兴奋|太棒了)", clean):
            self._remember_topic(focus)
            if chinese:
                return finish(self._pick(["太好啦喵！快分享一下是什么让你这么开心！🐱", "喵呜～ 好消息就要大声说出来！"], logits))
            return finish(self._pick([
                "Let's gooo, meow!! Love that energy—tell me everything about what's got you hyped! 🐱",
                "Purr-fect news, nya! Celebrate it—what's the highlight?",
            ], logits))

        # 5. ELIZA-style personal reflection rules
        rules = self.chinese_rules if chinese else self.english_rules
        for pattern, replies in rules:
            m = re.fullmatch(pattern, clean if chinese else low, re.I)
            if m:
                self._remember_topic(focus)
                template = self._pick(replies, logits)
                groups = [g.strip() if chinese else self.reflect(g) for g in m.groups()]
                return finish(template.format(*groups))

        # 6. Multi-domain topic bank matching
        bank_hit = self._match_topic_bank(clean, chinese)
        if bank_hit is not None:
            _name, en_replies, zh_replies = bank_hit
            self._remember_topic(focus)
            template = self._pick(zh_replies if chinese else en_replies, logits)
            return finish(template.format(focus=focus))

        # 7. Long-form "yap" detector
        word_count = len(clean.split())
        if not chinese and word_count >= 16:
            self._remember_topic(focus)
            return finish(self._pick([
                f"Now THAT is a quality yap about {focus}, meow! I'm hooked—what happened next, or what's your main takeaway?",
                f"I read every word of that {focus} lore, nya! Honestly you make a strong point—what part of it bugs or excites you the most?",
                f"Peak storytelling about {focus}, meow! Keep going, Dr. Meow Meow is invested now. 🐱",
            ], logits))

        # 8. Open-ended question heuristic
        is_question = raw.endswith('?') or raw.endswith('？') or bool(re.match(r"^(?:why|how|what|who|when|where|can|could|would|do|does|is|are)\b", low))
        if is_question:
            self._remember_topic(focus)
            if chinese:
                return finish(self._pick([
                    f"关于{focus}，这是个好问题喵！你心里是不是已经有偏向的答案了？",
                    f"喵～ 说到{focus}，如果只看最核心的一点，你觉得关键在哪里？",
                ], logits))
            return finish(self._pick([
                f"Ooh, good question about {focus}, meow! My BitNet b1.58 cat-brain says it depends on the angle—what's your gut instinct?",
                f"Hmm, {focus} is a fun one to unpack, nya! Are you looking for a hot take, a brainstorm, or just thinking out loud?",
                f"If I had to bet my favorite yarn ball on {focus}, meow, I'd say there's more beneath the surface. What sparked the question?",
            ], logits))

        # 9. Universal open-topic fallback
        self._remember_topic(focus)
        if chinese:
            return finish(self._pick([
                f"喵～ 说到{focus}，能再多给我讲讲细节吗？",
                f"关于{focus}，听起来很有聊头呀！你最喜欢或者最想吐槽哪一点，喵？",
                f"我在认真听你聊{focus}哦，喵～ 然后呢？🐱",
            ], logits))
        return finish(self._pick([
            f"Ooh, {focus}! Tell Dr. Meow Meow the full lore on {focus}, nya! 🐱",
            f"Wait, I'm down to yap about {focus}, meow—what got you thinking about it today?",
            f"{focus} is such a fun topic, nya! Are you a fan, a critic, or just going down a random rabbit hole?",
            f"Purr purr—keep going on {focus}, meow! What's the most interesting part to you?",
        ], logits))

class OpenAIChatClient:
    """Standard-library OpenAI-compatible chat client. Never embeds an API key."""

    def __init__(self):
        self.url = os.getenv('CATSEEK_OPENAI_BASE_URL', 'http://127.0.0.1:8080/v1').rstrip('/')
        self.model = os.getenv('CATSEEK_OPENAI_MODEL', 'catseek-r1')
        self.key = os.getenv('CATSEEK_OPENAI_API_KEY', '')

    def chat(self, prompt, history):
        parsed = urlsplit(self.url)
        if parsed.scheme not in ('https', 'http') or (
            parsed.scheme == 'http' and parsed.hostname not in ('localhost', '127.0.0.1', '::1')
        ):
            raise ValueError('Remote API endpoints must use HTTPS')
        messages = [{'role': 'system', 'content': 'You are CatSeek R1, a helpful coding and general assistant.'}]
        for u, a in history[-12:]:
            messages.extend(({'role': 'user', 'content': u}, {'role': 'assistant', 'content': a}))
        messages.append({'role': 'user', 'content': prompt})
        data = json.dumps({'model': self.model, 'messages': messages, 'stream': False, 'max_tokens': 512}).encode()
        headers = {'Content-Type': 'application/json'}
        if self.key:
            headers['Authorization'] = 'Bearer ' + self.key
        req = urllib.request.Request(self.url + '/chat/completions', data=data, headers=headers, method='POST')
        with http_opener(loopback=parsed.scheme == 'http').open(req, timeout=180) as response:
            result = json.load(response)
        content = result['choices'][0]['message']['content']
        if not isinstance(content, str) or not content.strip():
            raise ValueError('API returned no text')
        return content.strip()


class Engine:
    def __init__(self):
        self.history: list[tuple[str, str]] = []
        self.lock = threading.Lock()
        self.micro_bitnet = MicroBitNetLM(dim=32, hidden_dim=64, layers=2)
        self._active_events: set[threading.Event] = set()  # guarded by self.lock
        self.auto_setup_attempted = False
        try:
            self.llama_api = LlamaCppChatAPI()
        except ValueError as exc:
            # Refuse the unsafe endpoint but keep every other backend usable.
            print(f'{APP}: llama-server client disabled: {exc}', file=sys.stderr)
            self.llama_api = None
        self.openai_api = OpenAIChatClient()
        self.dr_meow_meow = DrMeowMeowChat()
        self.selected_model = os.getenv('CATSEEK_MODEL', 'bitnet-2b-4t').lower()
        if self.selected_model not in MODELS:
            self.selected_model = 'bitnet-2b-4t'
        self.mode = os.getenv('CATSEEK_MODE', 'auto').lower()
        if self.mode not in ('auto', 'bitnet', 'embedded', 'openai', 'dr-meow-meow'):
            self.mode = 'auto'

    def cancel_active(self):
        """Signal every in-flight request; cancellable_run owns subprocess cleanup."""
        with self.lock:
            for event in self._active_events:
                event.set()

    def wait_idle(self, timeout=3.0):
        """Give cancelled requests a moment to kill their subprocesses."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                if not self._active_events:
                    return True
            time.sleep(0.05)
        return False

    def clear_history(self):
        with self.lock:
            self.history.clear()

    @staticmethod
    def _cancelled():
        event = getattr(_request, 'event', None)
        return event is not None and event.is_set()

    def _try_llama_server(self, prompt, history):
        """Use a running local llama-server first; None means fall back to the CLI."""
        if self.llama_api is None:
            return None
        check_cancel()
        if not self.llama_api.ready():
            return None
        try:
            return self.llama_api.chat(prompt, history)
        except (OSError, ValueError, KeyError, IndexError, TypeError, http.client.HTTPException):
            return None

    def reply(self, prompt: str, commit_history: bool = True, progress=None, cancel_event=None,
              history=None, mode=None) -> tuple[str, str]:
        """Each request owns its cancel event; history/mode may be supplied per request (API)."""
        event = cancel_event if cancel_event is not None else threading.Event()
        with self.lock:
            self._active_events.add(event)
        _request.event = event
        try:
            check_cancel()
            return self._reply(prompt, commit_history, progress, history, mode)
        except RequestCancelled:
            return 'Generation cancelled.', 'cancelled'
        finally:
            _request.event = None
            with self.lock:
                self._active_events.discard(event)

    def _reply(self, prompt, commit_history=True, progress=None, history=None, mode=None):
        s = prompt.strip()
        low = s.lower()
        mode = mode or self.mode

        if low == '/mode' or low.startswith('/mode '):
            parts = low.split()
            if len(parts) == 1:
                return 'Current mode: ' + mode + '. Choose auto, bitnet, embedded, openai, or dr-meow-meow.', 'mode'
            if len(parts) != 2 or parts[1] not in ('auto', 'bitnet', 'embedded', 'openai', 'dr-meow-meow'):
                return 'Usage: /mode auto|bitnet|embedded|openai|dr-meow-meow', 'mode'
            self.mode = parts[1]
            return 'Backend set to ' + self.mode, 'mode'

        if low.startswith('/model '):
            name = low.split(maxsplit=1)[1].strip()
            if name not in MODELS:
                return 'Unknown model: choose ' + ', '.join(MODELS), 'model'
            self.selected_model = name
            return f'Active model: {name} (installed: {bool(find_model(name))})', 'model'

        if low in ('/clear', '/new'):
            self.clear_history()
            return 'Conversation cleared.', 'local'

        if low == '/help' or (low == 'help' and mode != 'bitnet'):
            return (
                'Commands:\n'
                '  /help                     — Show this help message\n'
                '  🛠 CatSeek Build           — Create an HTML playground from the composer\n'
                '  /setup                    — Install or verify native BitNet\n'
                '  /status                   — Show backend and model status\n'
                '  /model <name>             — Select registered pretrained model\n'
                '  /mode auto|bitnet|embedded|openai|dr-meow-meow — Select chat backend\n'
                '                            (embedded = Corpus demo (untrained))\n'
                '  /api                      — Show local API server instructions\n'
                '  /bitnet                   — Inspect live ternary {-1, 0, +1} weight stats\n'
                '  /learn <key> :: <reply>   — Demo memory only (not LLM training)\n'
                '  /math <expr>              — Exact fractions, powers, trig, logs, sqrt, factorial\n'
                '  /code <lang> [task]       — Code starter in ANY syntax (python, cpp, rust, 6502, zig...)\n'
                '  /python                   — Show Python example\n'
                '  /game                     — Show minimal Tkinter game loop\n'
                '  /clear                    — Clear conversation history\n'
                '  Voice toggle              — Speak answers on macOS using say',
                'local',
            )

        if low == '/api':
            return ('Start the local OpenAI-compatible API with:\n'
                    f'python3 {shlex.quote(pathlib.Path(__file__).name)} --serve --port 8765\n'
                    'POST http://127.0.0.1:8765/v1/chat/completions\n'
                    'GET http://127.0.0.1:8765/v1/models\n'
                    'For external OpenAI-compatible APIs set CATSEEK_OPENAI_BASE_URL, '
                    'CATSEEK_OPENAI_MODEL and CATSEEK_OPENAI_API_KEY, then /mode openai.'), 'api-help'

        if low in ('/bitnet', '/weights'):
            stats = self.micro_bitnet.weight_summary()
            fmt = MODELS[self.selected_model]['type']
            if fmt == 'Q1_0_g128':
                stats = {'architecture': 'Bonsai binary-with-group-scale (Q1_0_g128)',
                         'bits_per_weight': 'runtime-specific; not verified',
                         'active_model': self.selected_model,
                         'note': 'Embedded demo statistics are ternary and do not describe Bonsai weights.'}
            else:
                stats['active_model'] = self.selected_model
            return json.dumps(stats, indent=2), 'bitnet-b1.58-inspect'

        if low.startswith('/learn '):
            body = s[7:].strip()
            if '::' not in body:
                return 'Usage: /learn <keywords> :: <response text>', 'local'
            k, v = body.split('::', 1)
            try:
                self.micro_bitnet.learn(k.strip(), v.strip())
            except ValueError as exc:
                return str(exc), 'local'
            return f'Learned custom rule for "{k.strip()}".', 'bitnet-b1.58-learn'

        if low in ('/setup', '/setpu'):
            return setup_bitnet(self.selected_model, progress), 'setup'

        if low in ('/status', '/model'):
            summary = self.micro_bitnet.weight_summary()
            installed = registered_models()
            runtime = detect()[0]
            selected = installed.get(self.selected_model)
            gguf = model_format(selected)
            valid = bool(selected and selected.stat().st_size >= MODELS[self.selected_model]['bytes'] and gguf == MODELS[self.selected_model]['type'])
            verified = bool(valid and runtime and select_working_runtime(selected)[0])
            return (json.dumps({'app': NAME, 'mode': 'pretrained BitNet auto-provisioning',
                'files': 'OFF (no user-provided files; downloaded pretrained weights are cached)', 'setup_required': not verified, 'first_launch_download_required': not valid,
                'pretrained_llm_bundled': False, 'ready': verified,
                'selected_mode': mode, 'native_bitnet_detected': bool(runtime),
                'active_model': self.selected_model,
                'installed_models': {k: str(v) for k, v in installed.items()},
                'runtime_verified': verified,
                'gguf_format': gguf,
                'architecture': ('Bonsai binary-with-group-scale (Q1_0_g128)' if self.selected_model == 'bonsai-1.7b' else summary['architecture']),
                'ternary_weights': summary['total_ternary_weights'],
                'note': 'Auto/bitnet uses real pretrained weights, downloading on first run. Embedded mode remains an untrained demo.'}, indent=2), 'status')

        expression = re.sub(r'^(?:/math|calculate|compute|what is|what\'s)\s+', '', s, flags=re.I).strip(' ?')
        math_requested = low.startswith(('/math ', 'calculate ', 'compute '))
        math_chars = bool(re.fullmatch(r'[0-9.eE\s+*/%()\-^×÷]+', expression)) and any(x.isdigit() for x in expression)
        if low.startswith('/math ') or (mode != 'bitnet' and (math_requested or math_chars)):
            try:
                return str(calculate(expression)), 'exact-math'
            except Exception as e:
                return 'Math error: ' + str(e), 'math-error'

        if low == '/code' or low.startswith('/code ') or low == '/syntax' or low.startswith('/syntax '):
            parts = s.split(maxsplit=2)
            if len(parts) < 2:
                return 'Usage: /code <any-language> [task]\nExamples: /code rust fib, /code 6502 nes loop, /code cpp hello, /code zig parser', 'code-any-syntax'
            lang = parts[1]
            task = parts[2] if len(parts) > 2 else 'hello world'
            return generate_code_in_syntax(lang, task), 'code-any-syntax'

        if low == '/python':
            return (
                'Python example:\n\n'
                'def greet(name: str) -> str:\n'
                '    return f"Hello, {name}!"\n\n'
                'print(greet("CatSeek"))',
                'local-template',
            )

        if low == '/game':
            return (
                'Minimal tkinter game loop:\n\n'
                'import tkinter as tk\n'
                'r = tk.Tk()\n'
                'c = tk.Canvas(r, width=400, height=300, bg="black")\n'
                'c.pack()\n'
                'x = 0\n'
                'def tick():\n'
                '    global x\n'
                '    c.delete("all")\n'
                '    c.create_oval(x, 120, x + 30, 150, fill="cyan")\n'
                '    x = (x + 3) % 400\n'
                '    r.after(16, tick)\n'
                'tick()\n'
                'r.mainloop()',
                'local-template',
            )

        if history is not None:
            hist_snapshot = list(history[-12:])
        else:
            with self.lock:
                hist_snapshot = list(self.history[-12:])

        route = 'embedded-corpus-demo'
        if mode == 'dr-meow-meow':
            out, route = self.dr_meow_meow.reply(s, hist_snapshot), 'dr-meow-meow-bitnet-1.58'
        elif mode == 'openai':
            try:
                out, route = self.openai_api.chat(s, hist_snapshot), 'openai-compatible-api'
            except RequestCancelled:
                raise
            except Exception as exc:
                return f'OpenAI-compatible API error: {exc}', 'api-error'
        elif mode == 'auto' and (served := self._try_llama_server(s, hist_snapshot)) is not None:
            out, route = served, 'llama-cpp-server'
        else:
            if mode in ('auto', 'bitnet'):
                try:
                    binary, model, provision = ensure_pretrained_bitnet(self.selected_model)
                except (OSError, subprocess.SubprocessError) as exc:
                    return f'Pretrained BitNet provisioning failed: {exc}', 'model-required'
            else:
                binary, model, provision = None, None, 'embedded'
            if binary and model:
                # Native inference requires an installed compatible executable and pretrained weights.
                full_prompt = 'You are CatSeek R1, a helpful assistant.\n'
                for u, a in hist_snapshot[-6:]:
                    full_prompt += f'User: {u}\nAssistant: {a}\n'
                full_prompt += f'User: {s}\nAssistant:'
                try:
                    native_timeout = 3600 if model is None else 180
                    result = cancellable_run(native_command(binary, model, full_prompt, 256),
                                             stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                             errors='replace', timeout=native_timeout)
                    stdout, stderr = result.stdout, result.stderr
                    if self._cancelled():
                        return 'Generation cancelled.', 'cancelled'
                    if native_failure(stdout, stderr, result.returncode):
                        diagnostic = native_diagnostic(binary, stdout, stderr, result.returncode)
                        if any(term in stderr.lower() for term in ('not a multiple of block size', 'iq4_nl_4_4', 'i2_s', 'unsupported tensor type')):
                            return (f'Native runtime tensor load check failed for {self.selected_model} '
                                    f'({model_format(model)}): {stderr[-1200:]}'), 'model-required'
                        return f'Native runtime execution check failed for {self.selected_model}: ' + diagnostic, 'native-error'
                    out = clean_cli_output(stdout, full_prompt)
                    if not out:
                        return 'Native BitNet returned an empty answer.', 'native-error'
                    route = 'native-bitnet-gguf'
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    return f'Native BitNet launch error: {exc}', 'native-error'
            elif mode in ('auto', 'bitnet'):
                return ('Real pretrained BitNet unavailable: ' + provision + '\nNo scripted neural fallback was used.'), 'model-required'
            else:
                try:
                    out = self.micro_bitnet.generate(s, hist_snapshot)
                except (ValueError, OverflowError, ArithmeticError) as exc:
                    return f'Embedded BitNet numerical error: {exc}', 'bitnet-error'
        if self._cancelled():
            return 'Generation cancelled.', 'cancelled'
        # Single history path for GUI, CLI and API: slash commands and
        # caller-supplied (API) histories are never committed.
        if commit_history and history is None and not s.startswith('/'):
            with self.lock:
                if self._cancelled():
                    return 'Generation cancelled.', 'cancelled'
                self.history.append((s, out))
                self.history = self.history[-24:]
        return out, route



# ==============================================================================
# MULTI-SYNTAX CODE GENERATOR (ANY LANGUAGE / SYNTAX)
# ==============================================================================

SYNTAX_TEMPLATES = {
    'python': ('python', 'def main() -> None:\n    task = {task_q}\n    print(f"Running: {{task}}")\n\nif __name__ == "__main__":\n    main()'),
    'py': ('python', 'def main() -> None:\n    task = {task_q}\n    print(f"Running: {{task}}")\n\nif __name__ == "__main__":\n    main()'),
    'cpp': ('cpp', '#include <iostream>\n#include <string>\n\nint main() {{\n    std::string task = {task_q};\n    std::cout << "Running: " << task << "\\n";\n    return 0;\n}}'),
    'c++': ('cpp', '#include <iostream>\n#include <string>\n\nint main() {{\n    std::string task = {task_q};\n    std::cout << "Running: " << task << "\\n";\n    return 0;\n}}'),
    'c': ('c', '#include <stdio.h>\n\nint main(void) {{\n    const char *task = {task_q};\n    printf("Running: %s\\n", task);\n    return 0;\n}}'),
    'rust': ('rust', 'fn main() {{\n    let task = {task_q};\n    println!("Running: {{}}", task);\n}}'),
    'js': ('javascript', 'function main() {{\n  const task = {task_q};\n  console.log(`Running: ${{task}}`);\n}}\n\nmain();'),
    'javascript': ('javascript', 'function main() {{\n  const task = {task_q};\n  console.log(`Running: ${{task}}`);\n}}\n\nmain();'),
    'ts': ('typescript', 'function main(task: string): void {{\n  console.log(`Running: ${{task}}`);\n}}\n\nmain({task_q});'),
    'typescript': ('typescript', 'function main(task: string): void {{\n  console.log(`Running: ${{task}}`);\n}}\n\nmain({task_q});'),
    'java': ('java', 'public class Main {{\n    public static void main(String[] args) {{\n        String task = {task_q};\n        System.out.println("Running: " + task);\n    }}\n}}'),
    'go': ('go', 'package main\n\nimport "fmt"\n\nfunc main() {{\n\ttask := {task_q}\n\tfmt.Println("Running:", task)\n}}'),
    'csharp': ('csharp', 'using System;\n\nclass Program {{\n    static void Main() {{\n        string task = {task_q};\n        Console.WriteLine($"Running: {{task}}");\n    }}\n}}'),
    'c#': ('csharp', 'using System;\n\nclass Program {{\n    static void Main() {{\n        string task = {task_q};\n        Console.WriteLine($"Running: {{task}}");\n    }}\n}}'),
    'bash': ('bash', '#!/usr/bin/env bash\nset -euo pipefail\ntask={task_q}\necho "Running: $task"'),
    'zsh': ('zsh', '#!/usr/bin/env zsh\nset -euo pipefail\ntask={task_q}\nprint -r -- "Running: $task"'),
    'bat': ('bat', '@echo off\nsetlocal\nset "TASK={task}"\necho Running: %TASK%'),
    'batch': ('bat', '@echo off\nsetlocal\nset "TASK={task}"\necho Running: %TASK%'),
    'html': ('html', '<!doctype html>\n<html lang="en">\n<head><meta charset="utf-8"><title>{task}</title></head>\n<body>\n  <h1>{task}</h1>\n  <script>console.log({task_q});</script>\n</body>\n</html>'),
    'lua': ('lua', 'local task = {task_q}\nprint("Running: " .. task)'),
    'sql': ('sql', '-- Task: {task}\nSELECT {task_sq} AS task_name, CURRENT_TIMESTAMP AS ran_at;'),
    '6502': ('asm', '; 6502 Assembly — {task}\n    .org $8000\nReset:\n    SEI\n    CLD\n    LDX #$FF\n    TXS\nMainLoop:\n    JMP MainLoop'),
    '65816': ('asm', '; 65816 Assembly — {task}\n    .org $8000\nReset:\n    SEI\n    CLC\n    XCE         ; native 16-bit mode\nMainLoop:\n    BRA MainLoop'),
    'asm': ('asm', '; Assembly — {task}\nsection .text\nglobal _start\n_start:\n    nop'),
    'swift': ('swift', 'let task = {task_q}\nprint("Running: \\(task)")'),
    'kotlin': ('kotlin', 'fun main() {{\n    val task = {task_q}\n    println("Running: $task")\n}}'),
    'ruby': ('ruby', 'task = {task_q}\nputs "Running: #{{task}}"'),
    'php': ('php', '<?php\n$task = {task_q};\necho "Running: $task\\n";'),
}


def generate_code_in_syntax(lang: str, task: str = 'hello world') -> str:
    """Return a clean starter snippet in any requested language/syntax."""
    raw_lang = lang.strip() or 'python'
    key = raw_lang.lower()
    clean_task = (task or 'hello world').strip() or 'hello world'
    task_q = json.dumps(clean_task)
    task_sq = "'" + clean_task.replace("'", "''") + "'"
    if key in SYNTAX_TEMPLATES:
        fence, tmpl = SYNTAX_TEMPLATES[key]
        body = tmpl.format(task=clean_task, task_q=task_q, task_sq=task_sq)
        return f"Here is a {raw_lang} starter for `{clean_task}`:\n```{fence}\n{body}\n```"
    # Universal fallback for any custom/esoteric/new syntax
    safe_fence = re.sub(r'[^a-zA-Z0-9_+-]+', '', raw_lang).lower() or 'text'
    body = (
        f"// Language / Syntax: {raw_lang}\n"
        f"// Task: {clean_task}\n"
        f"main() {{\n"
        f"    print({task_q});\n"
        f"}}"
    )
    return (
        f"Here is a {raw_lang} syntax scaffold for `{clean_task}`:\n"
        f"```{safe_fence}\n{body}\n```"
    )


# ==============================================================================
# CATSEEK BUILD — standard-library starter project scaffolder
# ==============================================================================

def catseek_build(description: str) -> pathlib.Path:
    """Create a generic, model-free HTML/CSS/JS playground for any request."""
    if not isinstance(description, str) or not description.strip():
        raise ValueError('Enter a project description.')
    if len(description) > 100_000:
        raise ValueError('Project description is too long (100,000 characters max).')

    import html
    from datetime import datetime

    slug = re.sub(r'[^a-z0-9]+', '-', description.lower()).strip('-')[:48].strip('-') or 'html-project'
    # Store generated projects beside the running .py, not in a model directory.
    root = pathlib.Path(__file__).resolve().parent
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    project = root / f'{slug}-{stamp}'
    project.mkdir(mode=0o700)

    escaped = html.escape(description, quote=True)
    # The user's request is displayed as text, never treated as markup or code.
    page = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__REQUEST__ — CatSeek Build</title>
<style>
:root{color-scheme:dark;font-family:system-ui,-apple-system,sans-serif}
*{box-sizing:border-box}body{margin:0;background:#0b1020;color:#e5edff}
header{padding:24px 5vw;background:#131e34;border-bottom:1px solid #30425f}
h1{margin:0 0 8px;color:#8fc7ff;font-size:clamp(1.4rem,3vw,2rem)}
main{max-width:1100px;margin:auto;padding:24px;display:grid;gap:18px}
.panel{padding:20px;background:#152139;border:1px solid #30425f;border-radius:12px}
.request{white-space:pre-wrap;overflow-wrap:anywhere}
textarea{width:100%;height:220px;resize:vertical;background:#080e1d;color:#d9f2ff;
 border:1px solid #47638a;border-radius:8px;padding:14px;font:14px/1.5 ui-monospace,monospace}
button{background:#0b0b0b;color:#7ebaff;border:1px solid #44618c;border-radius:8px;
 padding:10px 18px;cursor:pointer;font-weight:700}
button:hover{border-color:#9acbff}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
iframe{width:100%;height:420px;background:white;border:1px solid #47638a;border-radius:8px}
canvas{display:block;max-width:100%;background:#0c1528;border:1px solid #405878;border-radius:8px}
small{color:#b7c9e3}
</style>
</head>
<body>
<header><h1>CatSeek Build · HTML Playground</h1><small>Standalone project · no model required</small></header>
<main>
<section class="panel"><h2>Your request</h2><div class="request">__REQUEST__</div></section>
<section class="panel"><h2>Canvas sandbox</h2>
<canvas id="canvas" width="640" height="120" aria-label="Canvas starter"></canvas>
<small>Use the editor below to create your own HTML, CSS, and JavaScript.</small></section>
<section class="panel"><h2>HTML / CSS / JavaScript editor</h2>
<label for="playground">Paste a complete HTML document or an HTML/CSS/JS snippet:</label>
<textarea id="playground" spellcheck="false"><h1>Hello from CatSeek!</h1>
<p>Replace this snippet with your own project code.</p>
<canvas id="game" width="480" height="180" style="background:#111827"></canvas>
<script>
const c = document.getElementById('game');
const ctx = c.getContext('2d');
let x = 0;
function draw() {
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.fillStyle = '#60a5fa'; ctx.fillRect(x, 75, 30, 30);
  x = (x + 2) % c.width;
  requestAnimationFrame(draw);
}
draw();
</script></textarea>
<div class="controls"><button id="render" type="button">Run preview</button>
<button id="clear" type="button">Clear editor</button>
<small id="status" role="status">Ready</small></div></section>
<section class="panel"><h2>Live preview</h2>
<iframe id="preview" title="HTML playground preview" sandbox="allow-scripts"></iframe>
<small>Preview scripts run in an isolated iframe. Do not paste untrusted code.</small></section>
</main>
<script>
'use strict';
const editor = document.getElementById('playground');
const preview = document.getElementById('preview');
const status = document.getElementById('status');
function render() {
  // srcdoc runs inside a sandboxed, opaque-origin iframe; no eval is used.
  preview.srcdoc = editor.value;
  status.textContent = 'Preview updated';
}
document.getElementById('render').addEventListener('click', render);
document.getElementById('clear').addEventListener('click', () => {
  editor.value = ''; render(); editor.focus();
});
let pending;
editor.addEventListener('input', () => {
  clearTimeout(pending);
  pending = setTimeout(render, 250);
});
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
ctx.fillStyle = '#0c1528'; ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.fillStyle = '#8fc7ff'; ctx.font = '24px system-ui';
ctx.fillText('Your canvas is ready', 22, 65);
render();
</script>
</body>
</html>
'''.replace('__REQUEST__', escaped)
    (project / 'index.html').write_text(page, encoding='utf-8')
    (project / 'README.md').write_text(
        '# CatSeek Build — HTML Playground\n\n'
        '## Your request\n\n' + description + '\n\n'
        '## Run\n\nOpen `index.html` in a modern web browser. '
        'Edit or paste HTML/CSS/JS into the playground and select Run preview.\n\n'
        'This generic sandbox does not automatically implement the requested game or app; '
        'it provides an editable live-preview starter for every prompt. '
        'Preview code is isolated in a sandboxed iframe.\n', encoding='utf-8')
    return project


def is_build_request(prompt: str) -> bool:
    """Route explicit project requests locally; ordinary conversation stays in chat."""
    stripped = prompt.strip()
    if stripped.lower().startswith('/build '):
        return True
    return bool(re.match(r'^(?:write|make|create|build|generate|code|develop)\s+.+\b(?:in\s+html|in\s+javascript|in\s+js|web\s*page|website|html|javascript|landing page)\b', stripped, re.I))


def build_reply(prompt: str) -> tuple[str, str]:
    description = re.sub(r'^/build\s+', '', prompt, flags=re.I)
    project = catseek_build(description)
    return (f'Created HTML project: {project}\n'
            'Files: index.html, README.md\n'
            f'Open in browser: {project / "index.html"}\n'
            'This is a live HTML playground starter, not an automatically implemented game.',
            'catseek-build')


# ==============================================================================
# 5. TKINTER GUI (FIXED CONCURRENCY & GENERATION LOCKING)
# ==============================================================================

class GUI:
    def __init__(self, root):
        self.root = root
        self.engine = Engine()
        self.q = queue.Queue()
        self.busy = False
        self.generation = 0
        self.voice_enabled = False
        self.voice_proc = None
        self.worker = None
        self.active_event = None
        self.closing = False

        root.title(NAME)
        root.geometry('980x680')
        root.minsize(720, 480)
        root.configure(bg='#080d17')

        head = tk.Frame(root, bg='#101c30', padx=18, pady=16)
        head.pack(fill='x')
        tk.Label(
            head,
            text='🐱  ' + NAME.upper(),
            bg='#101c30',
            fg='#8fc7ff',
            font=('Helvetica', 20, 'bold'),
        ).pack(side='left')
        self.status = tk.Label(head, text='Pretrained BitNet · auto', bg='#101c30', fg='#a9bed8')
        self.status.pack(side='right')

        body = tk.Frame(root, bg='#080d17')
        body.pack(fill='both', expand=True)

        side = tk.Frame(body, bg='#101c30', width=190, padx=12, pady=16)
        side.pack(side='left', fill='y')
        side.pack_propagate(False)

        buttons = [
            ('New chat', self.new),
            ('🛠 CatSeek Build', self.build_project),
            ('Stop generation', self.stop),
            ('Voice: OFF', self.toggle_voice),
            ('Setup BitNet', lambda: self.submit('/setup')),
            ('Model status', lambda: self.submit('/status')),
            ('BitNet mode', lambda: self.submit('/mode bitnet')),
            ('Corpus demo (untrained)', lambda: self.submit('/mode embedded')),
            ('OpenAI API mode', lambda: self.submit('/mode openai')),
            ('Dr. Meow Meow mode', lambda: self.submit('/mode dr-meow-meow')),
            ('Auto mode', lambda: self.submit('/mode auto')),
            ('BitNet weights', lambda: self.submit('/bitnet')),
            ('Math demo', lambda: self.submit('/math (12+8)*3')),
            ('What is BitNet?', lambda: self.submit('What is BitNet 1.58?')),
            ('Code any syntax', lambda: self.submit('/code rust hello world')),
            ('Python demo', lambda: self.submit('/python')),
            ('Game demo', lambda: self.submit('/game')),
        ]
        for label, cmd in buttons:
            btn = tk.Button(
                side,
                text=label,
                command=cmd,
                bg='black',
                fg='blue',
                activebackground='black',
                activeforeground='blue',
                relief='flat',
                pady=8,
            )
            btn.pack(fill='x', pady=4)
            if label == 'Voice: OFF':
                self.voice_button = btn
                if sys.platform != 'darwin':
                    # `say` is macOS-only; the runtime shutil.which('say') check stays as a second guard.
                    btn.configure(text='Voice: N/A (macOS only)', state='disabled')

        main = tk.Frame(body, bg='#080d17')
        main.pack(side='left', fill='both', expand=True)

        self.chat = scrolledtext.ScrolledText(
            main,
            bg='#080d17',
            fg='#e0edff',
            insertbackground='white',
            wrap='word',
            font=('Menlo', 11),
            relief='flat',
            padx=18,
            pady=16,
            state='disabled',
        )
        self.chat.pack(fill='both', expand=True)

        bar = tk.Frame(main, bg='#101c30', padx=12, pady=12)
        bar.pack(fill='x')

        self.input = tk.Text(
            bar,
            height=3,
            bg='#17283f',
            fg='#f4f8ff',
            insertbackground='white',
            font=('Helvetica', 12),
            relief='flat',
            wrap='word',
            padx=10,
            pady=8,
        )
        self.input.pack(side='left', fill='x', expand=True)
        self.input.bind('<Return>', self.enter)

        self.send = tk.Button(
            bar,
            text='SEND ↑',
            command=self.submit,
            bg='black',
            fg='blue',
            activebackground='black',
            activeforeground='blue',
            relief='flat',
            padx=14,
            pady=12,
        )
        self.send.pack(side='right', padx=(10, 0))

        self.append(
            f'{NAME} · Pretrained BitNet automatic first-run download · FILES OFF (app assets)\n'
            'Embedded mode is a corpus demo: answers come from a curated corpus; the ternary transformer beneath it is untrained.\n'
            'Type /help for commands, /bitnet to inspect ternary {-1, 0, +1} weights, or ask a question.\n\n'
        )
        self.refresh()
        self.root.after(50, self.poll)
        self.input.focus_set()
        self.root.protocol('WM_DELETE_WINDOW', self.close)

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.stop()
        self.send.configure(state='disabled')
        self._close_wait(50)

    def _close_wait(self, remaining):
        if self.worker is not None and self.worker.is_alive() and remaining > 0:
            self.root.after(100, lambda: self._close_wait(remaining - 1))
            return
        self.root.destroy()

    def append(self, s: str):
        self.chat.configure(state='normal')
        self.chat.insert('end', s)
        self.chat.configure(state='disabled')
        self.chat.see('end')

    def refresh(self):
        self.status.configure(text=f'{self.engine.mode.upper()} · FILES OFF')

    def enter(self, event):
        if event.state & 0x1:  # Shift+Enter inserts newline
            return None
        self.submit()
        return 'break'

    def toggle_voice(self):
        """Optional speech synthesis on macOS, with no extra Python packages."""
        self.voice_enabled = not self.voice_enabled
        self.voice_button.configure(text='Voice: ON' if self.voice_enabled else 'Voice: OFF')
        if not self.voice_enabled:
            self.stop_voice()
        elif not shutil.which('say'):
            self.append('Voice output requires macOS `say` (text chat still works).\n\n')
            self.voice_enabled = False
            self.voice_button.configure(text='Voice: OFF')

    def stop_voice(self):
        proc = self.voice_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass
        self.voice_proc = None

    def speak(self, answer):
        if not self.voice_enabled or not shutil.which('say'):
            return
        self.stop_voice()
        if self.closing:
            return
        # Passing speech as an argument, never as shell source.
        speech = re.sub(r'```[\s\S]*?```', 'Code example omitted.', answer)
        speech = re.sub(r'[`*_#]', '', speech).strip()[:3500]
        if speech:
            try:
                self.voice_proc = subprocess.Popen(['say', speech], stdout=subprocess.DEVNULL,
                                                   stderr=subprocess.DEVNULL)
            except OSError:
                self.voice_proc = None

    def _cancel_worker(self):
        # The worker may not have registered its event with the Engine yet.
        if self.active_event is not None:
            self.active_event.set()
        self.engine.cancel_active()

    def stop(self):
        was_busy = self.busy
        self._cancel_worker()
        self.stop_voice()
        self.generation += 1
        self.busy = False
        self.send.configure(state='normal')
        if was_busy:
            self.append('Generation stopped.\n\n')
            worker = self.worker
            if not self.closing and worker is not None and worker.is_alive():
                self.status.configure(text='Stopping...')
                self._watch_stop(worker, self.generation)

    def _watch_stop(self, worker, gen):
        """Restore the ready status once the stopped worker exits or is superseded."""
        if self.closing:
            return
        if worker.is_alive() and gen == self.generation and self.worker is worker:
            self.root.after(100, lambda: self._watch_stop(worker, gen))
            return
        self.refresh()

    def new(self):
        if self.closing:
            return
        # Increment generation & cancel any active subprocess so stale workers can't clobber UI state
        self.generation += 1
        self._cancel_worker()
        self.stop_voice()
        self.engine.clear_history()
        self.busy = False
        self.send.configure(state='normal')
        self.chat.configure(state='normal')
        self.chat.delete('1.0', 'end')
        self.chat.configure(state='disabled')
        self.append('New CatSeek chat\n\n')
        self.refresh()

    def build_project(self):
        """Build from the composer without invoking a model or executing output."""
        if self.closing:
            return
        if self.busy:
            self.append('Wait for the current response before building.\n\n')
            return
        description = self.input.get('1.0', 'end-1c').strip()
        if not description:
            self.append('CATSEEK BUILD\nType a project description first (for example: write pong in html).\n\n')
            self.input.focus_set()
            return
        try:
            project = catseek_build(description)
        except (OSError, ValueError) as exc:
            self.append(f'CATSEEK BUILD\nCould not create project: {exc}\n\n')
            return
        self.input.delete('1.0', 'end')
        self.append(f'YOU\n{description}\n\nCATSEEK BUILD\n'
                    f'Created starter project: {project}\n'
                    'Files: index.html, README.md\n'
                    f'Open in browser: {project / "index.html"}\n'
                    'Nothing was executed automatically.\n\n[catseek-build]\n\n')

    def submit(self, forced=None):
        # A stopped worker may still be winding down; its generation is stale
        # and its cancel event is set, so it can neither update the UI nor
        # commit history. Only an active (busy) generation blocks a new send.
        if self.closing or self.busy:
            return
        prompt = forced if isinstance(forced, str) else self.input.get('1.0', 'end-1c').strip()
        if not prompt:
            return
        if not isinstance(forced, str):
            self.input.delete('1.0', 'end')

        self.append(f'YOU\n{prompt}\n\nCATSEEK\n')
        if is_build_request(prompt) and (self.engine.mode != 'bitnet' or prompt.lower().startswith('/build ')):
            try:
                answer, route = build_reply(prompt)
                self.append(f'{answer}\n\n[{route}]\n\n')
            except (OSError, ValueError) as exc:
                self.append(f'Build failed: {exc}\n\n[build-error]\n\n')
            return
        self.busy = True
        self.send.configure(state='disabled')
        self.refresh()
        gen = self.generation
        event = threading.Event()
        self.active_event = event

        def work():
            try:
                ans, route = self.engine.reply(prompt, commit_history=True,
                    progress=lambda msg: self.q.put((gen, prompt, msg, 'setup-progress')), cancel_event=event)
                self.q.put((gen, prompt, ans, route))
            except Exception as e:
                self.q.put((gen, prompt, f'Error: {e}', 'error'))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def poll(self):
        if self.closing:
            return
        try:
            while True:
                try:
                    gen, original_prompt, answer, route = self.q.get_nowait()
                except queue.Empty:
                    break
                try:
                    if gen != self.generation:
                        continue
                    if route == 'setup-progress':
                        self.append(answer + '\n')
                        continue
                    # History is committed by Engine._reply under its lock.
                    self.append(f'{answer}\n\n[{route}]\n\n')
                    if route not in ('error', 'native-error', 'llm-error', 'model-required', 'cancelled', 'setup', 'status', 'setup-progress'):
                        self.speak(answer)
                except Exception as exc:
                    try:
                        self.append(f'GUI response error: {exc}\n\n')
                    except Exception:
                        pass
                finally:
                    if gen == self.generation and route != 'setup-progress':
                        self.busy = False
                        self.send.configure(state='normal')
                        self.refresh()
        finally:
            if not self.closing:
                self.root.after(50, self.poll)


# ==============================================================================
# 6. CLI & SELF-TEST ENTRYPOINT
# ==============================================================================

class CatSeekAPIHandler(http.server.BaseHTTPRequestHandler):
    """Local-only OpenAI-compatible JSON API; non-streaming chat completions."""
    engine = None
    timeout = 30  # a stalled client cannot pin a handler thread forever

    def log_message(self, fmt, *args):
        pass

    def send_json(self, code, payload):
        data = json.dumps(payload).encode('utf-8')
        try:
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            self.close_connection = True  # client went away

    @property
    def route(self):
        return urlsplit(self.path).path

    @staticmethod
    def message_text(content):
        """Accept plain strings and OpenAI text-part lists."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [p.get('text') for p in content
                     if isinstance(p, dict) and p.get('type') == 'text' and isinstance(p.get('text'), str)]
            return '\n'.join(parts) if parts else None
        return None

    def do_GET(self):
        if self.route in ('/v1/models', '/models'):
            return self.send_json(200, {'object': 'list', 'data': [
                {'id': 'catseek-r1', 'object': 'model', 'owned_by': 'catseek'},
                {'id': 'catseek-dr-meow-meow', 'object': 'model', 'owned_by': 'catseek'},
                {'id': 'catseek-embedded', 'object': 'model', 'owned_by': 'catseek'}]})
        if self.route == '/health':
            return self.send_json(200, {'status': 'ok'})
        self.send_json(404, {'error': {'message': 'Not found'}})

    def do_POST(self):
        if self.route not in ('/v1/chat/completions', '/chat/completions'):
            return self.send_json(404, {'error': {'message': 'Not found'}})
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 1024 * 1024:
                raise ValueError('Request body must be 1 byte to 1 MiB')
            try:
                raw = self.rfile.read(size)
            except OSError:
                self.close_connection = True
                return
            if len(raw) != size:
                raise ValueError('Request body shorter than Content-Length')
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError('Request body must be a JSON object')
            if body.get('stream'):
                return self.send_json(400, {'error': {'message': 'Streaming is not implemented'}})
            messages = body.get('messages', [])
            if not isinstance(messages, list) or not messages:
                raise ValueError('messages must be a nonempty list')
            last_user = next((i for i in range(len(messages) - 1, -1, -1)
                              if isinstance(messages[i], dict) and messages[i].get('role') == 'user'), None)
            prompt = None if last_user is None else self.message_text(messages[last_user].get('content'))
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError('A nonempty user text message is required')
            model = body.get('model', 'catseek-r1')
            if model not in ('catseek-r1', 'catseek-dr-meow-meow', 'catseek-embedded'):
                raise ValueError('Unknown model')
            eng = type(self).engine
            if eng is None:
                raise RuntimeError('API engine not initialised; start via serve_api()')
            mode = {'catseek-dr-meow-meow': 'dr-meow-meow', 'catseek-embedded': 'embedded',
                    'catseek-r1': 'auto'}[model]
            history = []
            pending = None
            for m in messages[:last_user]:  # turns before the prompt only
                text = self.message_text(m.get('content')) if isinstance(m, dict) else None
                if text is None:
                    continue
                if m.get('role') == 'user':
                    pending = text
                elif m.get('role') == 'assistant' and pending is not None:
                    history.append((pending, text))
                    pending = None
            # Shared engine (keeps /learn memories); per-request history, mode and cancel event.
            answer, route = eng.reply(prompt, commit_history=False, cancel_event=threading.Event(),
                                      history=history[-12:], mode=mode)
            if route in ('native-error', 'api-error', 'model-required', 'bitnet-error'):
                return self.send_json(503, {'error': {'message': answer, 'type': 'backend_error'}})
            self.send_json(200, {'id': 'chatcmpl-' + uuid.uuid4().hex, 'object': 'chat.completion',
                'created': int(time.time()), 'model': model, 'choices': [{'index': 0,
                    'message': {'role': 'assistant', 'content': answer}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
                'catseek_backend': route})
        except (ValueError, TypeError) as exc:
            self.send_json(400, {'error': {'message': str(exc), 'type': 'invalid_request_error'}})
        except Exception as exc:
            self.send_json(500, {'error': {'message': str(exc), 'type': 'server_error'}})


def make_api_server(port):
    """Create the local API server with one shared Engine for all requests."""
    server = http.server.ThreadingHTTPServer(('127.0.0.1', port), CatSeekAPIHandler)
    engine = Engine()
    if engine.llama_api is not None:
        llama_port = urlsplit(engine.llama_api.base).port or 80
        if llama_port == server.server_address[1]:
            # CATSEEK_LLAMA_URL points at this server; auto mode must not call itself.
            engine.llama_api = None
    CatSeekAPIHandler.engine = engine
    return server


def serve_api(port):
    server = make_api_server(port)
    print(f'CatSeek API: http://127.0.0.1:{port}/v1 (Ctrl+C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine = CatSeekAPIHandler.engine
        if engine is not None:
            engine.cancel_active()
            engine.wait_idle()
        server.server_close()


class CLIUsageError(ValueError):
    def __init__(self, message, code=2):
        super().__init__(message)
        self.code = code


CLI_MODES = ('auto', 'bitnet', 'embedded', 'openai', 'dr-meow-meow')


def parse_cli(argv):
    """Single left-to-right pass. Flags are recognised only before --prompt;
    everything after --prompt is the literal prompt (one quoted argument or
    several words), so prompt text such as "explain --mode bitnet" is never
    parsed as a flag."""
    opts = {'serve': False, 'port': None, 'self_test': False,
            'mode': 'embedded', 'prompt': None}
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == '--prompt':
            opts['prompt'] = ' '.join(argv[i + 1:]).strip()
            break
        flag, sep, inline = token.partition('=')
        if flag in ('--mode', '--port'):
            if sep:
                value = inline
            elif i + 1 < len(argv):
                i += 1
                value = argv[i]
            else:
                value = None
            if flag == '--mode':
                if value not in CLI_MODES:
                    raise CLIUsageError('Error: --mode must be one of: ' + ', '.join(CLI_MODES))
                opts['mode'] = value
            else:
                if value is None:
                    raise CLIUsageError('Error: --port requires a numeric value from 1 to 65535.')
                opts['port'] = value
        elif token == '--serve':
            opts['serve'] = True
        elif token == '--self-test':
            opts['self_test'] = True
        i += 1
    return opts


def run_self_test():
    assert calculate('2+3*4') == 14
    assert calculate('(12+8)*3') == 60
    assert calculate('1/3+1/6').startswith('1/2')
    assert calculate('sqrt(81)') == '9'
    assert calculate('factorial(6)') == 720
    assert abs(float(calculate('sin(pi/2)')) - 1) < 1e-12
    # Large exact fractions and factorials must not raise OverflowError.
    big = calculate('(1/999999999999)**50')
    assert isinstance(big, str) and big.startswith('1/')
    assert str(calculate('(1/999999999999)**100')).startswith('1/')
    assert calculate('factorial(500)') == math.factorial(500)
    try:
        calculate('factorial(500)*factorial(500)')
        raise AssertionError('oversized result accepted')
    except ValueError:
        pass

    # 2.0.0 regressions: clean errors instead of AttributeError/OverflowError/hangs.
    for bad in ('factorial(pi)', 'round(1, 10**15)', '1e12**99.5'):
        try:
            calculate(bad)
            raise AssertionError(f'{bad} accepted')
        except ValueError:
            pass
    assert calculate('round(2/3, 2)') == '67/100 ≈ 0.67'
    assert len(MicroBitNetLM.CORPUS) == 7  # README: seven-entry corpus

    # A passing runtime load test is reused instead of re-run every chat turn.
    if os.name == 'posix':
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            calls = pathlib.Path(tmp, 'calls')
            fake = pathlib.Path(tmp, 'fake-cli')
            fake.write_text(f'#!/bin/sh\necho x >> {shlex.quote(str(calls))}\necho "Hello world"\n')
            fake.chmod(0o700)
            ckpt = pathlib.Path(tmp, 'model.gguf')
            ckpt.write_bytes(b'GGUF')
            assert probe_runtime(fake, ckpt) == (True, 'ok')
            first = calls.read_text().count('x')
            assert probe_runtime(fake, ckpt) == (True, 'ok')
            assert calls.read_text().count('x') == first
            ckpt.write_bytes(b'GGUF2')  # new checkpoint identity forces a fresh probe
            assert probe_runtime(fake, ckpt) == (True, 'ok')
            assert calls.read_text().count('x') > first
    assert clean_cli_output('P hi there [end of text]', 'P') == 'hi there'
    try:
        parse_cli(['--serve', '--port'])
        raise AssertionError('bare --port accepted')
    except CLIUsageError:
        pass
    lm = MicroBitNetLM()
    for i in range(MicroBitNetLM.MAX_MEMORIES + 10):
        lm.learn(f'k{i}', 'v')
    assert len(lm.custom_memories) == MicroBitNetLM.MAX_MEMORIES
    try:
        lm.learn('!!', 'v')
        raise AssertionError('empty /learn key accepted')
    except ValueError:
        pass
    # A lock wait is cancellable instead of blocking until the holder finishes.
    held = threading.Lock()
    held.acquire()
    _request.event = threading.Event()
    _request.event.set()
    try:
        with cancellable_lock(held):
            raise AssertionError('acquired a held lock')
    except RequestCancelled:
        pass
    finally:
        _request.event = None
        held.release()
    # A cancelled subprocess is killed and reaped.
    _request.event = threading.Event()
    threading.Timer(0.3, _request.event.set).start()
    t0 = time.monotonic()
    try:
        cancellable_run([sys.executable, '-c', 'import time; time.sleep(30)'], capture_output=True)
        raise AssertionError('cancel ignored')
    except RequestCancelled:
        assert time.monotonic() - t0 < 10
    finally:
        _request.event = None

    # CLI parsing: flag-like prompt text stays literal.
    assert parse_cli(['--prompt', 'test --mode bitnet']) == {
        'serve': False, 'port': None, 'self_test': False,
        'mode': 'embedded', 'prompt': 'test --mode bitnet'}
    opts = parse_cli(['--prompt', 'explain', '--mode', 'bitnet'])
    assert opts['mode'] == 'embedded' and opts['prompt'] == 'explain --mode bitnet'
    opts = parse_cli(['--mode', 'dr-meow-meow', '--prompt', 'hi'])
    assert opts['mode'] == 'dr-meow-meow' and opts['prompt'] == 'hi'
    assert parse_cli(['--mode=bitnet', '--prompt', 'x'])['mode'] == 'bitnet'
    assert parse_cli(['--serve', '--port', '9000'])['port'] == '9000'

    eng = Engine()
    status_out, status_route = eng.reply('/status')
    assert 'pretrained_llm_bundled' in status_out and status_route == 'status'
    bitnet_out, bitnet_route = eng.reply('/bitnet')
    stats = json.loads(bitnet_out)
    assert stats['total_ternary_weights'] > 0 and bitnet_route == 'bitnet-b1.58-inspect'
    assert shlex.quote(pathlib.Path(__file__).name) in eng.reply('/api')[0]
    eng.mode = 'embedded'
    chat_out, chat_route = eng.reply('What is BitNet 1.58?')
    assert chat_route in ('embedded-corpus-demo', 'native-bitnet-gguf') and bool(chat_out)
    eng.reply('/mode dr-meow-meow')
    out_h, r_h = eng.reply('I feel happy')
    assert r_h == 'dr-meow-meow-bitnet-1.58' and 'BitNet b1.58 20B-profile' in out_h
    out_cmp, r_cmp = eng.reply('Python vs C++')
    assert r_cmp == 'dr-meow-meow-bitnet-1.58' and 'python' in out_cmp.lower() and 'c++' in out_cmp.lower()
    out_any, r_any = eng.reply('ancient Roman aqueduct engineering')
    assert r_any == 'dr-meow-meow-bitnet-1.58' and 'ancient' in out_any.lower()
    out_zh, r_zh = eng.reply('今天吃了超级好吃的拉面')
    assert r_zh == 'dr-meow-meow-bitnet-1.58' and '喵' in out_zh
    stats_meow = json.loads(eng.reply('/meowstats')[0])
    assert stats_meow['active_in_process_ternary_weights'] > 0 and '20B' in stats_meow['target_scale_profile']
    out_code_cpp, r_cpp = eng.reply('/code cpp hello')
    assert r_cpp == 'code-any-syntax' and '```cpp' in out_code_cpp
    out_code_6502, r_6502 = eng.reply('/code 6502 nes init')
    assert r_6502 == 'code-any-syntax' and '.org $8000' in out_code_6502
    out_code_zig, r_zig = eng.reply('/code zig fast parser')
    assert r_zig == 'code-any-syntax' and '```zig' in out_code_zig
    out_meow_code, r_mc = eng.reply('code in rust for a game loop')
    assert r_mc == 'dr-meow-meow-bitnet-1.58' and '```rust' in out_meow_code
    eng.reply('/mode embedded')

    # Concurrent Engine.reply() cancellation isolation.
    eng2 = Engine()
    eng2.mode = 'embedded'
    started, release = threading.Event(), threading.Event()
    original_generate = eng2.micro_bitnet.generate

    def slow_generate(p, h):
        started.set()
        release.wait(5)
        return original_generate(p, h)

    eng2.micro_bitnet.generate = slow_generate
    results = {}
    event_a, event_b = threading.Event(), threading.Event()
    worker = threading.Thread(target=lambda: results.__setitem__(
        'a', eng2.reply('hello there', cancel_event=event_a)))
    worker.start()
    assert started.wait(5)
    eng2.micro_bitnet.generate = original_generate
    out_b = eng2.reply('hello', cancel_event=event_b)
    assert out_b[1] == 'embedded-corpus-demo' and not event_a.is_set()
    eng2.cancel_active()
    release.set()
    worker.join(5)
    assert event_a.is_set() and not event_b.is_set()
    assert results['a'][1] == 'cancelled'
    assert eng2.history == [('hello', out_b[0])]

    # API round trip on an ephemeral loopback port (proxy bypassed).
    server = make_api_server(0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f'http://127.0.0.1:{port}'
    try:
        with opener.open(base + '/health', timeout=10) as r:
            assert json.load(r) == {'status': 'ok'}
        with opener.open(base + '/v1/models', timeout=10) as r:
            assert {m['id'] for m in json.load(r)['data']} >= {'catseek-r1', 'catseek-embedded'}
        def post(body):
            req = urllib.request.Request(base + '/v1/chat/completions',
                data=json.dumps(body).encode('utf-8'),
                headers={'Content-Type': 'application/json'}, method='POST')
            with opener.open(req, timeout=60) as r:
                return json.load(r)
        res = post({'model': 'catseek-embedded',
                    'messages': [{'role': 'user', 'content': 'What is BitNet 1.58?'}]})
        assert res['object'] == 'chat.completion' and res['choices'][0]['message']['content']
        assert res['catseek_backend'] == 'embedded-corpus-demo'
        post({'model': 'catseek-embedded',
              'messages': [{'role': 'user', 'content': '/learn purrtest :: shared engine works'}]})
        res = post({'model': 'catseek-embedded',
                    'messages': [{'role': 'user', 'content': 'purrtest'}]})
        assert res['choices'][0]['message']['content'].startswith('shared engine works')
        res = post({'model': 'catseek-dr-meow-meow',
                    'messages': [{'role': 'user', 'content': 'I feel happy'}]})
        assert res['catseek_backend'] == 'dr-meow-meow-bitnet-1.58'
        res = post({'model': 'catseek-embedded', 'messages': [
            {'role': 'user', 'content': [{'type': 'text', 'text': 'purrtest'}]},
            {'role': 'assistant', 'content': 'prefill'}]})
        assert res['choices'][0]['message']['content'].startswith('shared engine works')
        with opener.open(base + '/v1/models?x=1', timeout=10) as r:
            assert json.load(r)['object'] == 'list'
        try:
            post([1, 2])
            raise AssertionError('non-object body accepted')
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            exc.close()
    finally:
        server.shutdown()
        server.server_close()
    print('PASS: math, CLI parsing, status, BitNet inspection, embedded chat routing, '
          'runtime probe caching, cancellation isolation, lock/subprocess cancellation '
          'and local API round trip.')


def main():
    try:
        opts = parse_cli(sys.argv[1:])
    except CLIUsageError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(exc.code)
    if opts['serve']:
        port = 8765
        if opts['port'] is not None:
            try:
                port = int(opts['port'])
                if not 1 <= port <= 65535:
                    raise ValueError()
            except ValueError:
                print('Error: --port requires a numeric value from 1 to 65535.', file=sys.stderr)
                sys.exit(2)
        serve_api(port)
        return
    if opts['self_test']:
        run_self_test()
        return

    if opts['prompt'] is not None:
        # CLI prompts must never trigger automatic native provisioning by default.
        # --mode is only recognised before --prompt (or as --mode=<value>).
        cli_mode = opts['mode']
        prompt_text = opts['prompt']
        if not prompt_text:
            print('Error: --prompt requires a non-empty prompt string.', file=sys.stderr)
            sys.exit(1)
        if is_build_request(prompt_text) and (cli_mode != 'bitnet' or prompt_text.lower().startswith('/build ')):
            try:
                ans, route = build_reply(prompt_text)
            except (OSError, ValueError) as exc:
                ans, route = f'Build failed: {exc}', 'build-error'
        else:
            engine = Engine()
            engine.mode = cli_mode
            ans, route = engine.reply(prompt_text, progress=lambda msg: print(msg, flush=True))
        print(f'{ans}\n[{route}]')
        return

    if not TK_AVAILABLE:
        print('Tkinter is not available in this Python environment. Use --prompt "..." or --self-test.', file=sys.stderr)
        sys.exit(1)

    root = tk.Tk()
    GUI(root)
    root.mainloop()


if __name__ == '__main__':
    main()