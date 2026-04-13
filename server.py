"""
Diffusion Inference Server — continuous batching + dynamic batch sizing
Fixes:
  - NSFW false-positives by replacing the safety checker with a no-op
  - Startup crash from running inference at import time
  - Proper async request queue with a background batching loop
"""

import asyncio
import base64
import logging
import time
import uuid
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Optional

import torch
import uvicorn
from diffusers import StableDiffusionPipeline
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "runwayml/stable-diffusion-v1-5"

# Batching knobs
MAX_BATCH_SIZE = 4          # hard cap — tune to your VRAM
MAX_WAIT_MS = 100           # how long to wait before flushing a partial batch
QUEUE_TIMEOUT_S = 300       # per-request timeout before 503

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("diffusion-server")


# ──────────────────────────────────────────────
# Disable the NSFW safety checker
# ──────────────────────────────────────────────

def _noop_safety_checker(images, **kwargs):
    """
    Drop-in replacement that never black-outs images.
    The pipeline passes (np_images, clip_input); we just return all-False NSFW flags.
    """
    return images, [False] * len(images)


# ──────────────────────────────────────────────
# Shared state
# ──────────────────────────────────────────────

class ServerState:
    pipe: Optional[StableDiffusionPipeline] = None
    queue: asyncio.Queue = None
    batch_loop_task: asyncio.Task = None


state = ServerState()


# ──────────────────────────────────────────────
# Request / response models
# ──────────────────────────────────────────────

class GenerateRequest(BaseModel):
    prompt: str
    negative_prompt: str = ""
    steps: int = Field(default=30, ge=1, le=150)
    guidance: float = Field(default=7.5, ge=1.0, le=20.0)
    width: int = Field(default=512, ge=256, le=1024)
    height: int = Field(default=512, ge=256, le=1024)
    seed: Optional[int] = None


class GenerateResponse(BaseModel):
    request_id: str
    image: str          # base64 PNG
    latency_ms: float
    batch_size: int     # how many requests ran alongside this one


# ──────────────────────────────────────────────
# Internal pending-request wrapper
# ──────────────────────────────────────────────

class PendingRequest:
    def __init__(self, req: GenerateRequest):
        self.id = str(uuid.uuid4())
        self.req = req
        self.loop = asyncio.get_event_loop()
        self.future: asyncio.Future = self.loop.create_future()
        self.enqueued_at = time.perf_counter()


# ──────────────────────────────────────────────
# Continuous batching loop (runs in background)
# ──────────────────────────────────────────────

async def _batch_loop():
    """
    Drains the async queue, groups requests into dynamic batches, and
    runs GPU inference once per batch — never blocking the HTTP layer.
    """
    loop = asyncio.get_event_loop()

    while True:
        # ── 1. Wait for at least one request ──────────────────────────────
        try:
            first: PendingRequest = await asyncio.wait_for(
                state.queue.get(), timeout=1.0
            )
        except asyncio.TimeoutError:
            continue

        batch: list[PendingRequest] = [first]

        # ── 2. Greedily collect more requests up to MAX_BATCH_SIZE ─────────
        deadline = time.perf_counter() + MAX_WAIT_MS / 1000.0
        while len(batch) < MAX_BATCH_SIZE:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                item: PendingRequest = await asyncio.wait_for(
                    state.queue.get(), timeout=remaining
                )
                batch.append(item)
            except asyncio.TimeoutError:
                break

        log.info(f"Running batch of {len(batch)} request(s)")

        # ── 3. Build per-item generators (different seeds supported) ───────
        #    We run them one-by-one inside a single torch.autocast block so
        #    memory stays manageable on consumer GPUs.  True latent-space
        #    batching requires identical (steps, size) — we group by those
        #    and fall back to serial for outliers.
        groups: dict[tuple, list[PendingRequest]] = {}
        for p in batch:
            key = (p.req.steps, p.req.width, p.req.height)
            groups.setdefault(key, []).append(p)

        for key, group in groups.items():
            steps, width, height = key
            prompts        = [p.req.prompt          for p in group]
            neg_prompts    = [p.req.negative_prompt  for p in group]
            guidances      = [p.req.guidance         for p in group]

            # All guidance values must be the same for a real batched call;
            # if they differ, fall back to per-item inference.
            if len(set(guidances)) == 1:
                await loop.run_in_executor(
                    None,
                    _run_batch,
                    group, prompts, neg_prompts, guidances[0], steps, width, height
                )
            else:
                for p in group:
                    await loop.run_in_executor(
                        None,
                        _run_batch,
                        [p], [p.req.prompt], [p.req.negative_prompt],
                        p.req.guidance, steps, width, height
                    )


def _run_batch(
    group: list[PendingRequest],
    prompts: list[str],
    neg_prompts: list[str],
    guidance: float,
    steps: int,
    width: int,
    height: int,
):
    """Synchronous GPU call — executed in a thread-pool executor."""
    t0 = time.perf_counter()
    try:
        generators = []
        for p in group:
            if p.req.seed is not None:
                g = torch.Generator(device=DEVICE).manual_seed(p.req.seed)
            else:
                g = None
            generators.append(g)

        # If all generators are None we can pass None directly
        gen_arg = generators if any(g is not None for g in generators) else None

        with torch.autocast(DEVICE):
            output = state.pipe(
                prompts,
                negative_prompt=neg_prompts,
                num_inference_steps=steps,
                guidance_scale=guidance,
                width=width,
                height=height,
                generator=gen_arg,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        for i, pending in enumerate(group):
            if pending.future.done():
                log.warning(f"Request {pending.id} already timed out, discarding result")
                continue
            buf = BytesIO()
            output.images[i].save(buf, format="PNG")
            img_b64 = base64.b64encode(buf.getvalue()).decode()
            pending.loop.call_soon_threadsafe(
                pending.future.set_result,
                GenerateResponse(
                    request_id=pending.id,
                    image=img_b64,
                    latency_ms=round(elapsed_ms, 1),
                    batch_size=len(group),
                )
            )

    except Exception as exc:
        log.exception("Batch inference failed")
        for pending in group:
            if not pending.future.done():
                pending.loop.call_soon_threadsafe(
                    pending.future.set_exception, exc
                )


# ──────────────────────────────────────────────
# App lifecycle
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info(f"Loading model on {DEVICE} …")
    if DEVICE == "cuda":
        log.info(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        log.warning("CUDA not available — running on CPU, expect very slow inference")
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)

    # ── Disable NSFW checker ────────────────────────────────────────────
    pipe.safety_checker = _noop_safety_checker

    # ── Memory optimisations for consumer GPUs ──────────────────────────
    if DEVICE == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
            log.info("xformers attention enabled")
        except Exception:
            log.warning("xformers not available, falling back to default attention")
        pipe.enable_attention_slicing()

    state.pipe = pipe
    state.queue = asyncio.Queue()
    state.batch_loop_task = asyncio.create_task(_batch_loop())
    log.info("Server ready ✓")

    yield  # ── app runs ──────────────────────────────────────────────────

    state.batch_loop_task.cancel()
    try:
        await state.batch_loop_task
    except asyncio.CancelledError:
        pass
    log.info("Shutdown complete")


app = FastAPI(title="Diffusion Inference Server", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────

@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    if state.pipe is None:
        raise HTTPException(503, "Model not loaded yet")

    pending = PendingRequest(req)
    await state.queue.put(pending)

    try:
        result = await asyncio.wait_for(pending.future, timeout=QUEUE_TIMEOUT_S)
    except asyncio.TimeoutError:
        raise HTTPException(503, "Request timed out waiting in queue")
    except Exception as exc:
        raise HTTPException(500, str(exc))

    return result


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "queue_depth": state.queue.qsize(),
        "device": DEVICE,
        "model": MODEL_ID,
    }


@app.get("/config")
async def config():
    return {
        "max_batch_size": MAX_BATCH_SIZE,
        "max_wait_ms": MAX_WAIT_MS,
        "queue_timeout_s": QUEUE_TIMEOUT_S,
    }


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False, workers=1)
