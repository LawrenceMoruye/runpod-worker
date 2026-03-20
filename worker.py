import os
import time
import tempfile
from datetime import datetime, timezone

import torch
import torchaudio
from supabase import create_client
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_SERVICE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)

MODEL_ID = "microsoft/paza-whisper-large-v3-turbo"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

print(f"[boot] Loading model: {MODEL_ID}")
print(f"[boot] Device: {DEVICE}, dtype: {DTYPE}")

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
)
model.to(DEVICE)
model.eval()

print("[boot] Model loaded successfully.")


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def download_audio(bucket: str, path: str, out_path: str):
    print(f"[download] bucket={bucket}, path={path}")
    res = supabase.storage.from_(bucket).download(path)
    with open(out_path, "wb") as f:
        f.write(res)
    print(f"[download] saved to {out_path}")


def transcribe_file(filepath: str) -> str:
    print(f"[transcribe] loading file: {filepath}")
    waveform, sample_rate = torchaudio.load(filepath)

    if sample_rate != 16000:
        print(f"[transcribe] resampling {sample_rate} -> 16000")
        resampler = torchaudio.transforms.Resample(sample_rate, 16000)
        waveform = resampler(waveform)

    # mono
    if waveform.dim() > 1:
        waveform = waveform.mean(dim=0)

    chunk_len = 40 * 16000
    total = waveform.shape[0]

    print(f"[transcribe] total samples={total}, chunk_len={chunk_len}")

    out = []
    for start in range(0, total, chunk_len):
        end = start + chunk_len
        chunk = waveform[start:end]

        if chunk.numel() == 0:
            continue

        inputs = processor(
            chunk.numpy(),
            sampling_rate=16000,
            return_tensors="pt"
        )

        input_features = inputs["input_features"].to(DEVICE, dtype=DTYPE)

        with torch.no_grad():
            ids = model.generate(input_features=input_features)

        text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        if text:
            out.append(text)

        print(f"[transcribe] chunk {start}:{end} done")

    final_text = " ".join(out).strip()
    print(f"[transcribe] final text length={len(final_text)}")
    return final_text


def run_once():
    print("[loop] checking for queued jobs...")

    jobs = (
        supabase.table("transcription_jobs")
        .select("*")
        .eq("status", "queued")
        .order("created_at")
        .limit(1)
        .execute()
        .data
    )

    if not jobs:
        print("[loop] no queued jobs found")
        return False

    job = jobs[0]
    job_id = job["id"]
    recording_id = job["recording_id"]

    print(f"[job] picked job_id={job_id}, recording_id={recording_id}")

    # mark running
    supabase.table("transcription_jobs").update({
        "status": "running",
        "started_at": iso_now(),
        "error": None,
    }).eq("id", job_id).execute()

    try:
        rec = (
            supabase.table("recordings")
            .select("id,audio_path")
            .eq("id", recording_id)
            .single()
            .execute()
            .data
        )

        audio_path = rec["audio_path"]
        if not audio_path:
            raise ValueError("Recording has no audio_path")

        with tempfile.TemporaryDirectory() as tmp:
            audio_file = os.path.join(tmp, "audio.bin")
            download_audio("recordings-audio", audio_path, audio_file)

            text = transcribe_file(audio_file)

        # upsert transcript
        supabase.table("transcripts").upsert({
            "recording_id": recording_id,
            "text": text,
            "status": "draft"
        }, on_conflict="recording_id").execute()

        # mark done
        supabase.table("transcription_jobs").update({
            "status": "done",
            "finished_at": iso_now(),
            "error": None,
        }).eq("id", job_id).execute()

        print(f"[job] completed job_id={job_id}")

    except Exception as e:
        print(f"[job] failed job_id={job_id}: {e}")

        supabase.table("transcription_jobs").update({
            "status": "failed",
            "error": str(e),
            "finished_at": iso_now()
        }).eq("id", job_id).execute()

    return True


if __name__ == "__main__":
    print("[boot] worker loop started")
    while True:
        did = run_once()
        time.sleep(2 if did else 8)