import os
import time
import tempfile
import torch
import torchaudio
from supabase import create_client
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_SERVICE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)

MODEL_ID = "microsoft/paza-whisper-large-v3-turbo"

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

def download_audio(bucket: str, path: str, out_path: str):
    res = supabase.storage.from_(bucket).download(path)
    with open(out_path, "wb") as f:
        f.write(res)

def transcribe_file(filepath: str) -> str:
    waveform, sample_rate = torchaudio.load(filepath)

    if sample_rate != 16000:
        resampler = torchaudio.transforms.Resample(sample_rate, 16000)
        waveform = resampler(waveform)

    # mono
    if waveform.dim() > 1:
        waveform = waveform.mean(dim=0)

    chunk_len = 40 * 16000
    total = waveform.shape[0]

    out = []
    for start in range(0, total, chunk_len):
        chunk = waveform[start:start+chunk_len]

        inputs = processor(
            chunk.numpy(),
            sampling_rate=16000,
            return_tensors="pt"
        )

        # move tensors
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        inputs = {k: v.to(model.device, dtype=dtype) for k, v in inputs.items()}

        with torch.no_grad():
            ids = model.generate(input_features=inputs["input_features"])

        text = processor.batch_decode(ids, skip_special_tokens=True)[0]
        out.append(text)

    return " ".join(out).strip()

def run_once():
    # 1) get 1 queued job
    jobs = supabase.table("transcription_jobs").select("*").eq("status", "queued").order("created_at").limit(1).execute().data
    if not jobs:
        return False

    job = jobs[0]
    job_id = job["id"]
    recording_id = job["recording_id"]

    # mark running
    supabase.table("transcription_jobs").update({
        "status": "running",
        "started_at": "now()"
    }).eq("id", job_id).execute()

    try:
        rec = supabase.table("recordings").select("id,audio_path").eq("id", recording_id).single().execute().data
        audio_path = rec["audio_path"]

        with tempfile.TemporaryDirectory() as tmp:
            audio_file = os.path.join(tmp, "audio")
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
            "finished_at": "now()"
        }).eq("id", job_id).execute()

    except Exception as e:
        supabase.table("transcription_jobs").update({
            "status": "failed",
            "error": str(e),
            "finished_at": "now()"
        }).eq("id", job_id).execute()

    return True

if __name__ == "__main__":
    while True:
        did = run_once()
        time.sleep(2 if did else 8)

