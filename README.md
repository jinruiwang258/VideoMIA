# VideoMIA

VideoMIA contains scripts for data collection, video download, query construction and evaluation for MIA.

## Dataset Files

This project uses the following data sources:

- MovieTection benchmark:
  - `https://huggingface.co/datasets/DIS-CO/MovieTection/blob/main/README.md`
- YouTube video metadata files:
  - `VideoMIA\YouTube\YouTubeTection_clean.csv`
  - `VideoMIA\YouTube\YouTubeTection_suspect.csv`
- Existing video datasets:
  - `VideoInstruct-100K`
  - `LLaVA-Video-178K`
  - `Video-MME`

The benchmark construction script used in this project is `test_sample_cons.ipynb`.

## Project Structure

- `YouTube/YT_data.py`: Fetch YouTube metadata through the YouTube Data API.
- `YouTube/download.py`: Download videos with `yt-dlp` using a CSV input.
- `FrameIdentify/*.py`: Frame identification pipeline (API-based and local models).
- `TempRank/*.py`: Candidate frame ranking pipeline (API-based and local models).
- `test_sample_cons.ipynb`: Benchmark construction script.

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

1. Install `yt-dlp` (required for video downloading):

```bash
pip install -U yt-dlp
```

1. Set required environment variables when needed:

- `OPENAI_API_KEY`
- `OPENAI_API_BASE` (optional)
- `YOUTUBE_API_KEY`
- `YOUTUBE_CSV_FILE` (optional, default is `./YouTube/YouTubeTection_clean.csv`)
- `YOUTUBE_OUTPUT_DIR` (optional, default is `./downloads/YT_clean`)
- `YOUTUBE_ARCHIVE_FILE` (optional, default is `./downloads/YT_clean/downloaded.txt`)

## Usage

### 1) Collect YouTube metadata

```bash
python YouTube/YT_data.py
```

### 2) Download videos from CSV

```bash
python YouTube/download.py
```

### 3) Run frame identification / ranking scripts

Update model paths or parquet patterns in the corresponding script, then run:

```bash
python FrameIdentify/api-identify.py
python TempRank/api-rank.py
```

