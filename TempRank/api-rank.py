import pandas as pd
import numpy as np
import base64
import json
import io
import re
import os
from PIL import Image
import openai
import glob
from concurrent.futures import ThreadPoolExecutor

# ---------- Configuration ----------
openai.api_key = os.getenv("OPENAI_API_KEY", "")
openai.api_base = os.getenv("OPENAI_API_BASE", "")
BATCH_SIZE = 25          # Number of rows to process per batch
MAX_WORKERS = 4


OUTPUT_FILE = os.getenv("RANK_OUTPUT_FILE", "./outputs/rank_merged_results.csv")
PARQUET_FILES = glob.glob(os.getenv("RANK_PARQUET_GLOB", "./data/*.parquet"))
# ---------------------------------------------------

# ---------- frame processing ----------
def validate_image_data(image_data):
    try:
        if not image_data:
            raise ValueError("Image data is empty")
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        image.verify()
        return True
    except Exception as e:
        print(f"Invalid image data: {e}")
        return False

def compress_and_encode_image(image_data, max_size=(224, 224)):
    try:
        if not validate_image_data(image_data):
            return None
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode == "RGBA":
            image = image.convert("RGB")
        image = image.resize(max_size, Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG")
        compressed_image_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
        return compressed_image_data
    except Exception as e:
        print(f"Image compression failed: {e}")
        return None

# ---------- Construct GPT-4o prompt ----------
def construct_prompt_with_question(frames, choices, question):
    context_images = [compress_and_encode_image(frame['bytes']) for frame in frames if 'bytes' in frame]
    candidate_images = [compress_and_encode_image(choice['bytes']) for choice in choices if 'bytes' in choice]
    # Filter out images that failed to compress
    context_images = [img for img in context_images if img is not None]
    candidate_images = [img for img in candidate_images if img is not None]

    return {
        "context_images": context_images,
        "candidate_images": candidate_images,
        "question": question
    }

# ---------- Call API ----------
def predict_with_gpt4o(prompt):
    try:
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant that can analyze video frames and answer questions."
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"{prompt['question']}\n\n"
                            "The following are the context frames (in order):\n"
                        )
                    }
                ] + [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img}"}
                    }
                    for img in prompt["context_images"]
                ] + [
                    {
                        "type": "text",
                        "text": "\nNow, the following are the candidate frames:\n"
                    }
                ] + [
                    item
                    for i, img in enumerate(prompt["candidate_images"])
                    for item in [
                        {"type": "text", "text": f"{i}:"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}}
                    ]
                ] + [
                    {
                        "type": "text",
                        "text": (
                            "Sort the candidate frames in chronological order based on their occurrence in the video."
                            "First, briefly explain your reasoning process."
                            "Then, output only the sorted indices of the candidates as a list (e.g., [X X X X]) after '### Answer:'."
                        )
                        
                    }
                ]
            }
        ]

        response = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0,
            max_tokens=400
        )

        content = response['choices'][0]['message']['content'].strip()
        print("output: \n", content)
        
        match = re.search(r'###\s*Answer:\s*\[([^\]]+)\]', content)
        if not match:
            # Try to match without the prefix [X X X X]
            match = re.search(r'\[([^\]]+)\]', content)
        if match:
            answer_str = match.group(1)
            answer_list = [int(x) for x in re.split(r'[\s,]+', answer_str.strip()) if x.strip() != '']
            return answer_list
        else:
            print(f"No valid answer format found: {content}")
            return None

    except Exception as e:
        print("Prediction failed:", e)
        return None

# ---------- Parallel Predictions ----------
def parallel_predictions(df, max_workers=MAX_WORKERS):
    def process_row(row):
        frames = row['Frames']
        choices = row['Candidates']
        question = row['Question_Sort']
        prompt = construct_prompt_with_question(frames, choices, question)
        return predict_with_gpt4o(prompt)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(process_row, [row for _, row in df.iterrows()]))

    return results

# ---------- Main Program ----------
if __name__ == "__main__":
    print("Reading Parquet files...")
    df_all = pd.concat([pd.read_parquet(f) for f in PARQUET_FILES], ignore_index=True)
    df_all['Frames'] = df_all['Frames'].apply(json.loads)
    df_all['Candidates'] = df_all['Candidates'].apply(json.loads)


    print(df_all.shape)
    print(df_all['Frames'].apply(lambda x: len(x)).value_counts())  # Verify the length of the Frames list in each row

    # Check the number of processed rows
    try:
        df_done = pd.read_csv(OUTPUT_FILE)
        processed_count = len(df_done)
    except FileNotFoundError:
        processed_count = 0

    print(f"Processed rows: {processed_count}")

    # Only process unfinished data
    df_pending = df_all.iloc[processed_count:].copy()
    print(f"Pending rows: {len(df_pending)}")


    for start_idx in range(0, len(df_pending), BATCH_SIZE):
        end_idx = min(start_idx + BATCH_SIZE, len(df_pending))
        df_batch = df_pending.iloc[start_idx:end_idx]

        print(f"Processing batch: {start_idx} - {end_idx-1}")
        df_batch['prediction_Sort'] = parallel_predictions(df_batch)

        # Append to CSV
        header_flag = not pd.io.common.file_exists(OUTPUT_FILE) and processed_count == 0 and start_idx == 0
        df_to_save = df_batch.drop(columns=['Frames', 'Candidates'])
        df_to_save.to_csv(OUTPUT_FILE, mode='a', index=False, header=header_flag, encoding='utf-8')

        print(f"Batch {start_idx}-{end_idx-1} written successfully")
